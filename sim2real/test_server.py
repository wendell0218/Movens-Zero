import asyncio
import base64
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
import zlib
import numpy as np
from starlette.websockets import WebSocketDisconnect
from server import make_app, CameraClips, MediaStore, TransportFixture, decode_camera_clip
from protocol import encode, decode


class FakeWebSocket:
    def __init__(self, packets):
        self.packets = asyncio.Queue()
        for packet in packets:
            self.packets.put_nowait(packet)
        self.messages = []
        self.closed = False

    async def accept(self):
        pass

    async def receive_text(self):
        item = await self.packets.get()
        if item is None:
            raise WebSocketDisconnect()
        return encode(item)

    async def send_text(self, text):
        self.messages.append(decode(text))
        if len(self.messages) >= 1:
            self.packets.put_nowait(None)

    async def close(self, code=1000):
        self.closed = True


def camera_condition(value, frame, frames=True):
    clip = np.full((5, 194, 258, 3), value, dtype=np.uint8)
    condition = dict(
        input_mode="remote_camera_stream",
        progress_target_frames=300,
        client_frame=frame,
        camera_clip_id=hashlib.sha256(f"clip-{value}".encode()).hexdigest(),
        video_sample_fps=8.0,
    )
    if frames:
        buffer = io.BytesIO()
        np.save(buffer, clip, allow_pickle=False)
        condition.update(
            camera_clip_codec="npy.zlib",
            camera_clip_shape=list(clip.shape),
            camera_clip_frames_b64=base64.b64encode(
                zlib.compress(buffer.getvalue(), 1)
            ).decode(),
        )
    return condition


class CameraStream:
    def __init__(self, state, chunks):
        self.state = state
        self.chunks = chunks
        self.messages = []
        self.sent_cursors = set()
        self.closed = False

    async def accept(self):
        pass

    async def receive_text(self):
        await asyncio.sleep(0.01)
        if len(self.messages) >= self.chunks:
            raise WebSocketDisconnect()
        cursor = 20 * len(self.messages)
        condition = camera_condition(
            len(self.messages), cursor, cursor not in self.sent_cursors
        )
        self.sent_cursors.add(cursor)
        return encode(
            dict(state={"states": self.state}, instruction="", condition=condition)
        )

    async def send_text(self, text):
        self.messages.append(decode(text))

    async def close(self, code=1000):
        self.closed = True


class RecordingFixture(TransportFixture):
    def __init__(self):
        self.seen = []

    def infer(self, state, mode, prompt, media, frame, target, previous=None):
        self.seen.append((mode, frame, int(media["video"][0, 0, 0, 0])))
        return super().infer(state, mode, prompt, media, frame, target, previous)


class ServerTests(unittest.IsolatedAsyncioTestCase):
    def packet(self):
        state = np.zeros(36, np.float32)
        state[31] = 0.78
        state[32] = 1
        return dict(
            state={"states": state},
            instruction="Stand still",
            condition=dict(
                input_mode="text", progress_target_frames=300, client_frame=0
            ),
        )

    async def test_fixture_health_is_explicit(self):
        app = make_app(TransportFixture(), fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        health = next((r.endpoint for r in app.routes if r.path == "/health"))
        data = await health()
        self.assertFalse(data["checkpoint_verified"])
        self.assertEqual(data["backend"], "transport_fixture")

    async def test_wrong_initial_ack_rejected(self):
        app = make_app(TransportFixture(), fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
        packet = self.packet()
        packet["condition"]["client_frame"] = 20
        ws = FakeWebSocket([packet])
        await handler(ws)
        self.assertIn("start at frame zero", ws.messages[0]["error"])
        self.assertTrue(ws.closed)

    async def test_first_upload_not_overwritten_by_heartbeat(self):
        app = make_app(TransportFixture(), fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
        raw = b"fixture-for-upload-retention"
        digest = hashlib.sha256(raw).hexdigest()
        packet = self.packet()
        packet["condition"].update(
            input_mode="video_clip",
            video_sha256=digest,
            video_filename="test.mp4",
            video_bytes_b64=base64.b64encode(raw).decode(),
        )
        heartbeat = self.packet()
        heartbeat["condition"].update(input_mode="video_clip", video_sha256=digest)
        ws = FakeWebSocket([packet, heartbeat])
        await handler(ws)
        self.assertIn("action", ws.messages[0])
        self.assertEqual(ws.messages[0]["action"].shape, (30, 36))

    async def test_camera_health_and_clip_per_chunk(self):
        policy = RecordingFixture()
        app = make_app(policy, fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        health = next((r.endpoint for r in app.routes if r.path == "/health"))
        self.assertIn("remote_camera_stream", (await health())["supported_input_modes"])
        handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
        ws = CameraStream(self.packet()["state"]["states"], chunks=3)
        await handler(ws)
        self.assertEqual([m["chunk_start_frame"] for m in ws.messages], [0, 20, 40])
        self.assertEqual(policy.seen, [("video", 0, 0), ("video", 20, 1), ("video", 40, 2)])

    async def test_camera_clip_validation(self):
        good = camera_condition(7, 0)
        self.assertEqual(decode_camera_clip(good).shape, (5, 194, 258, 3))
        clips = CameraClips(limit=2)
        with self.assertRaisesRegex(ValueError, "not received"):
            clips.media(camera_condition(1, 0, frames=False))
        for value in range(3):
            clips.keep(dict(condition=camera_condition(value, 20 * value)))
        clip = camera_condition(2, 40, frames=False)
        media = clips.media(clip)
        self.assertEqual((int(media["video"][0, 0, 0, 0]), media["sample_fps"]), (2, 8.0))
        self.assertEqual(clips.media({**clip, "video_sample_fps": 12})["sample_fps"], 12.0)
        for fps in (0, -1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "fps"):
                clips.media({**clip, "video_sample_fps": fps})
        with self.assertRaisesRegex(ValueError, "not received"):
            clips.media(camera_condition(0, 0, frames=False))
        for change in (
            dict(camera_clip_codec="raw"),
            dict(camera_clip_shape=[5, 194, 258, 4]),
            dict(camera_clip_frames_b64=base64.b64encode(zlib.compress(b"x")).decode()),
            dict(camera_clip_frames_b64=good["camera_clip_frames_b64"][:-8]),
        ):
            with self.assertRaises(ValueError):
                decode_camera_clip({**good, **change})
        buffer = io.BytesIO()
        np.save(buffer, np.zeros((5, 4, 4, 3), dtype=np.float32), allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "uint8"):
            decode_camera_clip(
                dict(
                    camera_clip_codec="npy.zlib",
                    camera_clip_shape=[5, 4, 4, 3],
                    camera_clip_frames_b64=base64.b64encode(
                        zlib.compress(buffer.getvalue())
                    ).decode(),
                )
            )

    async def test_media_hash_mismatch(self):
        store = MediaStore()
        self.addCleanup(store.temp.cleanup)
        with self.assertRaises(ValueError):
            store.prepare(
                "video",
                dict(
                    video_sha256="a" * 64,
                    video_filename="test.mp4",
                    video_bytes_b64=base64.b64encode(b"bad").decode(),
                ),
            )

    async def test_no_server_local_path_fallback(self):
        store = MediaStore()
        self.addCleanup(store.temp.cleanup)
        with self.assertRaises(ValueError):
            store.prepare("speech", dict(audio_path="/etc/passwd"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
