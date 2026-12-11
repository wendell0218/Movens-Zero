import asyncio
import base64
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import zlib
import numpy as np
from PIL import Image
from starlette.websockets import WebSocketDisconnect
from server import make_app, server_settings, CameraClips, MediaStore, TransportFixture, decode_camera_clip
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
        self.ticks = []

    def infer(self, state, mode, prompt, media, frame, target, previous=None):
        self.ticks.append(time.monotonic())
        self.seen.append((mode, frame, int(media["video"][0, 0, 0, 0])))
        return super().infer(state, mode, prompt, media, frame, target, previous)


def stream_entries(count, rate, newest_age=5.0, first=0, skip=()):
    return [
        (first + i, newest_age + (count - 1 - i) * 1000.0 / rate)
        for i in range(count)
        if first + i not in skip
    ]


def stream_condition(frame, entries, sample_fps=8.0, clip_frames=5, **changes):
    frames = []
    for seq, age_ms in entries:
        buffer = io.BytesIO()
        Image.new("RGB", (64, 48), (seq % 256,) * 3).save(buffer, "JPEG", quality=95)
        frames.append(
            dict(seq=seq, age_ms=age_ms, jpeg_b64=base64.b64encode(buffer.getvalue()).decode())
        )
    condition = dict(
        input_mode="remote_camera_stream",
        progress_target_frames=300,
        client_frame=frame,
        camera_stream_codec="jpeg",
        camera_clip_shape=[clip_frames, 194, 258, 3],
        video_sample_fps=sample_fps,
        camera_frames=frames,
    )
    condition.update(changes)
    return condition


def stream_clips(entries, at=100.0, **changes):
    clips = CameraClips()
    with mock.patch("server.time.monotonic", return_value=at):
        for index in range(0, len(entries), 60):
            clips.keep(dict(condition=stream_condition(0, entries[index : index + 60], **changes)))
    return clips


def stream_media(clips, at=100.0, **changes):
    with mock.patch("server.time.monotonic", return_value=at):
        return clips.media(stream_condition(0, [], **changes))


class JpegStream(CameraStream):
    def __init__(self, state, chunks, rate=30.0, freeze=False, **changes):
        super().__init__(state, chunks)
        self.rate = rate
        self.start = time.monotonic() - 1.0
        self.next_seq = 0
        self.freeze = freeze
        self.frozen = None
        self.changes = changes
        self.sent = []

    async def receive_text(self):
        await asyncio.sleep(0.01)
        if len(self.messages) >= self.chunks:
            raise WebSocketDisconnect()
        now = time.monotonic()
        if self.freeze and self.messages and self.frozen is None:
            self.frozen = now
        latest = int(((self.frozen or now) - self.start) * self.rate)
        ages = lambda seq: (now - self.start - seq / self.rate) * 1000.0
        first = max(self.next_seq, latest - 24)
        self.next_seq = latest + 1
        condition = stream_condition(
            20 * len(self.messages),
            [(seq, ages(seq)) for seq in range(first, latest + 1)],
            camera_latest_seq=latest,
            camera_latest_age_ms=ages(latest),
            **self.changes,
        )
        return encode(dict(state={"states": self.state}, instruction="", condition=condition))

    async def send_text(self, text):
        self.sent.append(time.monotonic())
        await super().send_text(text)


class TextStream(CameraStream):
    def __init__(self, packet, chunks):
        super().__init__(packet["state"]["states"], chunks)
        self.packet = packet
        self.sent = []

    async def receive_text(self):
        await asyncio.sleep(0.01)
        if len(self.messages) >= self.chunks:
            raise WebSocketDisconnect()
        condition = dict(self.packet["condition"], client_frame=20 * len(self.messages))
        return encode(dict(self.packet, condition=condition))

    async def send_text(self, text):
        self.sent.append(time.monotonic())
        await super().send_text(text)


class SlowFixture(TransportFixture):
    def __init__(self, seconds):
        self.seconds = seconds

    def infer(self, state, mode, prompt, media, frame, target, previous=None):
        time.sleep(self.seconds)
        return super().infer(state, mode, prompt, media, frame, target, previous)


class SlowAfterPreflight(SlowFixture):
    calls = 0

    def infer(self, *args, **kwargs):
        self.calls += 1
        if self.calls <= 3:
            return TransportFixture.infer(self, *args, **kwargs)
        return super().infer(*args, **kwargs)


class LateAckStream(TextStream):
    def __init__(self, packet, chunks, late_index, late_seconds, limit_ms=None):
        super().__init__(packet, chunks)
        self.late_index, self.late_seconds, self.limit_ms = late_index, late_seconds, limit_ms

    async def receive_text(self):
        await asyncio.sleep(0.01)
        if len(self.messages) >= self.chunks or any("error" in message for message in self.messages):
            raise WebSocketDisconnect()
        acked = len(self.messages)
        if acked == self.late_index + 1 and time.monotonic() - self.sent[self.late_index] < self.late_seconds:
            acked -= 1
        condition = dict(self.packet["condition"], client_frame=20 * acked)
        if self.limit_ms is not None:
            condition["reference_late_limit_ms"] = self.limit_ms
        return encode(dict(self.packet, condition=condition))


class GapStream(TextStream):
    def __init__(self, packet, chunks, gap_index, gap_seconds, limit_ms=None, drop=False):
        super().__init__(packet, chunks)
        self.gap_index, self.gap_seconds, self.limit_ms, self.gap_state, self.drop = gap_index, gap_seconds, limit_ms, 0, drop

    async def receive_text(self):
        await asyncio.sleep(0.01)
        if self.gap_state == 1:
            self.gap_state = 2
            await asyncio.sleep(self.gap_seconds)
            if self.drop:
                self.dropped = time.monotonic()
                raise WebSocketDisconnect()
        if len(self.messages) >= self.chunks or any("error" in message for message in self.messages):
            raise WebSocketDisconnect()
        if self.gap_state == 0 and len(self.messages) == self.gap_index + 1:
            self.gap_state = 1
        condition = dict(self.packet["condition"], client_frame=20 * len(self.messages))
        if self.limit_ms is not None:
            condition["reference_late_limit_ms"] = self.limit_ms
        return encode(dict(self.packet, condition=condition))


class JpegThawStream(JpegStream):
    def __init__(self, state, chunks, thaw, **changes):
        super().__init__(state, chunks, freeze=True, **changes)
        self.thaw = thaw

    async def receive_text(self):
        if self.frozen is not None and time.monotonic() - self.frozen > self.thaw:
            self.freeze, self.frozen = False, None
        return await super().receive_text()


class CameraStreamTests(unittest.TestCase):
    def test_selects_newest_frames_at_sample_rate(self):
        clips = stream_clips(stream_entries(40, 30.0), sample_fps=10.0)
        media = stream_media(clips, at=100.01, sample_fps=10.0)
        self.assertEqual(clips.used["seqs"], [27, 30, 33, 36, 39])
        self.assertTrue(all(type(seq) is int for seq in clips.used["seqs"]))
        self.assertEqual((media["video"].shape, media["video"].dtype), ((5, 194, 258, 3), np.uint8))
        self.assertEqual(media["sample_fps"], 10.0)
        pixels = media["video"][:, 97, 129, 1].astype(int)
        self.assertLessEqual(np.abs(pixels - [27, 30, 33, 36, 39]).max(), 1)
        self.assertAlmostEqual(clips.used["age_ms"], 15.0, places=3)
        self.assertAlmostEqual(clips.used["fps"], 30.0, places=3)
        clips = stream_clips(stream_entries(40, 30.0, skip=(33,)), sample_fps=10.0)
        stream_media(clips, sample_fps=10.0)
        self.assertEqual(clips.used["seqs"], [27, 30, 34, 36, 39])
        clips = stream_clips(stream_entries(11, 30.0), sample_fps=10.0)
        stream_media(clips, sample_fps=10.0)
        self.assertEqual(clips.used["seqs"], [0, 1, 4, 7, 10])

    def test_stream_rate_estimate(self):
        entries = [(seq, age + 1875.0) for seq, age in stream_entries(30, 10.0, 105.0)]
        clips = stream_clips(entries + stream_entries(90, 48.0, first=30))
        stream_media(clips)
        self.assertAlmostEqual(clips.used["fps"], 48.0, places=3)
        self.assertEqual(clips.used["seqs"], [95, 101, 107, 113, 119])
        clips = stream_clips(stream_entries(13, 60.0), clip_frames=2)
        stream_media(clips, clip_frames=2)
        self.assertEqual((clips.used["fps"], clips.used["seqs"]), (30.0, [8, 12]))
        clips = stream_clips(stream_entries(2, 2.0), clip_frames=1)
        stream_media(clips, clip_frames=1)
        self.assertEqual((clips.used["fps"], clips.used["seqs"]), (30.0, [1]))
        clips = stream_clips(stream_entries(5, 4.0), clip_frames=2)
        stream_media(clips, clip_frames=2)
        self.assertEqual((clips.used["fps"], clips.used["seqs"]), (5.0, [3, 4]))
        clips = stream_clips(stream_entries(100, 200.0), clip_frames=2)
        stream_media(clips, clip_frames=2)
        self.assertEqual((clips.used["fps"], clips.used["seqs"]), (120.0, [84, 99]))

    def test_too_little_history(self):
        clips = stream_clips(stream_entries(10, 30.0), sample_fps=10.0)
        with self.assertRaisesRegex(ValueError, "too little history"):
            stream_media(clips, sample_fps=10.0)
        self.assertIsNone(clips.used)
        with self.assertRaisesRegex(ValueError, "not received"):
            stream_media(CameraClips())

    def test_stale_frame(self):
        clips = stream_clips(stream_entries(40, 30.0))
        with self.assertRaisesRegex(ValueError, "remote camera frame is stale"):
            stream_media(clips, at=100.3)
        self.assertIsNone(clips.used)
        with mock.patch("server.time.monotonic", return_value=100.3):
            self.assertIsNone(clips.media(stream_condition(0, []), True))
        self.assertIsNone(clips.used)
        with mock.patch("server.time.monotonic", return_value=100.1):
            self.assertEqual(clips.media(stream_condition(0, []), True)["video"].shape, (5, 194, 258, 3))
        stream_media(clips, at=100.3, camera_max_age_ms=400.0)
        self.assertAlmostEqual(clips.used["age_ms"], 305.0, places=3)
        with self.assertRaisesRegex(ValueError, "stale"):
            stream_media(clips, at=100.03, camera_max_age_ms=30.0)
        stream_media(clips, at=103.0, camera_max_age_ms=0.0)
        self.assertAlmostEqual(clips.used["age_ms"], 3005.0, places=3)

    def test_latest_age_refines_capture_time(self):
        clips = stream_clips(stream_entries(40, 30.0, newest_age=20.0))
        for at, age in ((100.01, 35.0), (100.02, 30.0)):
            with mock.patch("server.time.monotonic", return_value=at):
                clips.keep(dict(condition=stream_condition(
                    0, [], camera_latest_seq=39, camera_latest_age_ms=age)))
        stream_media(clips, at=100.02)
        self.assertAlmostEqual(clips.used["age_ms"], 45.0, places=3)

    def test_buffer_limits_and_bad_frames(self):
        clips = stream_clips(stream_entries(60, 30.0))
        with mock.patch("server.time.monotonic", return_value=102.0):
            clips.keep(dict(condition=stream_condition(0, stream_entries(60, 30.0, first=60))))
            clips.keep(dict(condition=stream_condition(0, stream_entries(10, 30.0, first=120))))
        self.assertEqual((len(clips.frames), min(clips.frames), max(clips.frames)), (120, 10, 129))
        self.assertEqual(clips.failure, "")
        bad = stream_condition(0, stream_entries(1, 30.0))
        png = io.BytesIO()
        Image.new("RGB", (8, 8)).save(png, "PNG")
        for change in (
            dict(jpeg_b64=base64.b64encode(png.getvalue()).decode()),
            dict(jpeg_b64=bad["camera_frames"][0]["jpeg_b64"][:-12]),
            dict(jpeg_b64="@@@"),
            dict(age_ms=float("nan")),
        ):
            clips = stream_clips(stream_entries(40, 30.0))
            clips.keep(dict(condition={**bad, "camera_frames": [{**bad["camera_frames"][0], **change}]}))
            with self.assertRaisesRegex(ValueError, "Invalid camera stream frame"):
                stream_media(clips)
        for condition in (
            stream_condition(0, stream_entries(65, 30.0)),
            {**bad, "camera_clip_shape": [5, 194, 258, 4]},
            {**bad, "camera_clip_shape": [64, 194, 258, 3]},
        ):
            clips = stream_clips(stream_entries(40, 30.0))
            clips.keep(dict(condition=condition))
            with self.assertRaisesRegex(ValueError, "Invalid camera stream frame"):
                stream_media(clips)

    def test_npy_clip_path_ignores_stream_frames(self):
        clips = stream_clips(stream_entries(40, 30.0))
        stream_media(clips)
        self.assertEqual(len(clips.used["seqs"]), 5)
        clips.keep(dict(condition=camera_condition(7, 0)))
        media = clips.media(camera_condition(7, 0, frames=False))
        self.assertEqual(int(media["video"][0, 0, 0, 0]), 7)
        self.assertIsNone(clips.used)
        self.assertEqual(len(clips.frames), 40)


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

    async def test_camera_stream_reports_used_frames(self):
        policy = RecordingFixture()
        app = make_app(policy, fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
        ws = JpegStream(self.packet()["state"]["states"], chunks=3)
        await handler(ws)
        self.assertEqual([m["chunk_start_frame"] for m in ws.messages], [0, 20, 40])
        newest = []
        for message, seen in zip(ws.messages, policy.seen):
            seqs = message["camera_used_seqs"]
            self.assertEqual((len(seqs), seqs), (5, sorted(set(seqs))))
            self.assertLessEqual(abs(seen[2] - seqs[0]), 1)
            self.assertTrue(0 <= message["camera_used_age_ms"] < 120, message["camera_used_age_ms"])
            self.assertAlmostEqual(message["camera_stream_fps"], 30.0, delta=1.5)
            self.assertTrue(12 <= seqs[-1] - seqs[0] <= 17, seqs)
            newest.append(seqs[-1])
        self.assertTrue(3 <= newest[1] - newest[0] <= 10, newest)
        self.assertTrue(9 <= newest[2] - newest[1] <= 15, newest)

    async def test_camera_stream_stale_stops_session(self):
        app = make_app(RecordingFixture(), fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
        ws = JpegStream(
            self.packet()["state"]["states"], chunks=3, freeze=True, camera_max_age_ms=100.0
        )
        await handler(ws)
        self.assertEqual(len(ws.messages), 2)
        self.assertIn("camera_used_seqs", ws.messages[0])
        self.assertIn("remote camera frame is stale", ws.messages[1]["error"])

    async def test_npy_clip_reply_has_no_stream_fields(self):
        policy = RecordingFixture()
        app = make_app(policy, fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
        ws = CameraStream(self.packet()["state"]["states"], chunks=2)
        await handler(ws)
        self.assertEqual(policy.seen, [("video", 0, 0), ("video", 20, 1)])
        for message in ws.messages:
            self.assertEqual(
                sorted(message),
                sorted(
                    "action protocol_version action_horizon action_exec_horizon rtc_overlap action_dim"
                    " model_action_dim representation chunk_start_frame chunk_version version"
                    " controller_generated_frames controller_t overlap_exact inference_seconds"
                    " checkpoint_sha256 backend".split()
                ),
            )

    async def test_infer_budget_env(self):
        for value, expected in ((None, 0.12), ("", 0.12), ("0.14", 0.14), ("0.08", 0.08), ("0.18", 0.18)):
            with mock.patch.dict(os.environ):
                os.environ.pop("MOVENS_INFER_BUDGET_SECONDS", None)
                if value is not None:
                    os.environ["MOVENS_INFER_BUDGET_SECONDS"] = value
                app = make_app(TransportFixture(), fixture=True)
            self.addCleanup(app.state.media_store.temp.cleanup)
            self.assertEqual(app.state.infer_budget, expected)
        for value in ("0.01", "0.5", "abc", "nan"):
            with mock.patch.dict(os.environ, {"MOVENS_INFER_BUDGET_SECONDS": value}):
                with self.assertRaisesRegex(ValueError, "MOVENS_INFER_BUDGET_SECONDS must be a number from 0.08 to 0.18"):
                    make_app(TransportFixture(), fixture=True)
        leads = {}
        for value in ("0.18", "0.08"):
            policy = RecordingFixture()
            with mock.patch.dict(os.environ, {"MOVENS_INFER_BUDGET_SECONDS": value, "MOVENS_EMIT_DELAY_SECONDS": "0"}):
                app = make_app(policy, fixture=True)
            self.addCleanup(app.state.media_store.temp.cleanup)
            handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
            ws = JpegStream(self.packet()["state"]["states"], chunks=2)
            await handler(ws)
            leads[value] = ws.sent[1] - policy.ticks[1]
            self.assertAlmostEqual(ws.sent[1] - ws.sent[0], 0.4, delta=0.03)
        self.assertAlmostEqual(leads["0.18"], 0.18, delta=0.03)
        self.assertAlmostEqual(leads["0.08"], 0.08, delta=0.03)

    async def test_emit_delay_env(self):
        for value, expected in ((None, 0.06), ("", 0.06), ("0", 0.0), ("0.12", 0.12), ("0.14", 0.14)):
            with mock.patch.dict(os.environ):
                os.environ.pop("MOVENS_EMIT_DELAY_SECONDS", None)
                if value is not None:
                    os.environ["MOVENS_EMIT_DELAY_SECONDS"] = value
                app = make_app(TransportFixture(), fixture=True)
            self.addCleanup(app.state.media_store.temp.cleanup)
            self.assertEqual(app.state.emit_delay, expected)
        for value in ("-1", "0.5", "x"):
            with mock.patch.dict(os.environ, {"MOVENS_EMIT_DELAY_SECONDS": value}):
                with self.assertRaisesRegex(ValueError, "MOVENS_EMIT_DELAY_SECONDS must be a number from 0.0 to 0.14"):
                    make_app(TransportFixture(), fixture=True)
        policy = RecordingFixture()
        with mock.patch.dict(os.environ, {"MOVENS_EMIT_DELAY_SECONDS": "0.06", "MOVENS_INFER_BUDGET_SECONDS": "0.12"}):
            app = make_app(policy, fixture=True)
            text_app = make_app(TransportFixture(), fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        self.addCleanup(text_app.state.media_store.temp.cleanup)
        handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
        ws = JpegStream(self.packet()["state"]["states"], chunks=7)
        await handler(ws)
        for index, expected in enumerate((0.0, 0.02, 0.04, 0.06, 0.06, 0.06, 0.06)):
            self.assertAlmostEqual(ws.sent[index] - ws.sent[0] - 0.4 * index, expected, delta=0.012)
        for index in range(1, 7):
            self.assertAlmostEqual(ws.sent[index] - policy.ticks[index], 0.12, delta=0.03)
        self.assertEqual(text_app.state.emit_delay, 0.06)
        handler = next((r.endpoint for r in text_app.routes if r.path == "/ws"))
        ws = TextStream(self.packet(), chunks=4)
        await handler(ws)
        for index in range(4):
            self.assertAlmostEqual(ws.sent[index] - ws.sent[0] - 0.4 * index, 0.0, delta=0.012)

    def test_switch_settings(self):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("MOVENS_")}
        with mock.patch.dict(os.environ, clean, clear=True):
            self.assertEqual(server_settings(), dict(infer_budget=0.12, emit_delay=0.06, batched_cfg=True, startup_warmup=True, auto_zoom=False))
            for name, key, default in (("MOVENS_BATCHED_CFG", "batched_cfg", True), ("MOVENS_STARTUP_WARMUP", "startup_warmup", True), ("MOVENS_AUTO_ZOOM", "auto_zoom", False)):
                for value, expected in (("", default), ("1", True), ("0", False)):
                    with mock.patch.dict(os.environ, {name: value}):
                        self.assertEqual(server_settings()[key], expected)
                for value in ("2", "yes", "true"):
                    with mock.patch.dict(os.environ, {name: value}):
                        with self.assertRaisesRegex(ValueError, f"{name} must be 0 or 1"):
                            server_settings()
        done = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).with_name("server.py")), "--transport-test", "--port", "1"],
            env=dict(clean, MOVENS_EMIT_DELAY_SECONDS="abc"), capture_output=True, text=True, timeout=60,
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("MOVENS_EMIT_DELAY_SECONDS must be a number from 0.0 to 0.14, got 'abc'", done.stderr)

    async def test_emit_delay_keeps_rtc_deadline(self):
        counts = {}
        for delay, chunks in (("0.14", 9), ("0", 4)):
            with mock.patch.dict(os.environ, {"MOVENS_EMIT_DELAY_SECONDS": delay, "MOVENS_INFER_BUDGET_SECONDS": "0.08"}):
                app = make_app(SlowFixture(0.15))
            self.addCleanup(app.state.media_store.temp.cleanup)
            handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
            ws = JpegStream(self.packet()["state"]["states"], chunks=chunks)
            await handler(ws)
            counts[delay] = sum("action" in message for message in ws.messages)
            if delay == "0.14":
                self.assertIn("RTC deadline exceeded", ws.messages[-1]["error"])
        self.assertIn(counts["0.14"], (5, 6, 7))
        self.assertEqual(counts["0"], 4)

    async def test_late_ack_allowance(self):
        for limit in (None, 180):
            app = make_app(TransportFixture(), fixture=True)
            self.addCleanup(app.state.media_store.temp.cleanup)
            handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
            ws = LateAckStream(self.packet(), 4, late_index=1, late_seconds=0.75, limit_ms=limit)
            await handler(ws)
            self.assertEqual(sum("action" in message for message in ws.messages), 2)
            self.assertIn("missed the RTC overlap deadline", ws.messages[-1]["error"])
            self.assertAlmostEqual(ws.sent[2] - ws.sent[1], 0.58, delta=0.05)
        app = make_app(TransportFixture(), fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
        ws = LateAckStream(self.packet(), 4, late_index=1, late_seconds=0.75, limit_ms=1000)
        await handler(ws)
        self.assertEqual(sum("action" in message for message in ws.messages), 4)
        self.assertEqual([message["chunk_start_frame"] for message in ws.messages], [0, 20, 40, 60])
        self.assertAlmostEqual(ws.sent[2] - ws.sent[1], 0.75, delta=0.06)
        self.assertAlmostEqual(ws.sent[3] - ws.sent[1], 0.80, delta=0.05)

    async def test_late_ack_allowance_rtc_deadline(self):
        for limit, seconds, actions in ((None, 0.12, 2), (1000, 0.12, 4)):
            app = make_app(SlowFixture(seconds))
            self.addCleanup(app.state.media_store.temp.cleanup)
            handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
            ws = LateAckStream(self.packet(), 4, late_index=1, late_seconds=0.5, limit_ms=limit)
            await handler(ws)
            self.assertEqual(sum("action" in message for message in ws.messages), actions, (limit, seconds))
            if actions < 4:
                self.assertIn("deadline exceeded", ws.messages[-1]["error"])
        for limit, seconds, actions in ((None, 0.2, 1), (1000, 0.2, 4), (1000, 1.4, 1)):
            app = make_app(SlowAfterPreflight(seconds))
            self.addCleanup(app.state.media_store.temp.cleanup)
            handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
            ws = LateAckStream(self.packet(), 4, late_index=1, late_seconds=0.0, limit_ms=limit)
            await handler(ws)
            self.assertEqual(sum("action" in message for message in ws.messages), actions, (limit, seconds))
            if actions < 4:
                self.assertIn(f"RTC deadline exceeded: inference={seconds}", ws.messages[-1]["error"])
            else:
                self.assertFalse(any("error" in message for message in ws.messages), ws.messages)

    async def test_late_limit_odd_values(self):
        for value, late, actions in (("abc", 0.0, 4), ([1], 0.0, 4), ({"a": 1}, 0.0, 4), (10**400, 0.0, 4), ("NaN", 0.0, 4), ("abc", 0.75, 2)):
            app = make_app(TransportFixture(), fixture=True)
            self.addCleanup(app.state.media_store.temp.cleanup)
            handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
            ws = LateAckStream(self.packet(), 4, late_index=1, late_seconds=late, limit_ms=value)
            await handler(ws)
            self.assertEqual(sum("action" in message for message in ws.messages), actions, (str(value)[:20], late))
            if actions < 4:
                self.assertIn("missed the RTC overlap deadline", ws.messages[-1]["error"])

    async def test_disconnect_during_wait(self):
        with mock.patch.dict(os.environ, {"MOVENS_INFER_BUDGET_SECONDS": "0.08"}):
            app = make_app(TransportFixture(), fixture=True)
        self.addCleanup(app.state.media_store.temp.cleanup)
        handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
        ws = GapStream(self.packet(), 4, gap_index=0, gap_seconds=0.5, limit_ms=1000, drop=True)
        await handler(ws)
        self.assertEqual(sum("action" in message for message in ws.messages), 1)
        self.assertLess(time.monotonic() - ws.dropped, 0.15)

    async def test_stale_observation_waits_within_allowance(self):
        for limit, gap, actions in ((None, 0.6, 1), (180, 0.6, 1), (1000, 0.6, 4), (1000, 3.0, 1)):
            with mock.patch.dict(os.environ, {"MOVENS_INFER_BUDGET_SECONDS": "0.08"}):
                app = make_app(TransportFixture(), fixture=True)
            self.addCleanup(app.state.media_store.temp.cleanup)
            handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
            ws = GapStream(self.packet(), 4, gap_index=0, gap_seconds=gap, limit_ms=limit)
            await handler(ws)
            self.assertEqual(sum("action" in message for message in ws.messages), actions, (limit, gap))
            if actions == 4:
                self.assertAlmostEqual(ws.sent[1] - ws.sent[0], 0.63, delta=0.06)
                self.assertAlmostEqual(ws.sent[2] - ws.sent[0], 0.80, delta=0.05)
                self.assertAlmostEqual(ws.sent[3] - ws.sent[0], 1.20, delta=0.05)
            else:
                self.assertEqual(ws.messages[-1]["error"], "Stale websocket observation")
                self.assertAlmostEqual(ws.sent[1] - ws.sent[0], 1.4 if limit == 1000 else 0.32, delta=0.06)

    async def test_stale_camera_waits_within_allowance(self):
        state = self.packet()["state"]["states"]
        for limit, thaw, actions in ((None, 0.45, 1), (1000, 0.45, 4), (1000, 30.0, 1)):
            app = make_app(RecordingFixture(), fixture=True)
            self.addCleanup(app.state.media_store.temp.cleanup)
            handler = next((r.endpoint for r in app.routes if r.path == "/ws"))
            changes = dict(camera_max_age_ms=100.0)
            if limit is not None:
                changes["reference_late_limit_ms"] = limit
            ws = JpegThawStream(state, 4, thaw, **changes)
            await handler(ws)
            self.assertEqual(sum("action" in message for message in ws.messages), actions, (limit, thaw))
            if actions == 4:
                self.assertTrue(all(0 <= message["camera_used_age_ms"] <= 100 for message in ws.messages), ws.messages)
                self.assertAlmostEqual(ws.sent[1] - ws.sent[0], 0.50, delta=0.05)
                self.assertAlmostEqual(ws.sent[2] - ws.sent[0], 0.80, delta=0.05)
            else:
                self.assertIn("remote camera frame is stale", ws.messages[-1]["error"])
                self.assertAlmostEqual(ws.sent[1] - ws.sent[0], 1.4 if limit == 1000 else 0.30, delta=0.06)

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
