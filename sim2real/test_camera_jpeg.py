import argparse
import contextlib
import io
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from motion_bridge import (
    JpegFrameSplitter,
    RemoteCameraJpegProvider,
    RemoteCameraStreamClipProvider,
    build_input_condition,
    build_remote_camera_condition,
    check_camera_stream_head,
    parse_args,
)
from motion_transport import build_request_payload

HERE = Path(__file__).resolve().parent


def make_jpeg(seed: int, size: tuple[int, int] = (64, 48)) -> bytes:
    pixels = np.random.default_rng(seed).integers(
        0, 256, (size[1], size[0], 3), dtype=np.uint8
    )
    out = BytesIO()
    Image.fromarray(pixels).save(out, "JPEG", quality=85)
    return out.getvalue()


def camera_args(**overrides) -> argparse.Namespace:
    values = dict(
        remote_camera_host="127.0.0.1",
        remote_camera_port=0,
        remote_camera_max_age_ms=250.0,
        video_sample_fps=8.0,
        video_size_pixels=50176,
        video_clip_motion_fps=50.0,
        video_config_key="video_clip",
        pose_chunk_frames=30,
        camera_width=640,
        camera_height=480,
        visual_input_mode="remote_camera_stream",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def feed_in_pieces(splitter: JpegFrameSplitter, stream: bytes, sizes) -> list[bytes]:
    out, start = [], 0
    while start < len(stream):
        size = next(sizes)
        out += splitter.feed(stream[start : start + size])
        start += size
    return out


class SplitterTests(unittest.TestCase):
    def setUp(self):
        self.frames = [make_jpeg(seed) for seed in range(4)]
        self.stream = b"".join(self.frames)

    def test_frame_cut_into_arbitrary_pieces(self):
        for step in (1, 2, 3, 7, 100, 4096):
            sizes = iter(lambda: step, None)
            self.assertEqual(
                feed_in_pieces(JpegFrameSplitter(), self.stream, sizes), self.frames
            )
        rng = random.Random(0)
        for _ in range(30):
            sizes = iter(lambda: rng.randint(1, 3000), None)
            self.assertEqual(
                feed_in_pieces(JpegFrameSplitter(), self.stream, sizes), self.frames
            )

    def test_two_frames_in_one_chunk(self):
        splitter = JpegFrameSplitter()
        self.assertEqual(
            splitter.feed(self.frames[0] + self.frames[1]), self.frames[:2]
        )
        self.assertEqual(len(splitter.buffer), 0)

    def test_garbage_before_soi_is_dropped(self):
        frame = self.frames[0]
        for garbage in (
            b"plain garbage",
            b"ends with half a marker \xff",
            b"an end marker \xff\xd9 and \xff\x00",
            b"a fake start \xff\xd8 followed by text",
            b"a fake start \xff\xd8\xff\xe0\x00\x10short",
            b"\xff\xd8",
        ):
            self.assertEqual(JpegFrameSplitter().feed(garbage + frame), [frame])
            for step in (1, 5):
                sizes = iter(lambda: step, None)
                self.assertEqual(
                    feed_in_pieces(JpegFrameSplitter(), garbage + frame, sizes),
                    [frame],
                )
        splitter = JpegFrameSplitter()
        for _ in range(100):
            self.assertEqual(splitter.feed(b"no start marker here \xff"), [])
        self.assertLessEqual(len(splitter.buffer), 1)

    def test_end_marker_inside_header_segment_is_not_the_end(self):
        base = self.frames[1]
        payload = b"\xff\xd9 not the end \xff\xd8\xff\xd9"
        comment = b"\xff\xfe" + (len(payload) + 2).to_bytes(2, "big") + payload
        frame = base[:2] + comment + base[2:]
        Image.open(BytesIO(frame)).load()
        self.assertLess(frame.find(b"\xff\xd9"), len(frame) - 2)
        self.assertEqual(JpegFrameSplitter().feed(frame + base), [frame, base])
        for step in (1, 3, 11):
            sizes = iter(lambda: step, None)
            self.assertEqual(
                feed_in_pieces(JpegFrameSplitter(), frame + base, sizes), [frame, base]
            )

    def test_oversize_frame_raises(self):
        self.assertEqual(JpegFrameSplitter().max_frame_bytes, 4 * 1024 * 1024)
        big = make_jpeg(0, size=(320, 240))
        self.assertGreater(len(big), 20000)
        self.assertLess(len(self.frames[0]), 20000)
        with self.assertRaises(ValueError):
            JpegFrameSplitter(max_frame_bytes=20000).feed(big)
        with self.assertRaises(ValueError):
            sizes = iter(lambda: 500, None)
            feed_in_pieces(JpegFrameSplitter(max_frame_bytes=20000), big, sizes)
        self.assertEqual(
            JpegFrameSplitter(max_frame_bytes=20000).feed(self.stream * 10),
            self.frames * 10,
        )

    def test_scan_continues_from_where_it_stopped(self):
        big = make_jpeg(0, size=(640, 480))
        splitter = JpegFrameSplitter()
        for start in range(0, len(big) - 1000, 1000):
            self.assertEqual(splitter.feed(big[start : start + 1000]), [])
            self.assertTrue(splitter.in_scan)
            self.assertGreaterEqual(splitter.pos, len(splitter.buffer) - 1)


class ProviderSocketTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch("builtins.print")
        patcher.start()
        self.addCleanup(patcher.stop)

    def start_provider(self, **overrides):
        provider = RemoteCameraJpegProvider(camera_args(**overrides))
        provider.start()
        self.addCleanup(provider.close)
        sock = socket.create_connection(
            ("127.0.0.1", provider.listener.getsockname()[1]), timeout=5.0
        )
        self.addCleanup(sock.close)
        return provider, sock

    def wait_frames(self, provider, count):
        deadline = time.time() + 5.0
        while len(provider.frames) < count and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(provider.frames), count)

    def test_interface_matches_the_clip_provider(self):
        provider = RemoteCameraJpegProvider(camera_args(remote_camera_port=18080))
        self.assertEqual(
            provider.source_label, "remote_camera_stream:127.0.0.1:18080"
        )
        self.assertEqual((provider.out_w, provider.out_h), (258, 194))
        self.assertEqual(provider.clip_frames, 5)
        self.assertEqual(provider.sample_fps, 8.0)
        self.assertEqual(provider.max_age_sec, 0.25)
        self.assertEqual(provider.frames.maxlen, 120)
        self.assertIsNone(provider.error)
        self.assertIsNone(provider.stale_error)
        provider.close()

    def test_seq_increases_and_ready_needs_the_clip_time_span(self):
        provider, sock = self.start_provider()
        frames = [make_jpeg(seed) for seed in range(8)]
        sock.sendall(b"".join(frames[:6]))
        with self.assertRaises(TimeoutError):
            provider.wait_ready(0.3)
        self.assertEqual([item[0] for item in provider.frames], [1, 2, 3, 4, 5, 6])
        self.assertEqual([item[2] for item in provider.frames], frames[:6])
        time.sleep(0.4)
        sock.sendall(frames[6][:100])
        time.sleep(0.1)
        self.assertEqual(len(provider.frames), 6)
        sock.sendall(frames[6][100:] + frames[7])
        provider.wait_ready(2.0)
        self.assertEqual([item[0] for item in provider.frames], list(range(1, 9)))
        self.assertEqual([item[2] for item in provider.frames], frames)
        stamps = [item[1] for item in provider.frames]
        self.assertEqual(stamps, sorted(stamps))
        self.assertGreaterEqual(stamps[-1] - stamps[0], 0.6)

    def test_ready_needs_enough_frames(self):
        provider, sock = self.start_provider(pose_chunk_frames=10, video_sample_fps=30.0)
        self.assertEqual(provider.clip_frames, 6)
        sock.sendall(make_jpeg(0))
        time.sleep(0.3)
        sock.sendall(make_jpeg(1))
        with self.assertRaises(TimeoutError):
            provider.wait_ready(0.2)
        sock.sendall(b"".join(make_jpeg(seed) for seed in range(2, 6)))
        provider.wait_ready(2.0)
        self.assertEqual(len(provider.frames), 6)

    def test_buffer_keeps_the_newest_120_frames(self):
        provider, sock = self.start_provider()
        frame = make_jpeg(0)
        sock.sendall(frame * 150)
        deadline = time.time() + 5.0
        while provider.seq < 150 and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(provider.seq, 150)
        self.assertEqual([item[0] for item in provider.frames], list(range(31, 151)))

    def test_stream_end_is_reported(self):
        provider, sock = self.start_provider()
        sock.sendall(make_jpeg(0))
        self.wait_frames(provider, 1)
        sock.close()
        with self.assertRaisesRegex(RuntimeError, "remote camera stream ended"):
            provider.wait_ready(3.0)

    def test_oversize_frame_is_reported(self):
        provider, sock = self.start_provider()
        head = make_jpeg(0)[:-2]
        sock.sendall(head + bytes(4 * 1024 * 1024))
        with self.assertRaisesRegex(RuntimeError, "JPEG frame is larger than"):
            provider.wait_ready(5.0)

    def test_close_releases_the_port(self):
        provider, sock = self.start_provider()
        port = provider.listener.getsockname()[1]
        sock.sendall(make_jpeg(0))
        self.wait_frames(provider, 1)
        provider.close()
        self.assertFalse(provider.reader_thread.is_alive())
        again = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(again.close)
        again.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        again.bind(("127.0.0.1", port))


class ConditionTests(unittest.TestCase):
    def setUp(self):
        self.args = camera_args(remote_camera_port=18080)
        self.provider = RemoteCameraJpegProvider(self.args)
        self.jpegs = [make_jpeg(seed) for seed in range(3)]

    def push(self, count, newest_time, fps=30.0):
        for index in range(count):
            self.provider.seq += 1
            self.provider.frames.append(
                (
                    self.provider.seq,
                    newest_time - (count - 1 - index) / fps,
                    self.jpegs[self.provider.seq % 3],
                )
            )

    def build(self, now, sent, cursor=40):
        with mock.patch.object(time, "perf_counter", return_value=now):
            return build_remote_camera_condition(self.args, self.provider, cursor, sent)

    def test_first_message_carries_the_backlog(self):
        self.push(90, 1000.0)
        sent = set()
        condition = self.build(1000.01, sent)
        frames = condition.pop("camera_frames")
        self.assertEqual([item["seq"] for item in frames], list(range(67, 91)))
        self.assertEqual(sorted(frames[0]), ["age_ms", "jpeg_b64", "seq"])
        self.assertAlmostEqual(frames[-1]["age_ms"], 10.0, places=3)
        self.assertAlmostEqual(frames[0]["age_ms"], 10.0 + 23 * 1000.0 / 30.0, places=3)
        for item in frames:
            self.assertEqual(b64decode(item["jpeg_b64"]), self.jpegs[item["seq"] % 3])
        self.assertAlmostEqual(condition.pop("camera_latest_age_ms"), 10.0, places=3)
        self.assertEqual(
            condition,
            {
                "input_mode": "remote_camera_stream",
                "camera_stream_codec": "jpeg",
                "camera_latest_seq": 90,
                "camera_max_age_ms": 250.0,
                "camera_clip_shape": [5, 194, 258, 3],
                "camera_clip_source": "remote_camera_stream:127.0.0.1:18080",
                "video_config_key": "video_clip",
                "video_clip_start_sec": 0.8,
                "video_clip_duration_sec": 0.6,
                "video_sample_fps": 8.0,
                "video_size_pixels": 50176,
                "video_decoder": "remote_camera_stream",
                "video_clip_motion_fps": 50.0,
            },
        )
        self.assertEqual(sent, {90})

    def test_later_messages_carry_only_new_frames(self):
        self.push(90, 1000.0)
        sent = set()
        self.build(1000.01, sent)
        condition = self.build(1000.03, sent)
        self.assertEqual(condition["camera_frames"], [])
        self.assertEqual(condition["camera_latest_seq"], 90)
        self.assertAlmostEqual(condition["camera_latest_age_ms"], 30.0, places=3)
        self.push(2, 1000.07)
        condition = self.build(1000.08, sent)
        self.assertEqual([item["seq"] for item in condition["camera_frames"]], [91, 92])
        self.assertAlmostEqual(condition["camera_frames"][1]["age_ms"], 10.0, places=3)
        self.assertEqual(condition["camera_latest_seq"], 92)
        self.assertEqual(self.build(1000.09, sent)["camera_frames"], [])
        self.assertEqual(sent, {92})
        again = self.build(1000.09, set())
        self.assertEqual(
            [item["seq"] for item in again["camera_frames"]], list(range(69, 93))
        )
        for _ in range(2):
            self.assertEqual(len(self.build(1000.09, None)["camera_frames"]), 24)

    def test_backlog_waits_for_the_first_fresh_frames(self):
        self.push(30, 1000.0)
        sent = set()
        self.assertEqual(self.build(1000.9, sent)["camera_frames"], [])
        self.assertEqual(sent, set())
        self.push(3, 1000.95)
        condition = self.build(1000.96, sent)
        self.assertEqual([item["seq"] for item in condition["camera_frames"]], [31, 32, 33])

    def test_at_most_64_frames_per_message(self):
        self.push(120, 1000.0, fps=200.0)
        sent = set()
        condition = self.build(1000.01, sent)
        self.assertEqual(
            [item["seq"] for item in condition["camera_frames"]], list(range(57, 121))
        )
        self.push(100, 1000.5, fps=200.0)
        condition = self.build(1000.51, sent)
        self.assertEqual(
            [item["seq"] for item in condition["camera_frames"]], list(range(157, 221))
        )
        self.assertEqual(self.build(1000.52, sent)["camera_frames"], [])

    def test_condition_is_json_and_goes_through_the_request_builder(self):
        self.push(90, 1000.0)
        with mock.patch.object(time, "perf_counter", return_value=1000.01):
            condition = build_input_condition(
                self.args, None, None, 40, None, None, False, set(), self.provider
            )
        condition["client_frame"] = 40
        self.assertEqual(json.loads(json.dumps(condition)), condition)
        payload = json.loads(
            build_request_payload(
                np.zeros(36, dtype=np.float32),
                "",
                np.zeros((8, 8, 3), dtype=np.uint8),
                600,
                0,
                0,
                condition,
            )
        )
        self.assertEqual(payload["condition"], {**condition, "progress_target_frames": 600})
        self.assertNotIn("camera_clip_id", payload["condition"])
        self.assertNotIn("camera_clip_frames_b64", payload["condition"])

    def test_local_stale_guard_is_loose(self):
        self.push(30, 1000.0)
        sent = set()
        condition = self.build(1000.5, sent)
        self.assertAlmostEqual(condition["camera_latest_age_ms"], 500.0, places=3)
        self.assertEqual(condition["camera_max_age_ms"], 250.0)
        self.assertIsNone(self.provider.stale_error)
        self.provider.error = "remote camera stream ended"
        with self.assertRaisesRegex(RuntimeError, "stale.*1200ms > 1000ms"):
            self.build(1001.2, sent)
        self.assertIn("remote camera frame is stale", self.provider.stale_error)
        self.assertIn("remote camera stream ended", self.provider.stale_error)

    def test_local_stale_guard_follows_max_age(self):
        self.args = camera_args(remote_camera_max_age_ms=2000.0)
        self.provider = RemoteCameraJpegProvider(self.args)
        self.push(30, 1000.0)
        self.assertEqual(self.build(1007.9, set())["camera_max_age_ms"], 2000.0)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.build(1008.1, set())
        self.args = camera_args(remote_camera_max_age_ms=0.0)
        self.provider = RemoteCameraJpegProvider(self.args)
        self.push(30, 1000.0)
        self.assertEqual(self.build(1100.0, set())["camera_max_age_ms"], 0.0)
        self.assertIsNone(self.provider.stale_error)

    def test_no_frames_yet(self):
        with self.assertRaisesRegex(RuntimeError, "no frames yet"):
            self.build(1000.0, set())
        self.provider.error = "remote camera stream ended"
        with self.assertRaisesRegex(RuntimeError, "remote camera stream ended"):
            self.build(1000.0, set())

    def test_clip_provider_uploads_each_clip_once(self):
        class ClipProvider:
            source_label = "remote_camera_stream:127.0.0.1:18080"

            def get_clip(self, frame_cursor):
                video = np.full((5, 194, 258, 3), 7, dtype=np.uint8)
                return ("clip-a", video, 3, 7, time.perf_counter())

        sent = set()
        first = build_remote_camera_condition(self.args, ClipProvider(), 40, sent)
        self.assertEqual(
            sorted(first),
            [
                "camera_clip_capture_age_ms",
                "camera_clip_capture_first_seq",
                "camera_clip_capture_last_seq",
                "camera_clip_codec",
                "camera_clip_frames_b64",
                "camera_clip_id",
                "camera_clip_shape",
                "camera_clip_source",
                "input_mode",
                "video_clip_duration_sec",
                "video_clip_motion_fps",
                "video_clip_start_sec",
                "video_config_key",
                "video_decoder",
                "video_sample_fps",
                "video_size_pixels",
            ],
        )
        self.assertEqual(first["camera_clip_codec"], "npy.zlib")
        self.assertEqual(sent, {"clip-a"})
        second = build_remote_camera_condition(self.args, ClipProvider(), 40, sent)
        self.assertNotIn("camera_clip_frames_b64", second)
        self.assertEqual(second["camera_clip_id"], "clip-a")


class TransportArgTests(unittest.TestCase):
    def transport(self, argv=(), env_value=None):
        env = {k: v for k, v in os.environ.items() if k != "REMOTE_CAMERA_TRANSPORT"}
        if env_value is not None:
            env["REMOTE_CAMERA_TRANSPORT"] = env_value
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(sys, "argv", ["motion_bridge.py", *argv]),
        ):
            return parse_args().remote_camera_transport

    def test_default_is_jpeg(self):
        self.assertEqual(self.transport(), "jpeg")
        self.assertEqual(self.transport(env_value=""), "jpeg")

    def test_env_and_flag_select_mpegts(self):
        self.assertEqual(self.transport(env_value="mpegts"), "mpegts")
        self.assertEqual(self.transport(["--remote-camera-transport", "mpegts"]), "mpegts")
        self.assertEqual(
            self.transport(["--remote-camera-transport", "jpeg"], env_value="mpegts"),
            "jpeg",
        )

    def test_unknown_flag_value_is_rejected(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.transport(["--remote-camera-transport", "h264"])

    def test_unknown_env_value_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "REMOTE_CAMERA_TRANSPORT must be jpeg or mpegts"):
            self.transport(env_value="h264")


class StreamFormatTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch("builtins.print")
        patcher.start()
        self.addCleanup(patcher.stop)

    def connect(self, provider):
        provider.start()
        self.addCleanup(provider.close)
        sock = socket.create_connection(("127.0.0.1", provider.listener.getsockname()[1]), timeout=5.0)
        self.addCleanup(sock.close)
        return sock

    def test_head_check(self):
        check_camera_stream_head("jpeg", b"\xff\xd8")
        check_camera_stream_head("mpegts", b"\x47\x40")
        for transport, head, found in (
            ("jpeg", b"\x47\x40", "mpegts"),
            ("mpegts", b"\xff\xd8", "jpeg"),
            ("jpeg", b"\x00\x00", "unknown"),
        ):
            with self.assertRaisesRegex(ValueError, f"camera stream looks like {found} .*REMOTE_CAMERA_TRANSPORT={transport}"):
                check_camera_stream_head(transport, head)

    def test_jpeg_receiver_rejects_mpegts(self):
        provider = RemoteCameraJpegProvider(camera_args())
        sock = self.connect(provider)
        sock.sendall(b"\x47")
        time.sleep(0.1)
        sock.sendall(b"\x40" + bytes(186))
        with self.assertRaisesRegex(RuntimeError, "camera stream looks like mpegts"):
            provider.wait_ready(5.0)
        self.assertEqual(len(provider.frames), 0)

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_mpegts_receiver_checks_the_stream(self):
        provider = RemoteCameraStreamClipProvider(camera_args())
        sock = self.connect(provider)
        sock.sendall(make_jpeg(0) * 30)
        with self.assertRaisesRegex(RuntimeError, "camera stream looks like jpeg"):
            provider.wait_ready(5.0)
        stream = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30",
             "-t", "8", "-c:v", "mpeg2video", "-q:v", "4", "-g", "15", "-bf", "0", "-f", "mpegts", "-"],
            capture_output=True, timeout=60, check=True,
        ).stdout
        provider = RemoteCameraStreamClipProvider(camera_args())
        sock = self.connect(provider)
        sock.sendall(stream)
        provider.wait_ready(10.0)
        self.assertIsNone(provider.error)


class ProbeTests(unittest.TestCase):
    def test_probe_in_both_transports(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if not k.startswith("MOVENS_")}
        server = subprocess.Popen(
            [sys.executable, "-B", str(HERE / "server.py"), "--transport-test", "--host", "127.0.0.1", "--port", str(port)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.addCleanup(server.wait, timeout=10)
        self.addCleanup(server.terminate)
        deadline = time.time() + 30.0
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).close()
                break
            except OSError:
                self.assertIsNone(server.poll())
                self.assertLess(time.time(), deadline)
                time.sleep(0.1)
        from probe import run_probe

        for transport in ("jpeg", "mpegts"):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = run_probe("127.0.0.1", port, "camera", "", None, 2.0, allow_fixture=True, camera_transport=transport)
            self.assertEqual(code, 0)
            self.assertIn(f"PROBE_OK mode=camera camera_transport={transport} chunks=2", out.getvalue())


class CameraForwardTests(unittest.TestCase):
    def test_partial_data_is_forwarded_at_once(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(10.0)
        process = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(HERE / "camera_forward.py"),
                "--port",
                str(listener.getsockname()[1]),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(process.kill)
        conn, _ = listener.accept()
        self.addCleanup(conn.close)
        conn.settimeout(3.0)
        process.stdin.write(b"0123456789")
        process.stdin.flush()
        self.assertEqual(conn.recv(4096), b"0123456789")
        frame = make_jpeg(0, size=(320, 240))
        process.stdin.write(frame)
        process.stdin.flush()
        received = b""
        while len(received) < len(frame):
            received += conn.recv(65536)
        self.assertEqual(received, frame)
        process.stdin.close()
        self.assertEqual(process.wait(timeout=5.0), 0)
        self.assertEqual(conn.recv(4096), b"")


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class CameraStreamScriptTests(unittest.TestCase):
    INPUT_ARGS = [
        "-hide_banner",
        "-loglevel",
        "warning",
        "-f",
        "avfoundation",
        "-framerate",
        "30",
        "-video_size",
        "640x480",
        "-i",
        "0:none",
    ]
    MPEGTS_ARGS = [
        "-an",
        "-c:v",
        "mpeg2video",
        "-q:v",
        "4",
        "-g",
        "15",
        "-bf",
        "0",
        "-muxdelay",
        "0",
        "-muxpreload",
        "0",
        "-f",
        "mpegts",
        "-",
    ]
    JPEG_ARGS = ["-c:v", "mjpeg", "-q:v", "5", "-threads", "1", "-f", "mjpeg", "-"]

    def run_script(self, env_text="", shell="bash", outside=False):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        (root / "sim2real").mkdir()
        (root / "bin").mkdir()
        shutil.copy(HERE / "camera_stream.sh", root / "sim2real" / "camera_stream.sh")
        if env_text:
            (root / ".sim2real.env").write_text(env_text)
        for name in ("ffmpeg", "ssh"):
            stub = root / "bin" / name
            stub.write_text(
                f'#!/bin/sh\nfor arg in "$@"; do printf "%s\\n" "$arg"; done > "{root}/{name}.args"\n'
            )
            stub.chmod(0o755)
        script = root / "sim2real" / "camera_stream.sh" if outside else "sim2real/camera_stream.sh"
        result = subprocess.run(
            [shell, *(["-f"] if shell == "zsh" else []), "-c", f"source {script} unitree@g1"],
            cwd=tempfile.gettempdir() if outside else root,
            env={**os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}"},
            capture_output=True,
            text=True,
            timeout=20,
        )
        calls = [
            (root / f"{name}.args").read_text().splitlines()
            if (root / f"{name}.args").exists()
            else None
            for name in ("ffmpeg", "ssh")
        ]
        return calls[0], calls[1], result.stdout

    def test_default_command_is_jpeg(self):
        ffmpeg_args, ssh_args, _ = self.run_script()
        self.assertEqual(ffmpeg_args, self.INPUT_ARGS + ["-an", "-vf", "scale=320:240"] + self.JPEG_ARGS)
        self.assertEqual(
            ssh_args,
            [
                "-o",
                "ServerAliveInterval=5",
                "-o",
                "ServerAliveCountMax=3",
                "unitree@g1",
                "cd Movens-Zero && python3 -u sim2real/camera_forward.py --port 18080",
            ],
        )
        ffmpeg_args, _, _ = self.run_script("CAMERA_TRANSPORT=mpegts\n")
        self.assertEqual(ffmpeg_args, self.INPUT_ARGS + self.MPEGTS_ARGS)

    def test_jpeg_transport(self):
        ffmpeg_args, ssh_args, _ = self.run_script(
            "CAMERA_TRANSPORT=jpeg\nCAMERA_JPEG_SCALE=\nG1_REPO=robot-checkout\n"
        )
        self.assertEqual(
            ffmpeg_args,
            self.INPUT_ARGS
            + ["-an", "-vf", "null"] + self.JPEG_ARGS,
        )
        self.assertEqual(
            ssh_args[-1],
            "cd robot-checkout && python3 -u sim2real/camera_forward.py --port 18080",
        )
        ffmpeg_args, _, _ = self.run_script(
            "CAMERA_TRANSPORT=jpeg\nCAMERA_JPEG_QUALITY=3\n"
        )
        self.assertEqual(ffmpeg_args[ffmpeg_args.index("-q:v") + 1], "3")
        ffmpeg_args, _, _ = self.run_script("CAMERA_JPEG_SCALE=160:120\n")
        self.assertEqual(ffmpeg_args[ffmpeg_args.index("-vf") + 1], "scale=160:120")

    def test_unknown_transport_runs_nothing(self):
        ffmpeg_args, ssh_args, stdout = self.run_script("CAMERA_TRANSPORT=h264\n")
        self.assertIsNone(ffmpeg_args)
        self.assertIsNone(ssh_args)
        self.assertIn("CAMERA_TRANSPORT must be jpeg or mpegts", stdout)

    def test_sourced_from_another_directory(self):
        for shell in ("bash", "zsh"):
            if shutil.which(shell) is None:
                continue
            ffmpeg_args, ssh_args, _ = self.run_script(
                "CAMERA_TRANSPORT=mpegts\nG1_REPO=elsewhere\n", shell=shell, outside=True
            )
            self.assertEqual(ffmpeg_args, self.INPUT_ARGS + self.MPEGTS_ARGS, shell)
            self.assertEqual(
                ssh_args[-1], "cd elsewhere && python3 -u sim2real/camera_forward.py --port 18080", shell
            )

    def test_script_style(self):
        text = (HERE / "camera_stream.sh").read_text()
        self.assertFalse(text.startswith("#!"))
        self.assertNotIn("set -e", text)
        self.assertNotIn(":-", text)


if __name__ == "__main__":
    unittest.main()
