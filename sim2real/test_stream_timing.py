import os
import unittest
import subprocess
import sys
from pathlib import Path
from unittest import mock
import contextlib
import io
import re
import tempfile
import time
import numpy as np
from protocol import encode, response
import motion_bridge
from motion_bridge import next_reference_deadline


class TimingTests(unittest.TestCase):
    def test_jitter_does_not_shift_timeline(self):
        deadline = None
        for i in range(15):
            actual = 10 + i * 0.4 + (0.08 if i == 3 else 0)
            deadline = next_reference_deadline(deadline, actual, 20)
            self.assertAlmostEqual(deadline, 10 + (i + 1) * 0.4)

    def test_first_send_anchors_actual_time(self):
        self.assertAlmostEqual(next_reference_deadline(None, 123.456, 20), 123.856)

    def test_final_partial_advance(self):
        self.assertAlmostEqual(next_reference_deadline(20, 20.08, 6), 20.12)

    def test_reject_nonpositive_advance(self):
        with self.assertRaises(ValueError):
            next_reference_deadline(1, 1, 0)

    def test_preview_margin(self):
        for margin, padding in ((4, 40), (10, 46)):
            with mock.patch.object(motion_bridge, "WBC_PREVIEW_MARGIN_FRAMES", margin):
                self.assertEqual(motion_bridge.wbc_preview_padding_frames(20, 30), padding)
        code = (
            "import importlib, os, motion_bridge\n"
            "for value in (None, '', '4', '7', '10', '1', '3', '11', '99', '6.5', 'abc'):\n"
            "    os.environ.pop('MOVENS_PREVIEW_MARGIN_FRAMES', None)\n"
            "    if value is not None: os.environ['MOVENS_PREVIEW_MARGIN_FRAMES'] = value\n"
            "    try:\n"
            "        importlib.reload(motion_bridge)\n"
            "        print(motion_bridge.WBC_PREVIEW_MARGIN_FRAMES, motion_bridge.wbc_preview_padding_frames(20, 30))\n"
            "    except ValueError as exc:\n"
            "        print('error' if 'MOVENS_PREVIEW_MARGIN_FRAMES must be an integer from 4 to 10' in str(exc) else exc)\n"
        )
        done = subprocess.run(
            [sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=60,
            cwd=Path(motion_bridge.__file__).resolve().parent,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(
            done.stdout.split(),
            ["10", "46", "10", "46", "4", "40", "7", "43", "10", "46"] + ["error"] * 6,
        )

    def test_invalid_bridge_settings(self):
        code = (
            "import importlib, os, motion_bridge\n"
            "cases = [('MOVENS_JOINT_LIMIT_CLIP', v) for v in ('', '0', '1', '2', 'yes')]\n"
            "cases += [('MOVENS_MAX_REFERENCE_LATE_MS', v) for v in ('', '180', '2000', '179', '2001', 'nan', 'inf', 'abc')]\n"
            "cases += [('REMOTE_CAMERA_TRANSPORT', v) for v in ('', 'jpeg', 'mpegts', 'JPEG', 'h264')]\n"
            "for name, value in cases:\n"
            "    os.environ[name] = value\n"
            "    try:\n"
            "        importlib.reload(motion_bridge)\n"
            "        print(name, repr(value), motion_bridge.bridge_env_settings())\n"
            "    except ValueError as exc:\n"
            "        print(name, repr(value), 'error', str(exc).startswith(name + ' must be'))\n"
            "    del os.environ[name]\n"
        )
        done = subprocess.run(
            [sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=60,
            cwd=Path(motion_bridge.__file__).resolve().parent,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = done.stdout.splitlines()
        self.assertEqual(lines[:3], [
            "MOVENS_JOINT_LIMIT_CLIP '' (10, True, 1000.0, 'jpeg')",
            "MOVENS_JOINT_LIMIT_CLIP '0' (10, False, 1000.0, 'jpeg')",
            "MOVENS_JOINT_LIMIT_CLIP '1' (10, True, 1000.0, 'jpeg')",
        ])
        self.assertEqual(lines[5:8], [
            "MOVENS_MAX_REFERENCE_LATE_MS '' (10, True, 1000.0, 'jpeg')",
            "MOVENS_MAX_REFERENCE_LATE_MS '180' (10, True, 180.0, 'jpeg')",
            "MOVENS_MAX_REFERENCE_LATE_MS '2000' (10, True, 2000.0, 'jpeg')",
        ])
        self.assertEqual(lines[13:16], [
            "REMOTE_CAMERA_TRANSPORT '' (10, True, 1000.0, 'jpeg')",
            "REMOTE_CAMERA_TRANSPORT 'jpeg' (10, True, 1000.0, 'jpeg')",
            "REMOTE_CAMERA_TRANSPORT 'mpegts' (10, True, 1000.0, 'mpegts')",
        ])
        errors = lines[3:5] + lines[8:13] + lines[16:]
        self.assertEqual(len(lines), 18)
        self.assertTrue(all(line.endswith(" error True") for line in errors), errors)

    def test_max_reference_late_argument(self):
        for value, expected in ((None, 1000.0), ("", 1000.0), ("180", 180.0), ("600", 600.0)):
            env = {k: v for k, v in os.environ.items() if k != "MOVENS_MAX_REFERENCE_LATE_MS"}
            if value is not None:
                env["MOVENS_MAX_REFERENCE_LATE_MS"] = value
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(sys, "argv", ["motion_bridge.py"]):
                self.assertEqual(motion_bridge.parse_args().max_reference_late_ms, expected)
        with mock.patch.object(sys, "argv", ["motion_bridge.py", "--max-reference-late-ms", "300"]):
            self.assertEqual(motion_bridge.parse_args().max_reference_late_ms, 300.0)
        for value in ("abc", "100", "5000"):
            with mock.patch.dict(os.environ, {"MOVENS_MAX_REFERENCE_LATE_MS": value}), mock.patch.object(sys, "argv", ["motion_bridge.py"]):
                with self.assertRaisesRegex(ValueError, "MOVENS_MAX_REFERENCE_LATE_MS must be a number from 180 to 2000"):
                    motion_bridge.parse_args()

    def test_late_reference_publication(self):
        actions = np.zeros((30, 36), np.float32)
        actions[:, 31], actions[:, 32] = 0.78, 1.0
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        validate = motion_bridge.validate_and_record_chunk

        def run(schedule, limit):
            published, sent, link = [], [], {"t0": None, "next": 0, "closed": False}

            class FakeWS:
                def settimeout(self, value):
                    pass

                def send(self, payload):
                    sent.append(payload)

                def close(self):
                    link["closed"] = True

                def recv(self):
                    link["t0"] = link["t0"] or time.perf_counter()
                    k = link["next"]
                    due = schedule[k] if k < len(schedule) else None
                    while due is None or time.perf_counter() < link["t0"] + due:
                        if link["closed"]:
                            raise ConnectionError("closed by bridge")
                        time.sleep(0.002)
                    link["next"] += 1
                    return encode(response(actions, 20 * k, 0.01, "", "fixture"))

            class FakeWBC:
                def __init__(self, host, port):
                    pass

                def send_command(self, start, stop, planner):
                    pass

                def send_pose(self, joint_pos, joint_vel, body_quat, frame_indices, catch_up=False):
                    published.append((time.perf_counter(), int(frame_indices[0])))

                def close(self):
                    pass

            class FakeState:
                def __init__(self, *args, **kwargs):
                    self.last_mtime = time.time()

                def get(self, fallback):
                    self.last_mtime = time.time()
                    return actions[0].copy()

                def wait_first_live(self, fallback, timeout):
                    return actions[0].copy()

            (folder / "start.flag").write_text("1")
            argv = ["motion_bridge.py", "--visual-input-mode", "text", "--prompt", "x", "--target-frames", str(20 * len(schedule)),
                    "--start-flag-path", str(folder / "start.flag"), "--stop-flag-path", str(folder / "stop.flag"),
                    "--ready-flag-path", str(folder / "ready.flag"), "--first-pose-flag-path", str(folder / "first.flag"),
                    "--generated-joint-pos-csv", str(folder / "gen.csv"), "--live-state-npy", str(folder / "live.npy"),
                    "--action-timeout", "0.42", "--tail-padding-hold-seconds", "0", "--timing-log-interval", "0",
                    "--max-reference-late-ms", str(limit)]
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("MOVENS_", "REMOTE_CAMERA", "WBC_")) and k not in ("RUN_DIR", "VISUAL_INPUT_MODE")}
            out = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(sys, "argv", argv), mock.patch.multiple(
                motion_bridge, WBCZMQPublisher=FakeWBC, StateProvider=FakeState,
                validate_and_record_chunk=lambda *a, **k: validate(*a, **dict(k, snapshot_dir=folder / "snapshots")),
            ), mock.patch.object(motion_bridge.websocket, "create_connection", lambda url, timeout=30: FakeWS()), contextlib.redirect_stdout(out):
                code = motion_bridge.main()
                time.sleep(0.2)
            text = out.getvalue()
            return dict(code=code, frames=[frame for _, frame in published], text=text,
                        stop=re.findall(r"stopped by error: (.*)", text), late=[float(x) for x in re.findall(r"tick_late=([\d.]+)ms limit", text)],
                        field={'"reference_late_limit_ms"' in payload for payload in sent},
                        late_max=[float(x) for x in re.findall(r"max tick_late=([\d.]+)ms", text)])

        result = run([0.05, 0.20, 1.75, 1.95, 2.15], 1000)
        self.assertEqual((result["code"], result["frames"], result["stop"]), (0, [0, 20, 40, 60, 80], []), result["text"][-2000:])
        self.assertAlmostEqual(result["late"][0], 900.0, delta=40.0)
        self.assertEqual(result["late_max"], [max(result["late"])])
        self.assertIn("action_timeout=1.800s", result["text"])
        self.assertEqual(result["field"], {True})
        result = run([0.05, 0.45, 1.93, 2.0, 2.2], 1000)
        self.assertEqual((result["code"], result["frames"]), (1, [0, 20]))
        waited = float(re.match(r"Reference publication missed its timeline: no action ([\d.]+)ms after the deadline > 1000ms", result["stop"][0]).group(1))
        self.assertTrue(1000.0 < waited < 1250.0, waited)
        result = run([0.05, 0.45, 0.97, 1.25, 1.65], 180)
        self.assertEqual((result["code"], result["frames"], result["late"]), (0, [0, 20, 40, 60, 80], []))
        self.assertEqual(len(result["late_max"]), 1)
        self.assertAlmostEqual(result["late_max"][0], 120.0, delta=40.0)
        self.assertIn("action_timeout=0.420s", result["text"])
        self.assertEqual(result["field"], {False})
        result = run([0.05, 0.45, 1.10, 1.25, 1.65], 180)
        self.assertEqual((result["code"], result["frames"]), (1, [0, 20]))
        self.assertRegex(result["stop"][0], r"^(Movens action timeout: [\d.]+s|Reference publication missed its timeline: [\d.]+ms > 180ms)$")


if __name__ == "__main__":
    unittest.main(verbosity=2)
