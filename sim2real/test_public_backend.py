from pathlib import Path
import unittest

import numpy as np
import torch

from backend import Root40Policy, PROJECT
from movens_zero.config import load_config
from movens_zero.normalization import MotionNormalizer
from movens_zero.root40 import build_root40_action, choose_heading_anchor


class BackendTests(unittest.TestCase):
    def test_batched_cfg_matches_two_passes(self):
        from types import SimpleNamespace
        from movens_zero.model import MovensZeroModel

        self.assertFalse(MovensZeroModel.batched_cfg)
        generator = torch.Generator().manual_seed(0)
        weight = torch.randn(8, 8, generator=generator)

        def expert(actions, timestep, context, states, progress, mask):
            gate = torch.zeros(len(actions), 1, 1) if mask is None else mask.float().mean(1).view(-1, 1, 1)
            return torch.tanh(actions @ weight + gate * context.mean(1, keepdim=True) + states[:, None] + progress[..., None]) * timestep.view(-1, 1, 1)

        inputs = dict(
            actions=torch.randn(1, 30, 8, generator=generator), timestep=torch.tensor([0.3]),
            context=torch.randn(1, 5, 8, generator=generator), states=torch.randn(1, 8, generator=generator),
            progress=torch.rand(1, 30, generator=generator), context_mask=torch.ones(1, 5),
        )
        results = []
        for batched in (False, True):
            model = SimpleNamespace(action_expert=expert, batched_cfg=batched)
            results.append(MovensZeroModel._guided_velocity(model, scale=2.5, interval=None, noise_level=0.5, **inputs))
        torch.testing.assert_close(results[0], results[1])
        unguided = MovensZeroModel._guided_velocity(SimpleNamespace(action_expert=expert, batched_cfg=True), scale=1.0, interval=None, noise_level=0.5, **inputs)
        self.assertFalse(torch.allclose(unguided, results[0]))

    def test_large_live_state_correction_does_not_clip_the_clean_prefix(self):
        initial = np.zeros((1, 36), dtype=np.float32)
        initial[0, 31:33] = (0.78, 1)
        future = np.repeat(initial, 30, axis=0)
        future[:, 29] = np.arange(30) * 0.002
        normalizer = MotionNormalizer.from_file(PROJECT / "assets/normalization.json")
        raw = build_root40_action(future, initial, choose_heading_anchor(initial), contact_protocol="isaac_leg_delta_v2")
        received_prefix = []
        class Model:
            def predict_action_rtc(self, previous_actions, inference_delay, **kwargs):
                if inference_delay == 1:
                    return torch.from_numpy(normalizer.normalize_action(raw)[None])
                received_prefix.append(previous_actions.numpy().copy())
                return previous_actions
        policy = Root40Policy.__new__(Root40Policy)
        policy.torch, policy.device = torch, torch.device("cpu")
        policy.config = load_config(PROJECT / "configs/inference.json")
        policy.contact = "isaac_leg_delta_v2"
        policy.normalizer, policy.model, policy.video_cache = normalizer, Model(), {}
        first, previous = policy.infer(initial[0], "text", "Walk forward.", None, 0, 300)
        observed = future[19].copy()
        observed[29] += 10
        second, _ = policy.infer(observed, "text", "Walk forward.", None, 20, 300, previous)
        self.assertTrue(np.any(np.abs(received_prefix[0][0, :10]) > 1))
        np.testing.assert_allclose(second[:10], first[20:], atol=1e-5)

    def test_first_chunk_starts_from_the_current_pose(self):
        initial = np.zeros((1, 36), dtype=np.float32)
        initial[0, 31:33] = (0.78, 1)
        initial[0, :29] = np.linspace(-0.3, 0.3, 29)
        normalizer = MotionNormalizer.from_file(PROJECT / "assets/normalization.json")
        delays = []
        class Model:
            def predict_action_rtc(self, previous_actions, inference_delay, max_delay, **kwargs):
                delays.append(inference_delay)
                return previous_actions
        policy = Root40Policy.__new__(Root40Policy)
        policy.torch, policy.device = torch, torch.device("cpu")
        policy.config = load_config(PROJECT / "configs/inference.json")
        policy.contact = "isaac_leg_delta_v2"
        policy.normalizer, policy.model, policy.video_cache = normalizer, Model(), {}
        first, previous = policy.infer(initial[0], "text", "Walk forward.", None, 0, 300)
        policy.infer(first[19], "text", "Walk forward.", None, 20, 300, previous)
        self.assertEqual(delays, [1, 10])
        np.testing.assert_allclose(first[0, :32], initial[0, :32], atol=1e-4)

    def test_camera_frames_reach_the_model(self):
        initial = np.zeros((1, 36), dtype=np.float32)
        initial[0, 31:33] = (0.78, 1)
        normalizer = MotionNormalizer.from_file(PROJECT / "assets/normalization.json")
        videos = []
        class Model:
            def predict_action_rtc(self, previous_actions, video, **kwargs):
                videos.append((video, kwargs["video_sample_fps"], kwargs["video_size_pixels"]))
                return previous_actions
        policy = Root40Policy.__new__(Root40Policy)
        policy.torch, policy.device = torch, torch.device("cpu")
        policy.config = load_config(PROJECT / "configs/inference.json")
        policy.contact = "isaac_leg_delta_v2"
        policy.normalizer, policy.model, policy.video_cache = normalizer, Model(), {}
        frames = np.full((5, 194, 258, 3), 9, dtype=np.uint8)
        policy.infer(initial[0], "video", "", dict(video=frames, sample_fps=6.0), 0, 300)
        self.assertIs(videos[0][0], frames)
        self.assertEqual(videos[0][1:], (6.0, 50176))
        self.assertEqual(policy.video_cache, {})


def red_clip(path, seconds=3):
    import subprocess

    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=gray:s=640x360:d={seconds}:r=25",
                    "-vf", "drawbox=x=300:y=140:w=40:h=80:color=red:t=fill", "-pix_fmt", "yuv420p", str(path)], check=True)
    return np.arange(0, seconds, 0.2), np.repeat([[300, 140, 340, 220.0]], round(seconds / 0.2), axis=0)


def red_share(frames):
    return float(((frames[..., 0] > 150) & (frames[..., 1] < 100)).mean())


class AutoZoomTests(unittest.TestCase):
    def test_tracking_does_not_jump_to_a_bystander(self):
        from movens_zero.auto_zoom import MAX_MISSES, _track

        main, bystander = np.array([100, 100, 140, 220.0]), np.array([400, 50, 520, 350.0])
        box, misses = _track(None, np.stack([main, bystander]), 0)
        np.testing.assert_array_equal(box, bystander)
        moved = main + [60, 0, 60, 0]
        box, misses = _track(main, np.stack([moved, bystander]), 3)
        np.testing.assert_array_equal(box, moved)
        self.assertEqual(misses, 0)
        for count in range(1, MAX_MISSES + 1):
            box, misses = _track(main, bystander[None], misses)
            self.assertIsNone(box)
            self.assertEqual(misses, count)
        self.assertEqual(_track(main, np.zeros((0, 4)), 0), (None, 1))
        box, misses = _track(main, bystander[None], misses)
        np.testing.assert_array_equal(box, bystander)
        self.assertEqual(misses, 0)

    def test_crop_keeps_the_whole_body(self):
        from movens_zero.auto_zoom import PersonZoom

        times = np.arange(0, 3.0, 0.2)
        standing = np.array([[900 + 10 * k, 500, 950 + 10 * k, 650] for k in range(len(times))], dtype=float)
        lying = np.array([[900, 600, 1200, 700]] * len(times), dtype=float)
        running = np.array([[100 + 120 * k, 500, 150 + 120 * k, 650] for k in range(len(times))], dtype=float)
        scale = np.sqrt(50176 / (1920 * 1080))
        zooms = [PersonZoom(times, boxes, 1920, 1080, 50176) for boxes in (standing, lying, running)]
        self.assertAlmostEqual(zooms[0].person_pixels, 150 * scale)
        self.assertAlmostEqual(zooms[0].ratio, 150 * scale / 120)
        self.assertAlmostEqual(zooms[1].person_pixels, 300 * scale)
        self.assertGreater(zooms[2].ratio, zooms[0].ratio)
        for zoom in zooms:
            self.assertTrue(zoom.enabled)
            for start in np.arange(0, 3.0, 0.4):
                x, y, w, h = zoom.view(start, 0.6)
                self.assertAlmostEqual(w / h, 1920 / 1080)
                x0, y0, x1, y1 = zoom._union(start, 0.6)
                self.assertTrue(x <= x0 and x1 <= x + w and y <= y0 and y1 <= y + h)
                self.assertTrue(0 <= x and x + w <= 1920 + 1e-6 and 0 <= y and y + h <= 1080 + 1e-6)
        across = PersonZoom(times[:2], np.array([[0, 500, 50, 650], [1850, 500, 1900, 650]], dtype=float), 1920, 1080, 50176)
        self.assertEqual((across.ratio, across.enabled), (1.0, False))
        self.assertFalse(PersonZoom(np.zeros(0), np.zeros((0, 4)), 1920, 1080, 50176).enabled)

    def test_zoomed_decode_crops_with_ffmpeg(self):
        import tempfile
        from movens_zero.auto_zoom import PersonZoom
        from movens_zero.media import decode_video_segment

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            times, boxes = red_clip(path)
            zoom = PersonZoom(times, boxes, 640, 360, 50176)
            self.assertTrue(zoom.enabled)
            plain, fps, duration = decode_video_segment(path, 1.0, 0.6, 8.0, 50176)
            zoomed, zoomed_fps, zoomed_duration = zoom.decode(path, 1.0, 0.6, 8.0, 50176)
            self.assertEqual((zoomed.shape, zoomed_fps, zoomed_duration), (plain.shape, fps, duration))
            self.assertAlmostEqual(red_share(zoomed) / red_share(plain), zoom.ratio ** -2, delta=0.15 * zoom.ratio ** -2)
            rows, cols = np.nonzero((zoomed[0, ..., 0] > 150) & (zoomed[0, ..., 1] < 100))
            self.assertAlmostEqual(rows.mean() / zoomed.shape[1], 0.5, delta=0.05)
            self.assertAlmostEqual(cols.mean() / zoomed.shape[2], 0.5, delta=0.05)
            zoom.enabled = False
            np.testing.assert_array_equal(zoom.decode(path, 1.0, 0.6, 8.0, 50176)[0], plain)

    def test_server_zooms_uploaded_video_once(self):
        import tempfile
        from unittest import mock
        import movens_zero.auto_zoom as auto_zoom

        initial = np.zeros((1, 36), dtype=np.float32)
        initial[0, 31:33] = (0.78, 1)
        videos, calls = [], []
        class Model:
            def predict_action_rtc(self, previous_actions, video, **kwargs):
                videos.append(video)
                return previous_actions
        policy = Root40Policy.__new__(Root40Policy)
        policy.torch, policy.device = torch, torch.device("cpu")
        policy.config = load_config(PROJECT / "configs/inference.json")
        policy.contact = "isaac_leg_delta_v2"
        policy.normalizer = MotionNormalizer.from_file(PROJECT / "assets/normalization.json")
        policy.model, policy.video_cache, policy.detector = Model(), {}, "detector"
        policy.video_frames = None
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            times, boxes = red_clip(path)

            def detect(video, device, seconds, detector):
                calls.append((video, seconds, detector))
                return times, boxes, 640, 360

            media = dict(path=path)
            with mock.patch.object(auto_zoom, "detect_main_person", detect):
                first, previous = policy.infer(initial[0], "video", "", media, 0, 100)
                policy.infer(first[19], "video", "", media, 20, 100, previous)
                policy.infer(initial[0], "video", "", media, 0, 100)
                policy.infer(initial[0], "video", "", media, 0, 200)
            self.assertEqual(calls, [(path, 3.0, "detector"), (path, 5.0, "detector")])
            self.assertTrue(media["zoom"].enabled)
            policy.detector = None
            policy.infer(initial[0], "video", "", media, 0, 100)
        self.assertEqual(len(videos), 5)
        self.assertGreater(red_share(videos[0]), 5 * red_share(videos[4]))


def moving_clip(path, size, rate, seconds):
    import subprocess

    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}:duration={seconds}",
                    "-pix_fmt", "yuv420p", str(path)], check=True)


class VideoDecodeTests(unittest.TestCase):
    def test_decoding_once_matches_decoding_each_chunk(self):
        import tempfile
        from movens_zero.media import decode_video_frames, decode_video_segment, video_window

        with tempfile.TemporaryDirectory() as folder:
            for size, rate, seconds in (("640x360", "25", 3.3), ("360x640", "30000/1001", 2.9), ("426x240", "60", 2.05)):
                path = Path(folder) / "clip.mp4"
                path.unlink(missing_ok=True)
                moving_clip(path, size, rate, seconds)
                full, _, duration = decode_video_frames(path, seconds + 1.0, 8.0, 50176)
                part = decode_video_frames(path, 1.6, 8.0, 50176)[0]
                self.assertLess(len(part), len(full))
                for frame in range(0, round(seconds * 50), 20):
                    expected = decode_video_segment(path, frame / 50, 0.6, 8.0, 50176)[0]
                    clip = video_window(full, duration, frame / 50, 0.6, 8.0)
                    np.testing.assert_array_equal(clip, expected)
                    self.assertTrue(clip.flags.writeable)
                    if frame <= 30:
                        np.testing.assert_array_equal(video_window(part, duration, frame / 50, 0.6, 8.0), expected)

    def test_server_decodes_uploaded_video_once(self):
        import tempfile
        from unittest import mock
        import movens_zero.media as media

        initial = np.zeros((1, 36), dtype=np.float32)
        initial[0, 31:33] = (0.78, 1)
        videos, calls = [], []
        class Model:
            def predict_action_rtc(self, previous_actions, video, **kwargs):
                videos.append(video)
                return previous_actions
        policy = Root40Policy.__new__(Root40Policy)
        policy.torch, policy.device = torch, torch.device("cpu")
        policy.config = load_config(PROJECT / "configs/inference.json")
        policy.contact = "isaac_leg_delta_v2"
        policy.normalizer = MotionNormalizer.from_file(PROJECT / "assets/normalization.json")
        policy.model, policy.video_cache, policy.detector, policy.video_frames = Model(), {}, None, None
        decode = media.decode_video_frames

        def counted(path, seconds, sample_fps, size_pixels):
            calls.append((path.name, seconds))
            return decode(path, seconds, sample_fps, size_pixels)

        with tempfile.TemporaryDirectory() as folder:
            first_video, second_video = Path(folder) / "a.mp4", Path(folder) / "b.mp4"
            moving_clip(first_video, "640x360", "25", 2)
            moving_clip(second_video, "426x240", "30", 2)
            with mock.patch.object(media, "decode_video_frames", counted):
                first, previous = policy.infer(initial[0], "video", "", dict(path=first_video), 0, 100)
                policy.infer(first[19], "video", "", dict(path=first_video), 20, 100, previous)
                policy.infer(initial[0], "video", "", dict(path=first_video), 0, 100)
                policy.infer(initial[0], "video", "", dict(path=first_video), 0, 200)
                policy.infer(initial[0], "video", "", dict(path=second_video), 0, 100)
            self.assertEqual(calls, [("a.mp4", 3.0), ("a.mp4", 5.0), ("b.mp4", 3.0)])
            np.testing.assert_array_equal(videos[1], media.decode_video_segment(first_video, 0.4, 0.6, 8.0, 50176)[0])
            np.testing.assert_array_equal(videos[4], media.decode_video_segment(second_video, 0.0, 0.6, 8.0, 50176)[0])

    def test_offline_rollout_decodes_once(self):
        import tempfile
        from unittest import mock
        import movens_zero.rollout_root40 as rollout
        from movens_zero.media import decode_video_segment

        initial = np.zeros(36, dtype=np.float32)
        initial[31:33] = (0.78, 1)
        videos, calls = [], []
        class Model:
            def predict_action_rtc(self, previous_actions, video, **kwargs):
                videos.append(video)
                return previous_actions
        decode = rollout.decode_video_frames

        def counted(path, seconds, sample_fps, size_pixels):
            calls.append(seconds)
            return decode(path, seconds, sample_fps, size_pixels)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            moving_clip(path, "640x360", "25", 2.5)
            with mock.patch.object(rollout, "decode_video_frames", counted):
                rollout.generate_root40_motion(Model(), load_config(PROJECT / "configs/inference.json"),
                    MotionNormalizer.from_file(PROJECT / "assets/normalization.json"), "video", "", path, initial, 120, 1, "cpu")
            self.assertEqual((calls, len(videos)), ([3.4], 6))
            for index, video in enumerate(videos):
                np.testing.assert_array_equal(video, decode_video_segment(path, index * 20 / 50, 0.6, 8.0, 50176)[0])


if __name__ == "__main__":
    unittest.main()
