from pathlib import Path
import unittest

import numpy as np
import torch

from backend import Root40Policy, PROJECT
from movens_zero.config import load_config
from movens_zero.normalization import MotionNormalizer
from movens_zero.root40 import build_root40_action, choose_heading_anchor


class BackendTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
