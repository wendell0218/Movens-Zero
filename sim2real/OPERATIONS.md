# Operations

## Configuration and Upgrades

Each host reads `.sim2real.env` from the repository root. Create it from that host's example in `sim2real/config/`:

| Host | Example |
| --- | --- |
| GPU workstation | `server.env.example` |
| G1 | `client.env.example` |
| Streaming computer (camera mode) | `camera.env.example` |

`MOVENS_HOST` and `MOVENS_PORT` (default 8014) locate the server. `MOVENS_SERVER_PYTHON` and `MOVENS_DEPLOY_PYTHON` select the server and client Python. `WBC_ROOT` locates the controller, and `WBC_PLANNER` can override its planner asset.

To upgrade:

1. Stop the client and the server.
2. Replace the repository on the server, the G1, and the streaming computer. All machines must run the same revision (protocol `movens-root40-v1`).
3. Recreate each `.sim2real.env` from the new example and reapply that host's paths, network settings, and operating limits. Older variable and script names are not accepted.
4. Verify `sim2real/SHA256SUMS`, then start the server before the client.

If an update fails, roll back all repositories and env files together.

## Health and Network

```bash
curl http://127.0.0.1:8014/health
```

Expect `status=ok`, `backend=checkpoint`, `checkpoint_verified=true`, `model_action_dim=40`, `action_dim=36`, and the SHA-256 of the selected checkpoint; set `MOVENS_CHECKPOINT_SHA256` to require a specific checkpoint. The server serves one client at a time; `busy=true` means another client is connected.

The service has no authentication or TLS. Use a trusted LAN or an authenticated tunnel, never a public port. On the G1, the bridge sends controller packets over local ZMQ port 5556, queued so that no chunk is dropped; `WBC_ZMQ_MODE=latest` keeps only the newest packet and can drop chunks.

## Model and Timing

### Model

The model predicts 40-dimensional root40 features, and the G1 receives 36-dimensional absolute poses: 29 joints in IsaacLab order, root position, and root quaternion (wxyz). At 50 Hz, each inference produces 30 frames and advances 20; the 10-frame overlap is rebased on the latest observation and heading. Checkpoint keys and normalization must match the bundled configuration. `MOVENS_BATCHED_CFG=1` (default) runs the two classifier-free guidance passes as one batch, which is faster; outputs differ from two separate passes (`0`) by at most about 0.01 rad.

### Inputs

Text and speech condition the whole task. Speech uses the complete recording, music a moving 0.6-second window, and video 0.6-second windows at 8 fps with 50176 pixels per frame. Uploaded media are SHA-256 checked, and up to eight are cached until the server restarts. An uploaded video is decoded once per task, up to the length the task uses, and each window is cut from memory, identical to decoding it separately. The frames of the latest video stay in memory, about 1.2 MB per second of video.

Auto-zoom enlarges a small main person in uploaded videos. It is off by default; enable it with `MOVENS_AUTO_ZOOM=1` on the server, or with `--auto-zoom` for offline inference and evaluation. A torchvision Faster R-CNN detector follows one person through the part of the video the task uses. If the longer side of the person's box is under 90 pixels in the model input, each window is cropped around them, with one crop size for the whole task that enlarges the person toward 120 pixels while keeping them in view. The detector loads at server startup and downloads about 170 MB of weights to `TORCH_HOME` the first time. With zoom on, each window is decoded separately, and that decoding counts toward the inference deadline. Live camera input is never zoomed.

In camera mode, the streaming computer sends each webcam frame as a JPEG, and the G1 forwards the frames without decoding them. The server picks the newest frames at the start of each inference and requires the newest to be at most `REMOTE_CAMERA_MAX_AGE_MS` (default 250) old. Alternatively, `CAMERA_TRANSPORT=mpegts` on the streaming computer and `REMOTE_CAMERA_TRANSPORT=mpegts` on the G1 send an MPEG-TS stream, which the G1 decodes with FFmpeg into five-frame clips. A mismatch between the two settings is reported when the stream connects, and `client.sh --dry-run --modality camera` checks that the server accepts the configured transport.

### Timing

Chunks are due on a fixed 0.4-second clock. The server starts each inference `MOVENS_INFER_BUDGET_SECONDS` before its chunk is due (default 0.12, allowed 0.08-0.18); keep it above the inference time printed by the startup warm-up (`MOVENS_STARTUP_WARMUP=1`). In camera mode, the server sends each chunk `MOVENS_EMIT_DELAY_SECONDS` later (default 0.06, allowed 0-0.14, phased in by 0.02 s per chunk) so that it uses newer frames. Each inference therefore has min(0.18, 0.18 + budget - emit delay) seconds. The preflight at the start of each task requires inference within 0.18 s.

In camera mode, the G1 pads each packet with still frames up to the controller's 46-frame lookahead plus `MOVENS_PREVIEW_MARGIN_FRAMES` (default 10, allowed 4-10), so a chunk can arrive about 180 ms late without the controller pausing; the emit delay counts toward this margin. A later chunk is still played if it is at most `MOVENS_MAX_REFERENCE_LATE_MS` behind its slot (set on the G1; default 1000, allowed 180-2000): the controller holds the current reference until the chunk arrives, and the robot stays that much behind for the rest of the run. Beyond this limit, or if no acknowledgement, observation, or fresh camera frame reaches the server within it, the run stops and the robot returns to planner stand. With `180`, any chunk later than the margin stops the run. At the end of each run, the bridge prints the run's largest lateness.

Invalid settings (non-numbers, out-of-range values, switches other than 0 or 1) stop the server at startup or the client with an error.

### Safety Checks

The bridge stops the motion on stale robot state or on a chunk that fails the quaternion, first-frame jump, root-height, finite-value, or mechanical-velocity checks. The first-frame jump limit is `MAX_FIRST_JOINT_JUMP_RAD` on the G1 (default 0.35 rad); do not relax it to hide hardware or motion errors. Reference joints outside the URDF limits are clipped to the limit and logged (`MOVENS_JOINT_LIMIT_CLIP=1` on the G1); with `0`, a chunk more than `MOVENS_JOINT_LIMIT_MARGIN_RAD` past a limit stops the motion instead.

## Logs and Limitations

- Logs go to `/tmp/movens_real_logs` on the G1. Preparing another task can overwrite the bridge log and generated CSV; archive them before rerunning.
- Rejected chunks are saved as snapshots with their inputs and error for diagnosis.
- The controller needs a 46-frame lookahead, more than the first 30-frame chunk, so playback starts after a short wait; do not change the trained encoder horizon to remove it.
- Preflight, unit tests, and dry runs do not show physical tracking quality. Validate the controller on its own before model-driven motion.
- Temporary state and flag files are shared, so run one robot session per machine.

## Closed-loop Simulation

[sim2sim](../sim2sim/README.md) runs MuJoCo with the SONIC controller on its own wall-clock loop and uses `--state-feedback live`, so the model sees the full observed root pose and joints. The real-robot bridge uses `reference_heading` by default: measured joints and height, with the reference root XY and orientation.
