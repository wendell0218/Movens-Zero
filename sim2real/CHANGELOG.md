# Deployment Changes

## 2026-12-11

- Make per-frame JPEG the default camera transport: the streaming computer encodes each webcam frame as one 320x240 JPEG, the G1 forwards the frames unchanged without FFmpeg, and the server picks the newest frames at the start of every inference.
- Keep the previous MPEG-TS path with `CAMERA_TRANSPORT=mpegts` on the streaming computer and the new `REMOTE_CAMERA_TRANSPORT=mpegts` on the G1; report a transport mismatch when the stream connects, and probe the server with the configured transport in the camera dry run.
- Queue camera-mode reference packets in the controller like the other modes instead of keeping only the latest one, which could drop motion chunks; `WBC_ZMQ_MODE=latest` still selects the previous behavior, and the client prints the mode in use.
- Fix `camera_stream.sh` when sourced from zsh, where it changed to the wrong directory and ignored `.sim2real.env`; list its settings in `config/camera.env.example`.
- Start each inference 0.12 s instead of 0.18 s before its chunk is due (`MOVENS_INFER_BUDGET_SECONDS`), emit camera chunks 0.06 s after the 0.4-second beat so that they use newer frames (`MOVENS_EMIT_DELAY_SECONDS`), batch the two classifier-free guidance passes (`MOVENS_BATCHED_CFG`), and run warm-up inferences before the server listens (`MOVENS_STARTUP_WARMUP`).
- Pad camera reference packets with 10 instead of 4 margin frames (`MOVENS_PREVIEW_MARGIN_FRAMES`), so a chunk may arrive about 180 ms after its slot without the controller pausing.
- Play late chunks up to 1000 ms behind their slot instead of stopping above 180 ms (`MOVENS_MAX_REFERENCE_LATE_MS`); the server waits for late acknowledgements, observations and camera frames up to the same limit, and a single inference slower than 0.18 s no longer ends the session. The bridge prints the largest lateness at the end of each run.
- Clip reference joint values to the URDF limits and log them instead of rejecting the chunk (`MOVENS_JOINT_LIMIT_CLIP=0` restores rejection).
- Stop the server or client with an error on invalid values of these settings.
- Reduce the measured teleoperation latency from 672 ms to about 300 ms (314 ms with an RTX 4090 server, all three machines on Wi-Fi, and a 320x240 camera stream).
- Require updating the server, the G1 and the streaming computer together; with an older server, the G1 client stops at the first camera chunk with `Camera clip frames were not received`.

## 2026-12-08

- Add real-time video teleoperation with `--modality camera`, a webcam sender, and per-chunk camera clips on the server.
- Start camera motions after a 3-second countdown, stop on camera frames older than 250 ms, and pad camera reference packets to the controller's 46-frame lookahead.
- Return to planner stand with Enter or `!` while a motion is prepared or running; `o` remains the emergency damping stop.

## 2026-11-30

- Start each task from a one-frame clean RTC prefix that holds the robot's current pose, so the first chunk begins exactly at that pose; later chunks are unchanged.

## 2026-10-26

- Rename the public deployment directory to `sim2real`.
- Use the public root40 model loader and automatically detect S/M/L/XL dimensions.
- Make checkpoint identity pinning explicit and retain root40/RTC contract checks.
- Add optional complete live-state feedback and per-chunk latency records for sim2sim.
- Keep the historical deployment source and controller activation limits.

## 2026-10-12

- Standardize Movens module names, environment variables and terminal messages.
- Separate quick-start instructions, dependencies and operational details.
- Remove development comments and historical source-path metadata.
- Keep model parameters, numerical inference, controller limits and activation keys unchanged.
- Require a paired client/server update for the renamed protocol and configuration.
