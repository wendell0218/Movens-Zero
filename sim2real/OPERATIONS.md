# Operations

## Configuration and Upgrades

Launchers load `.sim2real.env` from the repository root. The example files in
`config/` list the current environment variables for each host: `server.env.example`
for the server, `client.env.example` for the G1, and `camera.env.example` for the
streaming computer used in camera mode. `MOVENS_HOST` is the server LAN address;
`MOVENS_PORT` defaults to 8014. `MOVENS_DEPLOY_PYTHON` selects client Python;
`MOVENS_SERVER_PYTHON` selects server Python. `WBC_ROOT` locates the installed
controller. `WBC_PLANNER` can override its planner asset path.

For an existing installation, regenerate the local env file from the current
example and reapply that host's paths, network settings, and reviewed operating
limits. Previous environment variable names and internal script names are no
longer accepted. Keep `server.sh` and `client.sh` as the public entry points.

The protocol identifier is `movens-root40-v1`. Stop the client and server before
upgrading, replace the entire deployment directory on the server and the G1 (and
the streaming computer, if used), update local configuration, verify checksums,
and restart the server first. Do not mix old and new revisions across these
machines. Roll back all directories and their corresponding local env files
together if an update fails.

## Health and Network

```bash
curl http://127.0.0.1:8014/health
```

Expect `status=ok`, `backend=checkpoint`, `checkpoint_verified=true`,
`model_action_dim=40`, `action_dim=36`, and the digest of the selected checkpoint. Pin it explicitly with
`MOVENS_CHECKPOINT_SHA256` when a fixed model identity is required. `busy=true` means another client owns the model.
Only one inference client is supported at a time.

The service has no authentication or TLS. Use a trusted LAN or an authenticated
tunnel, not a publicly exposed port. The G1 must reach the workstation's bind
address. Local controller packets use queued, non-conflated ZMQ on port 5556.

## Model and Timing

The model predicts 40D root40 features; the wire carries 36D absolute poses:
29 IsaacLab-order joints, root xyz, and quaternion wxyz. At 50 Hz, inference emits
30 frames and advances 20, retaining a 10-frame RTC prefix. The prefix is rebased
using the latest observation and heading anchor. Checkpoint keys and normalization
must match the bundled configuration; changing labels does not convert a 39D model.
On the server, `MOVENS_BATCHED_CFG=1` (default) runs the conditional and
unconditional classifier-free guidance passes as one batch of two; it is faster,
and outputs differ from the two-pass computation (`0`) by at most about 0.01 rad.

Text and speech keep the same conditioning input within a task. Speech uses the
complete recording; music uses a moving 0.6-second window. Video uses 8 fps,
0.6-second windows, and 50176-pixel frames. Video decoding is cached for the most recent frame cursor; uncached decoding
is included in the actual inference deadline. Uploaded media is SHA-256 checked; at most eight media items are cached
until server restart.

Live camera input uses per-frame JPEG by default. The streaming computer encodes
each webcam frame as one JPEG (FFmpeg MJPEG, `CAMERA_JPEG_QUALITY=5`,
`CAMERA_JPEG_SCALE=320:240`), and the G1 forwards the frames unchanged inside its
regular observation messages, without decoding them or needing FFmpeg. The server
keeps a short frame buffer, picks the newest frames at the start of every
inference, and checks at that point that the newest frame is at most
`REMOTE_CAMERA_MAX_AGE_MS` (250 ms) old. The previous MPEG-TS path remains
available with `CAMERA_TRANSPORT=mpegts` on the streaming computer and
`REMOTE_CAMERA_TRANSPORT=mpegts` on the G1: the G1 decodes the stream with FFmpeg
and sends each new five-frame clip once; the server keeps the last eight clips of
the session and uses the clip acknowledged with each chunk. Both settings must
match; a mismatch is reported with an explicit error when the stream connects, and
`client.sh --dry-run --modality camera` probes the server with the configured
transport.

The controller receives camera-mode packets queued, like the other modes; the
former latest-only (conflated) receive could drop motion chunks and is used only
with `WBC_ZMQ_MODE=latest`. Camera mode pads each packet with its final pose up to
the 46-frame controller lookahead plus `MOVENS_PREVIEW_MARGIN_FRAMES` still frames
(set on the G1; default 10, allowed 4-10, previously fixed at 4), so a chunk may
arrive about 180 ms after its slot without the controller pausing (about 60 ms
with 4 frames).

Publication deadlines follow a fixed monotonic clock, avoiding accumulated drift
from a single delayed send. The server starts each inference
`MOVENS_INFER_BUDGET_SECONDS` before its chunk is due (default 0.12, allowed
0.08-0.18, previously fixed at 0.18); keep it above the per-chunk inference time
printed by the startup warm-up (`MOVENS_STARTUP_WARMUP=1`). In live-camera
sessions, the server emits each chunk `MOVENS_EMIT_DELAY_SECONDS` later than the
fixed 0.4-second beat (default 0.06, allowed 0-0.14), so it is computed from newer
frames; the delay ramps in by 0.02 s per chunk and relies on the 10-frame preview
margin. The time left for each inference is min(0.18, 0.18 + budget - emit delay)
seconds. The preflight at the start of each task still requires inference within
0.18 s, but a single slower inference no longer ends the session unless the G1
sets `MOVENS_MAX_REFERENCE_LATE_MS=180`.

A chunk that misses the preview margin is still played if it is at most
`MOVENS_MAX_REFERENCE_LATE_MS` behind its slot (set on the G1; default 1000,
allowed 180-2000): the controller holds the current reference until the chunk
arrives and then continues without skipping, so the rest of the run stays that
much behind. Later chunks stop the segment and return the robot to the planner
stand, as before; `180` restores the previous rule of stopping above 180 ms. The
client sends this limit to the server, which waits up to it for late
acknowledgements, observations and camera frames and ends the session only if
nothing arrives within it. At the end of every run the bridge prints the run's
largest lateness: on a healthy link it is roughly the emit delay plus 3-8 ms, and
each further 0.02 s of emit delay uses 20 ms of the roughly 180 ms margin. Invalid
values (non-numbers, values out of range, switches other than 0 or 1) stop the
server at startup or the client with an error.

Stale-state and quaternion checks remain active, and first-frame jump,
root-height, finite-value, and mechanical-velocity checks still reject chunks.
Reference joint values outside the URDF limits are clipped to the limit and logged
(`MOVENS_JOINT_LIMIT_CLIP=1` on the G1); `0` restores rejecting the chunk and
stopping the motion, with the `MOVENS_JOINT_LIMIT_MARGIN_RAD` tolerance. The
shared first-frame jump default is 0.35 rad; do not relax it to hide hardware or
motion errors.

## Logs and Limitations

- Logs normally go to `/tmp/movens_real_logs`. Bridge logs and generated CSVs can
  be overwritten when preparing another task; archive them before rerunning.
- Rejected motion snapshots contain the inputs and error needed for diagnosis.
  Joint references clipped to the URDF limits are logged, not rejected.
- The tested controller needs a 46-frame lookahead, exceeding the first 30-frame
  model chunk. Initial waiting/playback lag remains; the deadline correction does
  not remove it or justify changing the trained encoder horizon.
- A previous short replay showed a possible final-packet/EOF race. Full final-frame
  delivery remains an acceptance item.
- Preflight, unit tests and dry runs do not establish physical tracking quality.
  Validate the controller independently before live model-driven motion.
- Shared temporary state/flag paths support one robot session, not concurrent
  deployments on the same machine.

## Closed-loop Simulation

Use [sim2sim](../sim2sim/README.md) for MuJoCo plus SONIC. It runs physics on a
separate wall-clock loop and explicitly selects `--state-feedback live`, so the
complete observed root pose and joints reach the model. The real robot bridge
retains its prior `reference_heading` convention by default: measured joints and
height with reference root XY/orientation. These are separate feedback protocols.
