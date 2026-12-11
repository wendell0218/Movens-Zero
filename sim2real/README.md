# Sim2Real

Run Movens-Zero on a GPU workstation and stream generated motion to a Unitree G1 through its onboard client and whole-body controller. Text, video, speech, and music use the same deployment service. Run the commands below from the repository root on the indicated host.

## 1. Requirements

| GPU workstation | G1 onboard computer |
| --- | --- |
| Linux, Python 3.10, CUDA GPU with BF16 support | Python 3.10, Unitree SDK, and matching CycloneDDS |
| Movens-Zero checkpoint and Qwen2.5-Omni-3B processor assets | [GR00T WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl), including its executable and policy assets |
| FFmpeg and FFprobe | FFmpeg and FFprobe |

Both hosts need this repository and a reachable network connection. The G1 does not need Torch, CUDA, or Movens-Zero weights. See [Dependencies](DEPENDENCIES.md) for the controller revision and required assets.

## 2. Set Up the Server

On the GPU workstation, install the server environment and download the model:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r sim2real/requirements-server.txt
python scripts/download_models.py --model-size XL
cp sim2real/config/server.env.example .sim2real.env
```

Edit `.sim2real.env` to select this environment and checkpoint:

```bash
MOVENS_SERVER_PYTHON="/absolute/path/to/Movens-Zero/.venv/bin/python"
MOVENS_CHECKPOINT="checkpoints/Movens-Zero-XL/model.safetensors"
MOVENS_PRETRAIN_BACKBONE_PATH="Qwen/Qwen2.5-Omni-3B"
CUDA_VISIBLE_DEVICES=0
MOVENS_PORT=8014
```

S, M, and L checkpoints are also supported; their architecture is detected from the weights. The backbone setting accepts the model ID above or a local model directory. SDPA is the default attention implementation.

Before listening, the server runs a few camera-mode warm-up inferences and prints their durations (`MOVENS_STARTUP_WARMUP=1`). Each task starts with a preflight that requires the selected model and workstation to infer a chunk within **180 ms**. During the task, each inference starts `MOVENS_INFER_BUDGET_SECONDS` (default 0.12) before its chunk is due; keep this above the printed inference time. The time left for each inference is `min(0.18, 0.18 + budget - emit delay)` seconds, where the emit delay (`MOVENS_EMIT_DELAY_SECONDS`, default 0.06) applies only to camera mode. A slower chunk arrives late but is still played up to the G1's lateness limit; see [Operations](OPERATIONS.md#model-and-timing).

## 3. Set Up the Client

On the G1, install the controller and Unitree SDK using [Dependencies](DEPENDENCIES.md), then create the client configuration:

```bash
cp sim2real/config/client.env.example .sim2real.env
```

Edit these settings for the G1 installation:

| Variable | Value |
| --- | --- |
| `MOVENS_HOST` | GPU workstation's reachable LAN address |
| `MOVENS_PORT` | Same port as the server; default `8014` |
| `WBC_ROOT` | Controller deployment directory, such as `~/GR00T-WholeBodyControl/gear_sonic_deploy` |
| `UNITREE_SDK_ROOT` | Installed `unitree_sdk2_python` directory |
| `G1_NETWORK_INTERFACE` | Robot network interface, such as `enP8p1s0` |
| `CYCLONEDDS_HOME`, `CYCLONEDDS_LIB` | Existing compatible DDS installation and library directory |

Install the lightweight client environment:

```bash
source sim2real/setup_client.sh
```

This creates `.venv-deploy/`. Each host has its own `.sim2real.env`; both launchers read the file from the repository root.

## 4. Start Deployment

On the GPU workstation:

```bash
source sim2real/server.sh
```

On the G1, check the client installation and service, then request a non-actuating inference:

```bash
source sim2real/client.sh --check-only --modality text --text 'A person stands still.'
source sim2real/client.sh --dry-run --modality text --text 'A person stands still.'
```

`--check-only` validates dependencies and service availability. `--dry-run` generates two motion chunks from a static pose. Neither initializes DDS nor starts the controller.

Support the robot and keep the physical emergency stop available during live operation. The client energizes the joints within seconds of starting, without a key press, so the robot must be supported by a rope or gantry before `client.sh` starts. Start the interactive client:

```bash
source sim2real/client.sh
```

The client starts the state reader and controller processes. Use the keyboard to activate standing and select a task:

| Key | Action |
| --- | --- |
| `s` | Start standing in planner mode |
| Enter | Switch between planner and task mode; during motion, return to planner mode |
| `1` / `2` / `3` / `4` | Select text / video / speech / music in task mode |
| Enter while editing | Confirm the description or local media path |
| `]` | Prepare and run the selected task |
| `h` | Select an input from this session's history |
| `!` | Return to planner mode |
| `o` outside editing / Ctrl+C | Emergency damping stop and exit; the robot goes limp |

Input changes are disabled during motion. While entering a description or path, Esc cancels editing and `o` is ordinary text.

## 5. Task Input

To preselect an input when launching the client:

```bash
source sim2real/client.sh --modality text --text 'wave your hand.' --seconds 6
source sim2real/client.sh --modality video --video /path/on/g1/reference.mp4
source sim2real/client.sh --modality speech --speech /path/on/g1/instruction.wav --seconds 6
source sim2real/client.sh --modality music --music /path/on/g1/music.wav
```

These commands use the same activation keys. Text and speech default to six seconds; `--seconds` changes their duration. Video and music follow the media duration. Media files must exist on the G1, which uploads them to the server.

## 6. Real-Time Video Teleoperation

The G1 follows a person filmed by a webcam on the operator's computer. The computer encodes each camera frame as a JPEG and streams the frames to the G1 over SSH; the G1 forwards them unchanged to the server, which generates each 0.4-second motion chunk from the newest frames when its inference starts. The computer needs FFmpeg, SSH access to the G1, and a clone of this repository. The examples below use a MacBook's built-in camera.

Check camera support without moving the robot, then start the client in camera mode. The dry run uses the configured camera transport, so it also detects a server too old for JPEG frames. `--seconds` sets the following duration (default 10):

```bash
source sim2real/client.sh --dry-run --modality camera
source sim2real/client.sh --modality camera --seconds 30
```

Press `s` to stand, then Enter. When the G1 prints `waiting for remote stream on 127.0.0.1:18080`, start the stream on the computer:

```bash
source sim2real/camera_stream.sh unitree@<g1-address>
```

After `bridge prepared` appears, press `]`. Following starts after a 3-second countdown so the performer can step into full view. Enter or `!` returns to planner mode at any time. Each inference needs a camera frame no older than 250 ms (`REMOTE_CAMERA_MAX_AGE_MS`). A late chunk, for example after a network stall, is still played: if it misses the controller's margin of about 180 ms, the controller holds its current reference until the chunk arrives and then continues without skipping, so the rest of the run stays that much behind. If a chunk is more than `MOVENS_MAX_REFERENCE_LATE_MS` (default 1000) behind its slot, or no fresh frame arrives within that time, the motion stops and the robot returns to planner mode; `MOVENS_MAX_REFERENCE_LATE_MS=180` on the G1 restores the previous strict rule. For another run, press Enter on the G1 and restart the stream on the computer.

By default, the stream reads the MacBook camera (`CAMERA_FORMAT=avfoundation`, `CAMERA_INPUT=0:none`) at 640x480 and 30 fps and sends each frame as a 320x240 JPEG (`CAMERA_JPEG_SCALE=320:240`, `CAMERA_JPEG_QUALITY=5` as FFmpeg `-q:v`). The model input is only 258x194; 640x480 JPEG frames (about 40 KB each, 1.7 MB/s) stalled on Wi-Fi, while 320x240 frames take about 11 KB (0.45 MB/s). `sim2real/config/camera.env.example` lists all stream settings with their defaults; copy it to `.sim2real.env` on the computer to change them. `CAMERA_JPEG_SCALE` is written `W:H`, unlike `CAMERA_SIZE` (`WxH`); keep the aspect ratio of `CAMERA_SIZE`, or leave it empty to disable scaling. `REMOTE_CAMERA_PORT` must match the G1, and `G1_REPO` is the repository path on the G1, relative to its home. A different aspect ratio also needs `REMOTE_CAMERA_WIDTH` and `REMOTE_CAMERA_HEIGHT` on the G1. On Linux, for example, set `CAMERA_FORMAT=v4l2` and `CAMERA_INPUT=/dev/video0`. On macOS, list cameras with `ffmpeg -f avfoundation -list_devices true -i ''`.

The previous MPEG-TS stream, which the G1 decodes with FFmpeg into clips, remains available: set `CAMERA_TRANSPORT=mpegts` on the computer and `REMOTE_CAMERA_TRANSPORT=mpegts` on the G1. The two settings must match; a mismatch is reported with an error when the stream connects.

While streaming, do not open the webcam in another application: Photo Booth, for example, makes the camera switch resolution and distorts the stream. To see the camera view, play a copy of the stream with `ffplay` or use another camera.

## Logs

| Path on the G1 | Content |
| --- | --- |
| `/tmp/movens_real_logs/g1_state.log` | Live state reader output |
| `/tmp/movens_real_logs/wbc.log` | Whole-body controller output |
| `/tmp/movens_real_logs/bridge.log` | Motion streaming and task diagnostics |
| `sim2real/logs/generated_joint_pos_real.csv` | Generated joint reference positions |

Preparing another task can overwrite the bridge log and generated CSV. See [Operations](OPERATIONS.md) for troubleshooting and configuration details.
