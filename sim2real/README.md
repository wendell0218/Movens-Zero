# Sim2Real

Run Movens-Zero on a GPU workstation and stream generated motion to a Unitree G1 through its onboard client and whole-body controller. Text, video, speech, and music use the same deployment service. Run the commands below from the repository root on the indicated host.

## 1. Requirements

| GPU workstation | G1 onboard computer |
| --- | --- |
| Linux, Python 3.10, CUDA GPU with BF16 support | Python 3.10, Unitree SDK, and matching CycloneDDS |
| Movens-Zero checkpoint and Qwen2.5-Omni-3B processor assets | [GR00T WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl), including its executable and policy assets |
| FFmpeg and FFprobe | FFmpeg and FFprobe |

Both hosts need this repository, a reachable network connection, and Python's venv module (`python3.10-venv` on Ubuntu). The G1 does not need Torch, CUDA, or Movens-Zero weights. See [Dependencies](DEPENDENCIES.md) for the controller revision and required assets.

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

For uploaded videos, the server can zoom in on the main person when they appear small; this is off by default. With `MOVENS_AUTO_ZOOM=1`, it loads a torchvision person detector at startup, and the first start downloads its weights (about 170 MB).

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

The G1 follows a person filmed by a webcam on the operator's computer. The computer streams the camera over SSH to the G1, which forwards the frames to the server. The computer needs FFmpeg, SSH access to the G1, and a clone of this repository. The default settings use a Mac's built-in camera.

1. On the G1, check camera mode without moving the robot, then start the client. `--seconds` sets how long the robot follows (default 10).

   ```bash
   source sim2real/client.sh --dry-run --modality camera
   source sim2real/client.sh --modality camera --seconds 30
   ```

2. Press `s` to stand, then Enter. When the G1 prints `waiting for remote stream on 127.0.0.1:18080`, start the stream on the computer within two minutes:

   ```bash
   source sim2real/camera_stream.sh unitree@<g1-address>
   ```

3. When `bridge prepared` appears, press `]`. Following starts after a 3-second countdown. Enter or `!` returns to planner mode.

4. The stream ends with the run. For another run, press Enter on the G1 and start the stream again.

Late chunks are still played and can delay the rest of the run. If a chunk is more than `MOVENS_MAX_REFERENCE_LATE_MS` (set on the G1; default 1000) late, or the camera stream stalls for that long, the motion stops and the robot returns to planner mode. [Operations](OPERATIONS.md#model-and-timing) describes these timing rules and related settings in detail.

To change the stream settings, create a configuration file on the operator's computer:

```bash
cp sim2real/config/camera.env.example .sim2real.env
```

`camera_stream.sh` reads this file when it starts; without it, the defaults below apply:

| Setting | Default | Meaning |
| --- | --- | --- |
| `CAMERA_FORMAT`, `CAMERA_INPUT` | `avfoundation`, `0:none` | FFmpeg camera device; on Linux, for example, `v4l2` and `/dev/video0` |
| `CAMERA_SIZE`, `CAMERA_FPS` | `640x480`, `30` | Capture size and rate; for another aspect ratio, also set `REMOTE_CAMERA_WIDTH` and `REMOTE_CAMERA_HEIGHT` on the G1 |
| `CAMERA_JPEG_SCALE`, `CAMERA_JPEG_QUALITY` | `320:240`, `5` | Sent size (`W:H`, same aspect ratio; empty keeps the captured size) and FFmpeg `-q:v` |
| `CAMERA_TRANSPORT` | `jpeg` | `mpegts` selects the previous MPEG-TS stream; set `REMOTE_CAMERA_TRANSPORT` on the G1 to match |
| `G1_REPO`, `REMOTE_CAMERA_PORT` | `Movens-Zero`, `18080` | Repository path relative to the G1's home, and the G1's camera port |

## Logs

| Path on the G1 | Content |
| --- | --- |
| `/tmp/movens_real_logs/g1_state.log` | Live state reader output |
| `/tmp/movens_real_logs/wbc.log` | Whole-body controller output |
| `/tmp/movens_real_logs/bridge.log` | Motion streaming and task diagnostics |
| `sim2real/logs/generated_joint_pos_real.csv` | Generated joint reference positions |

Preparing another task can overwrite the bridge log and generated CSV. See [Operations](OPERATIONS.md) for troubleshooting and configuration details.
