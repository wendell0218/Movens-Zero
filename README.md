<div align="center">

# Movens-Zero

### Scaling Humanoid Motion Foundation Models with Large-Scale Human Videos

<p>Official repository for <strong>Movens-Zero</strong>.</p>

<p>
  <a href="https://movens-zero.github.io"><img src="https://img.shields.io/badge/Project-Page-2ea44f" alt="Project Page"></a>
  <a href="https://movens-zero.github.io/live-demo"><img src="https://img.shields.io/badge/Live-Demo-087B68" alt="Live Demo"></a>
  <a href="https://movens-zero.github.io/explorer"><img src="https://img.shields.io/badge/Interactive-3D-007EC6" alt="Interactive 3D"></a>
  <a href="https://github.com/wendell0218/Movens-Zero"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&amp;logoColor=white" alt="GitHub Code"></a>
  <a href=""><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b" alt="arXiv Paper"></a>
  <a href="https://huggingface.co/datasets/wendell0218/Movens-5M"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E" alt="Hugging Face Dataset"></a>
  <a href="https://huggingface.co/datasets/wendell0218/Movens-Intent"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Benchmark-FFD21E" alt="Movens-Intent Benchmark"></a>
  <a href="https://huggingface.co/wendell0218/Movens-Zero-XL"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Checkpoints-FFD21E" alt="Movens-Zero Checkpoints"></a>
  <a href="https://youtu.be/r8vKR77GkQo"><img src="https://img.shields.io/badge/YouTube-Demo-FF0000" alt="YouTube Demo"></a>
</p>

<p>
  <img src="assets/figures/overview.png" alt="Movens-Zero teaser" width="900">
</p>

</div>

Movens-Zero generates Unitree G1 whole-body motion from text, music, speech, and video. It also supports **real-time video teleoperation**: the robot follows a person filmed by a webcam, with each motion chunk generated from the latest camera frames. The **latency is about 300 ms**, depending on network conditions. See the [setup and operation instructions](https://github.com/wendell0218/Movens-Zero/tree/main/sim2real#6-real-time-video-teleoperation).

<div align="center">
<table>
<tr>
<td align="center" width="33%"><b>Bowing</b></td>
<td align="center" width="33%"><b>Arms-Up Salute</b></td>
<td align="center" width="33%"><b>Jump</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="assets/teleop/bowing.gif" width="100%" alt="Live bowing imitation"></td>
<td align="center" width="33%"><img src="assets/teleop/arms_up.gif" width="100%" alt="Live arms-up salute"></td>
<td align="center" width="33%"><img src="assets/teleop/jump.gif" width="100%" alt="Live jump"></td>
</tr>
<tr>
<td align="center" width="33%"><b>Wave and Squat</b></td>
<td align="center" width="33%"><b>Turns and Reaches</b></td>
<td align="center" width="33%"><b>Turn and Walk</b></td>
</tr>
<tr>
<td align="center" width="33%"><img src="assets/teleop/wave_squat.gif" width="100%" alt="Live wave and squat"></td>
<td align="center" width="33%"><img src="assets/teleop/turn_reach.gif" width="100%" alt="Live turns and reaches"></td>
<td align="center" width="33%"><img src="assets/teleop/turn_walk.gif" width="100%" alt="Live turn and walk"></td>
</tr>
</table>
</div>

## TODO

- [x] Self-contained inference runtime
- [x] Text, music, speech, and video inference
- [x] Motion representation and normalization
- [x] Pretrained checkpoint release
- [x] Training code
- [x] Benchmark evaluation
- [x] Sim-to-sim deployment
- [x] Sim-to-real deployment

## Table of Contents

- [1. Install](#1-install)
- [2. Download Models](#2-download-models)
- [3. Offline Inference](#3-offline-inference)
- [4. Training](#4-training)
- [5. Benchmark Evaluation](#5-benchmark-evaluation)
- [6. Sim2Sim](#6-sim2sim)
- [7. Sim2Real](#7-sim2real)
- [License](#license)
- [Citation](#citation)

## 1. Install

~~~bash
conda create -n movens-zero python=3.10 -y
conda activate movens-zero
pip install -e .
~~~

Music, speech, and video inference require FFmpeg and FFprobe.

~~~bash
conda install -c conda-forge ffmpeg
~~~

SDPA is used by default. FlashAttention 2 is optional:

~~~bash
pip install -e ".[flash]" --no-build-isolation
~~~

## 2. Download Models

The four releases contain the trained Qwen2.5-Omni backbone and the action expert.

| Model | Action-expert parameters | Layers / width | Checkpoint |
| --- | ---: | --- | --- |
| S | 64.2M | 3 / 768 | [Movens-Zero-S](https://huggingface.co/wendell0218/Movens-Zero-S) |
| M | 187.9M | 4 / 1,152 | [Movens-Zero-M](https://huggingface.co/wendell0218/Movens-Zero-M) |
| L | 500.1M | 6 / 1,536 | [Movens-Zero-L](https://huggingface.co/wendell0218/Movens-Zero-L) |
| XL | 910.5M | 7 / 1,920 | [Movens-Zero-XL](https://huggingface.co/wendell0218/Movens-Zero-XL) |

Download the default XL release; use `--model-size S`, `M`, or `L` for another size:

~~~bash
python scripts/download_models.py
~~~

This writes `checkpoints/Movens-Zero-XL/model.safetensors` and a download receipt.

## 3. Offline Inference

Generate G1 motion from text, music, speech, or video.

### Text

~~~bash
movens-zero \
  --mode text \
  --prompt "Generate a motion sequence that matches the following description." \
  --description "A person walks forward calmly." \
  --output-dir outputs/text_motion
~~~

### Music

~~~bash
movens-zero \
  --mode music \
  --input-path /path/to/music.wav \
  --prompt "Generate a dance motion that follows the rhythm and energy of this music." \
  --output-dir outputs/music_motion
~~~

### Speech

~~~bash
movens-zero \
  --mode speech \
  --input-path /path/to/speech.wav \
  --prompt "Listen for the spoken task in the audio, then carry out that task as body motion." \
  --output-dir outputs/speech_motion
~~~

### Video

~~~bash
movens-zero \
  --mode video \
  --input-path /path/to/video.mp4 \
  --prompt "The clip is the reference. Imitate the person's body movement as closely as possible." \
  --output-dir outputs/video_motion
~~~

### Common Options

| Option | Description |
| --- | --- |
| <code>--model-size</code> | Select <code>S</code>, <code>M</code>, <code>L</code>, or <code>XL</code> (default) |
| <code>--prompt</code> | Optionally override the default task instruction for any modality |
| <code>--description</code> | Required for text; describes the specific motion to generate |
| <code>--checkpoint</code> | Override the full Movens-Zero checkpoint |
| <code>--backbone</code> | Use a local Qwen2.5-Omni-3B directory |
| <code>--initial-pose</code> | Override the standard standing pose with a 36D G1 <code>.npy</code> file |
| <code>--num-output-frames</code> | Output length at 50 FPS, default: 300 |
| <code>--num-inference-steps</code> | Flow sampling steps, default: 10 |
| <code>--cfg-scale</code> | CFG strength, default: <code>1.5</code> |
| <code>--cfg-interval</code> | Noise-time interval for CFG, default: <code>0.2 0.8</code> |
| <code>--seed</code> | Random seed, default: <code>0</code> |
| <code>--auto-zoom</code> | Video only: zoom in on the main person when they appear small, default: off |
| <code>--device</code> | Torch device, default: <code>cuda:0</code> |
| <code>--attention-implementation</code> | Qwen attention backend: <code>sdpa</code> or <code>flash_attention_2</code> |

Use <code>movens-zero --mode text|music|speech|video</code> (or <code>python -m movens_zero.inference</code>) for all modalities.

### Outputs

Each output directory contains:

~~~text
joint_pos.csv
joint_vel.csv
body_pos.csv
body_quat.csv
body_lin_vel.csv
body_ang_vel.csv
motion.npy
metadata.json
~~~

## 4. Training

Train or fine-tune Movens-Zero with text, speech, music, and video conditioning.
The training code supports one or multiple GPUs and resuming saved training state.

After preparing the dataset and downloading a checkpoint, start training:

~~~bash
python training/train.py \
  --config configs/inference_xl.json \
  --manifest data/movens_demo/train.jsonl \
  --checkpoint checkpoints/Movens-Zero-XL/model.safetensors \
  --batch-size 4 --accumulation 4 --max-steps 30000 \
  --output runs/movens_zero
~~~

See the [training guide](https://github.com/wendell0218/Movens-Zero/tree/main/training)
for installation, data preparation, training parameters, and resume commands.

## 5. Benchmark Evaluation

Evaluate released or locally trained checkpoints on Movens-Intent's text, speech,
music, and video tracks. Each track provides paired conditions and reference motions.

After generating motions for the text track, compute its metrics:

~~~bash
python evaluation/score.py \
  --track text \
  --data-dir data/intent/text \
  --generation-dir outputs/intent/text \
  --output-dir outputs/intent/text/metrics
~~~

See the [evaluation guide](https://github.com/wendell0218/Movens-Zero/tree/main/evaluation)
for setup, data preparation, checkpoint inference, and evaluation of all four tracks.

## 6. Sim2Sim

Run Movens-Zero in MuJoCo with a whole-body controller, live robot-state
feedback, and real inference latency.

[Setup and simulation instructions](https://github.com/wendell0218/Movens-Zero/tree/main/sim2sim)

## 7. Sim2Real

Deploy Movens-Zero on a Unitree G1 with a GPU inference server and an onboard
whole-body controller. The client streams robot state and supports text,
speech, music, and video inputs.

[Setup and deployment instructions](https://github.com/wendell0218/Movens-Zero/tree/main/sim2real)

## License

Movens-Zero is improved using Qwen2.5-Omni-3B. Qwen weights are not distributed in this repository and remain subject to the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/raw/main/LICENSE), which permits non-commercial research and evaluation use unless a separate commercial license is obtained.

## Citation

~~~bibtex
@article{bu2026movenszero,
  title   = {Movens-Zero: Scaling Humanoid Motion Foundation Models with
             Large-Scale Human Videos},
  author  = {Wendong Bu and Tinghong Ye and Qizhou Wang and Jiacheng Li and
             Zhiqi Ge and Yuze Lin and Zhongqi Yue and Yi Su and Jingyu Wang and
             Kai Shen and Jingdong Liu and Chengyuan Deng and Xiaoxuan Chen and
             Xin Tan and Jiaming Ji and Wenqiao Zhang and Chenghong Jiang and
             Tuoyu Li and Siliang Tang and Jun Xiao and Tat-Seng Chua and
             Yueting Zhuang and Xingxing Wang and Juncheng Li},
  journal = {Technical Report},
  year    = {2026}
}
~~~
