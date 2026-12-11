import argparse
import base64
import hashlib
import io
import json
import select
from pathlib import Path
import time
import urllib.request
import zlib
import numpy as np
import websocket
from protocol import PROTOCOL, encode, decode

BLACK_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABALDA4MChAODQ4SERATGCgaGBYWGDEjJR0oOjM9"
    "PDkzODdASFxOQERXRTc4UG1RV19iZ2hnPk1xeXBkeFxlZ2P/wAALCAAIAAgBAREA/8QAFAAB"
    "AAAAAAAAAAAAAAAAAAAAB//EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AP3//2Q=="
)


def run_probe(
    host,
    port,
    mode="text",
    prompt="A person stands still.",
    media=None,
    seconds=6.0,
    allow_fixture=False,
    camera_transport="jpeg",
):
    with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5) as r:
        health = json.load(r)
    assert health["protocol_version"] == PROTOCOL, health
    if not allow_fixture:
        assert health["backend"] == "checkpoint" and health["checkpoint_verified"], (
            health
        )
    pose = json.loads(
        (Path(__file__).resolve().parent / "config/standard_standing.json").read_text()
    )["qpos_36"]
    mapping = [
        0,
        6,
        12,
        1,
        7,
        13,
        2,
        8,
        14,
        3,
        9,
        15,
        22,
        4,
        10,
        16,
        23,
        5,
        11,
        17,
        24,
        18,
        25,
        19,
        26,
        20,
        27,
        21,
        28,
    ]
    pose = np.asarray(pose, dtype=np.float32)
    state = np.concatenate([pose[7:][mapping], pose[:3], pose[3:7]])
    condition = dict(
        input_mode=dict(
            speech="audio", video="video_clip", camera="remote_camera_stream"
        ).get(mode, mode),
        progress_target_frames=max(61, round(seconds * 50)),
        client_frame=0,
    )
    if mode == "camera" and camera_transport == "jpeg":
        condition.update(
            camera_stream_codec="jpeg",
            camera_clip_shape=[5, 194, 258, 3],
            camera_frames=[dict(seq=seq, age_ms=0.0, jpeg_b64=BLACK_JPEG_B64) for seq in range(16)],
            camera_max_age_ms=0.0,
        )
    elif mode == "camera":
        buffer = io.BytesIO()
        np.save(buffer, np.zeros((5, 194, 258, 3), dtype=np.uint8), allow_pickle=False)
        condition.update(
            camera_clip_id=hashlib.sha256(buffer.getvalue()).hexdigest(),
            camera_clip_codec="npy.zlib",
            camera_clip_shape=[5, 194, 258, 3],
            camera_clip_frames_b64=base64.b64encode(
                zlib.compress(buffer.getvalue(), 1)
            ).decode(),
        )
    if media:
        raw = Path(media).read_bytes()
        key = "video" if mode == "video" else "audio"
        digest = hashlib.sha256(raw).hexdigest()
        condition.update(
            {
                key + "_sha256": digest,
                key + "_inline_id": digest,
                key + "_filename": Path(media).name,
                key + "_bytes_b64": base64.b64encode(raw).decode(),
            }
        )
    ws = websocket.create_connection(
        f"ws://{host}:{port}/ws", timeout=180, http_proxy_host=None
    )
    previous = None
    start = time.monotonic()
    try:
        for frame in (0, 20):
            condition["client_frame"] = frame
            packet = dict(
                state={"states": state}, condition=condition, instruction=prompt
            )
            ws.send(encode(packet))
            ws.settimeout(5.0)
            deadline = time.monotonic() + 180
            while True:
                ready, _, _ = select.select([ws.sock], [], [], 0.02)
                if ready:
                    result = decode(ws.recv())
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("Inference response timed out")
                for k in ("video_bytes_b64", "audio_bytes_b64"):
                    condition.pop(k, None)
                ws.send(encode(packet))
            if result.get("error"):
                raise RuntimeError(result["error"])
            action = np.asarray(result["action"])
            assert (
                result["chunk_start_frame"] == frame
                and action.shape == (30, 36)
                and np.isfinite(action).all()
            ), result
            assert (
                result["model_action_dim"] == 40
                and result["protocol_version"] == PROTOCOL
            ), result
            if previous is not None:
                np.testing.assert_allclose(
                    action[:10], previous[20:], rtol=1e-05, atol=1e-05
                )
            previous = action
            state = action[19].copy()
            print(
                json.dumps(
                    dict(
                        frame=frame,
                        shape=list(action.shape),
                        backend=result["backend"],
                        checkpoint_sha256=result["checkpoint_sha256"],
                        inference_seconds=result["inference_seconds"],
                    )
                ),
                flush=True,
            )
        print(
            f"PROBE_OK mode={mode}" + (f" camera_transport={camera_transport}" if mode == "camera" else "")
            + f" chunks=2 elapsed={time.monotonic() - start:.3f}s DDS=NOT_STARTED WBC=NOT_STARTED"
        )
    finally:
        ws.close()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, default=8014)
    p.add_argument("--allow-transport-fixture", action="store_true")
    p.add_argument(
        "--modality",
        choices=["text", "music", "speech", "video", "camera"],
        default="text",
    )
    p.add_argument("--media", type=Path)
    p.add_argument("--camera-transport", choices=["jpeg", "mpegts"], default="jpeg")
    a = p.parse_args()
    raise SystemExit(
        run_probe(
            a.host,
            a.port,
            a.modality,
            media=a.media,
            allow_fixture=a.allow_transport_fixture,
            camera_transport=a.camera_transport,
        )
    )
