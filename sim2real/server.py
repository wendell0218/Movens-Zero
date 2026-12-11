from __future__ import annotations
import argparse
from contextlib import asynccontextmanager
import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn
from protocol import PROTOCOL, encode, decode, observation, response

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))


class MediaStore:
    def __init__(self):
        self.temp = tempfile.TemporaryDirectory(prefix="movens-real-media-")
        self.cache = {}

    def prepare(self, mode, condition):
        if mode == "text":
            return None
        key = "video" if mode == "video" else "audio"
        digest = str(condition.get(key + "_sha256", ""))
        if len(digest) != 64 or any((c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Media requires a SHA256 identity")
        cache_key = (key, digest)
        if cache_key in self.cache:
            return self.cache[cache_key]
        if len(self.cache) >= 8:
            raise ValueError(
                "Media cache full; restart the service before loading additional media"
            )
        raw = base64.b64decode(condition.get(key + "_bytes_b64", ""), validate=True)
        limit = (384 if key == "video" else 64) * 1024 * 1024
        if not raw or len(raw) > limit or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(
                "Missing/oversized media or SHA256 mismatch; upload from the client"
            )
        suffix = Path(str(condition.get(key + "_filename", ""))).suffix.lower()
        if suffix not in (
            ".mp4",
            ".mov",
            ".mkv",
            ".avi",
            ".webm",
            ".m4v",
            ".wav",
            ".mp3",
            ".flac",
            ".ogg",
            ".m4a",
        ):
            raise ValueError("Unsupported media format")
        path = Path(self.temp.name) / (digest + suffix)
        path.write_bytes(raw)
        media = dict(path=path)
        if key == "audio":
            decoded = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-threads",
                    "1",
                    "-i",
                    str(path),
                    "-t",
                    "3600",
                    "-f",
                    "f32le",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "pipe:1",
                ],
                timeout=120,
            )
            media["audio"] = np.frombuffer(decoded, dtype=np.float32).copy()
            if not len(media["audio"]) or not np.isfinite(media["audio"]).all():
                raise ValueError("Invalid decoded audio")
        self.cache[cache_key] = media
        return media


class CameraClips:
    def __init__(self, limit=8):
        self.limit = limit
        self.received = {}
        self.decoded = {}
        self.frames = {}
        self.used = None
        self.failure = ""

    def keep(self, packet):
        condition = packet.get("condition") if isinstance(packet, dict) else None
        if isinstance(condition, dict) and condition.get("camera_stream_codec") == "jpeg":
            from PIL import Image

            now = time.monotonic()
            try:
                shape = [int(x) for x in condition.get("camera_clip_shape", ())]
                entries = condition.get("camera_frames") or []
                if len(shape) != 4 or not 1 <= shape[0] <= 32 or min(shape[1:3]) < 1 or max(shape[1:3]) > 2048 or shape[3] != 3:
                    raise ValueError("camera_clip_shape must be [1-32 frames, height, width, 3]")
                if len(entries) > 64:
                    raise ValueError("more than 64 frames in one message")
                for entry in entries:
                    raw = base64.b64decode(str(entry["jpeg_b64"]), validate=True)
                    age = float(entry["age_ms"])
                    if not raw or len(raw) > 4 * 1024 * 1024 or not np.isfinite(age):
                        raise ValueError("frame needs a JPEG of at most 4 MiB and a finite age_ms")
                    image = Image.open(io.BytesIO(raw), formats=["JPEG"])
                    if max(image.size) > 4096:
                        raise ValueError("JPEG frame is larger than 4096 pixels")
                    image = image.convert("RGB").resize((shape[2], shape[1]), Image.BICUBIC)
                    self.frames[int(entry["seq"])] = (now - max(age, 0.0) / 1000, np.asarray(image, dtype=np.uint8))
                seq = int(condition.get("camera_latest_seq", -1))
                age = float(condition.get("camera_latest_age_ms", 0.0))
                if seq in self.frames and np.isfinite(age):
                    self.frames[seq] = (min(self.frames[seq][0], now - max(age, 0.0) / 1000), self.frames[seq][1])
                for seq in sorted(self.frames)[:-120]:
                    del self.frames[seq]
            except Exception as exc:
                self.failure = f"Invalid camera stream frame: {exc}"
            return
        if not isinstance(condition, dict) or "camera_clip_frames_b64" not in condition:
            return
        clip_id = str(condition.get("camera_clip_id", ""))
        self.received.pop(clip_id, None)
        self.decoded.pop(clip_id, None)
        self.received[clip_id] = condition
        while len(self.received) > self.limit:
            oldest = next(iter(self.received))
            del self.received[oldest]
            self.decoded.pop(oldest, None)

    def media(self, condition, stale_ok=False):
        fps = float(condition.get("video_sample_fps", 8.0))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Camera clip sample fps must be positive")
        self.used = None
        if condition.get("camera_stream_codec") == "jpeg":
            shape = tuple(int(x) for x in condition.get("camera_clip_shape", ()))
            if self.failure:
                raise ValueError(self.failure)
            if not self.frames or len(shape) != 4 or not 1 <= shape[0] <= 32:
                raise ValueError("Camera stream frames were not received")
            now = time.monotonic()
            count, newest, oldest = shape[0], max(self.frames), min(self.frames)
            captured = self.frames[newest][0]
            recent = [seq for seq in self.frames if captured - self.frames[seq][0] <= 1.5]
            span = captured - self.frames[min(recent)][0]
            rate = 30.0
            if len(recent) >= 3 and span >= 0.3:
                rate = float(min(120.0, max(5.0, (newest - min(recent)) / span)))
            need = round((count - 1) * rate / fps)
            if newest - oldest < need - 2:
                raise ValueError(f"Camera stream has too little history: frames {oldest}..{newest}, need {need + 1}")
            age_ms = (now - captured) * 1000
            limit = float(condition.get("camera_max_age_ms", 250.0))
            if limit > 0 and not age_ms <= limit:
                if stale_ok:
                    return None
                raise ValueError(
                    f"remote camera frame is stale: newest frame age={age_ms:.0f}ms > {limit:.0f}ms (frames {oldest}..{newest})"
                )
            seqs = [newest - round((count - 1 - k) * rate / fps) for k in range(count)]
            seqs = [seq if seq in self.frames else min(self.frames, key=lambda s: (abs(s - seq), -s)) for seq in seqs]
            video = np.stack([self.frames[seq][1] for seq in seqs])
            if video.shape != shape:
                raise ValueError("Camera stream frames do not match camera_clip_shape")
            self.used = dict(seqs=seqs, age_ms=float(age_ms), fps=rate)
            return dict(video=video, sample_fps=fps)
        clip_id = str(condition.get("camera_clip_id", ""))
        if clip_id not in self.decoded:
            packed = self.received.get(clip_id)
            if packed is None:
                raise ValueError("Camera clip frames were not received")
            self.decoded[clip_id] = decode_camera_clip(packed)
        return dict(video=self.decoded[clip_id], sample_fps=fps)


def decode_camera_clip(condition):
    if condition.get("camera_clip_codec") != "npy.zlib":
        raise ValueError("Unsupported camera clip codec")
    packed = base64.b64decode(str(condition.get("camera_clip_frames_b64", "")), validate=True)
    inflater = zlib.decompressobj()
    raw = inflater.decompress(packed, 64 * 1024 * 1024)
    if inflater.unconsumed_tail or not inflater.eof:
        raise ValueError("Camera clip is truncated or exceeds 64 MiB")
    frames = np.load(io.BytesIO(raw), allow_pickle=False)
    shape = tuple(int(x) for x in condition.get("camera_clip_shape", ()))
    if (
        not isinstance(frames, np.ndarray)
        or frames.dtype != np.uint8
        or frames.ndim != 4
        or frames.shape[-1] != 3
        or not 1 <= len(frames) <= 32
        or frames.shape != shape
    ):
        raise ValueError("Camera clip must hold 1-32 uint8 RGB frames of the declared shape")
    return frames


def server_settings():
    def number(name, default, low, high):
        text = os.environ.get(name) or default
        try:
            value = float(text)
        except ValueError:
            value = float("nan")
        if not low <= value <= high:
            raise ValueError(f"{name} must be a number from {low} to {high}, got {text!r}")
        return value

    def switch(name, default="1"):
        text = os.environ.get(name) or default
        if text not in ("0", "1"):
            raise ValueError(f"{name} must be 0 or 1, got {text!r}")
        return text == "1"

    return dict(
        infer_budget=number("MOVENS_INFER_BUDGET_SECONDS", "0.12", 0.08, 0.18),
        emit_delay=number("MOVENS_EMIT_DELAY_SECONDS", "0.06", 0.0, 0.14),
        batched_cfg=switch("MOVENS_BATCHED_CFG"),
        startup_warmup=switch("MOVENS_STARTUP_WARMUP"),
        auto_zoom=switch("MOVENS_AUTO_ZOOM", "0"),
    )


class TransportFixture:
    def infer(self, state, mode, prompt, media, frame, target, previous=None):
        return (np.repeat(np.asarray(state)[None], 30, axis=0), {})


def make_app(policy, checkpoint="", fixture=False):
    store = MediaStore()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            store.temp.cleanup()

    app = FastAPI(lifespan=lifespan)
    app.state.media_store = store
    settings = server_settings()
    budget = settings["infer_budget"]
    app.state.infer_budget = budget
    emit_delay = settings["emit_delay"]
    app.state.emit_delay = emit_delay
    busy = False
    backend = "transport_fixture" if fixture else "checkpoint"

    @app.get("/health")
    async def health():
        return dict(
            status="ok",
            input_mode="auto",
            supported_input_modes=[
                "text",
                "music",
                "audio",
                "video_clip",
                "remote_camera_stream",
            ],
            protocol_version=PROTOCOL,
            model_action_dim=40,
            action_dim=36,
            checkpoint_sha256=checkpoint,
            checkpoint_verified=bool(checkpoint) and (not fixture),
            backend=backend,
            busy=busy,
        )

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        nonlocal busy
        await ws.accept()
        if busy:
            await ws.send_text(
                encode({"error": "Another client owns the model; disconnect it first"})
            )
            await ws.close(code=1013)
            return
        busy = True
        clips = CameraClips()
        used_extra = lambda: clips.used and dict(
            camera_used_seqs=clips.used["seqs"],
            camera_used_age_ms=clips.used["age_ms"],
            camera_stream_fps=clips.used["fps"],
        )
        extra = None
        receiver = None
        latest = None
        last_rx = time.monotonic()
        updated = asyncio.Event()
        disconnected = False

        async def receive():
            nonlocal latest, last_rx, disconnected
            try:
                while True:
                    latest = decode(await ws.receive_text())
                    clips.keep(latest)
                    last_rx = time.monotonic()
                    updated.set()
            finally:
                disconnected = True
                updated.set()

        try:
            initial = decode(await asyncio.wait_for(ws.receive_text(), timeout=15))
            clips.keep(initial)
            latest = initial
            last_rx = time.monotonic()
            state, mode, prompt, cond, target, client_frame = observation(initial)
            receiver = asyncio.create_task(receive())
            if client_frame != 0:
                raise ValueError("New sessions must start at frame zero")
            camera = cond.get("input_mode") == "remote_camera_stream"
            if camera:
                media = clips.media(cond)
                extra = used_extra()
            else:
                media = await asyncio.to_thread(store.prepare, mode, cond)
            identity = (
                mode,
                prompt,
                target,
                cond.get("video_sha256"),
                cond.get("audio_sha256"),
            )
            first_tick = time.monotonic()
            first, first_previous = await asyncio.to_thread(
                policy.infer, state, mode, prompt, media, 0, target
            )
            first_latency = time.monotonic() - first_tick
            if not fixture:
                for _ in range(2):
                    tick = time.monotonic()
                    await asyncio.to_thread(
                        policy.infer,
                        first[19],
                        mode,
                        prompt,
                        media,
                        20,
                        target,
                        first_previous,
                    )
                    latency = time.monotonic() - tick
                if latency > 0.18:
                    raise RuntimeError(
                        f"RTC preflight deadline exceeded: {latency:.6f}s > 0.180000s"
                    )
            if disconnected:
                return
            previous, last_absolute = (first_previous, first)
            await ws.send_text(
                encode(response(first, 0, first_latency, checkpoint, backend, extra))
            )
            next_emit = time.monotonic() + 0.4
            frame = 20
            while frame < target and (not disconnected):
                deadline = next_emit + 0.18
                while not disconnected:
                    state, new_mode, new_prompt, cond, new_target, ack = observation(
                        latest
                    )
                    if (
                        new_mode,
                        new_prompt,
                        new_target,
                        cond.get("video_sha256"),
                        cond.get("audio_sha256"),
                    ) != identity:
                        raise ValueError("Task changes require a new websocket session")
                    try:
                        late_allow = float(cond.get("reference_late_limit_ms") or 180.0)
                    except (TypeError, ValueError, OverflowError):
                        late_allow = 180.0
                    late_allow = (min(2000.0, max(180.0, late_allow)) - 180.0) / 1000.0 if np.isfinite(late_allow) else 0.0
                    if ack == frame:
                        break
                    if ack > frame:
                        if ack >= target:
                            return
                        raise ValueError(
                            f"Out-of-order client acknowledgement {ack}, expected {frame}"
                        )
                    if time.monotonic() > deadline + late_allow:
                        raise TimeoutError(
                            "Client acknowledgement missed the RTC overlap deadline"
                        )
                    updated.clear()
                    try:
                        await asyncio.wait_for(updated.wait(), timeout=0.02)
                    except asyncio.TimeoutError:
                        pass
                if disconnected:
                    break
                emit_at = next_emit + (min(emit_delay, 0.02 * (frame // 20)) if camera else 0.0)
                await asyncio.sleep(max(0, emit_at - budget - time.monotonic()))
                while True:
                    state, _, _, cond, _, ack = observation(latest)
                    waiting = late_allow > 0 and not disconnected and time.monotonic() <= deadline + late_allow
                    if time.monotonic() - last_rx > 0.2:
                        if not waiting:
                            raise TimeoutError("Stale websocket observation")
                    elif not camera:
                        break
                    else:
                        media = clips.media(cond, waiting)
                        if media is not None:
                            extra = used_extra()
                            break
                    updated.clear()
                    try:
                        await asyncio.wait_for(updated.wait(), timeout=0.02)
                    except asyncio.TimeoutError:
                        pass
                tick = time.monotonic()
                absolute, next_previous = await asyncio.to_thread(
                    policy.infer, state, mode, prompt, media, frame, target, previous
                )
                elapsed = time.monotonic() - tick
                if not fixture and (
                    (elapsed > 0.18 and late_allow <= 0)
                    or time.monotonic() > next_emit + 0.18 + late_allow
                ):
                    raise TimeoutError(
                        f"RTC deadline exceeded: inference={elapsed:.6f}s"
                    )
                if not np.allclose(
                    absolute[:10], last_absolute[20:], rtol=1e-05, atol=1e-05
                ):
                    raise ValueError(
                        "Rebased RTC absolute-pose overlap is discontinuous"
                    )
                await asyncio.sleep(max(0, emit_at - time.monotonic()))
                if disconnected:
                    break
                await ws.send_text(
                    encode(response(absolute, frame, elapsed, checkpoint, backend, extra))
                )
                previous, last_absolute = (next_previous, absolute)
                frame += 20
                next_emit += 0.4
        except (WebSocketDisconnect, ConnectionError):
            pass
        except Exception as exc:
            print(f"[server] session stopped: {exc}", flush=True)
            try:
                await ws.send_text(encode({"error": str(exc)}))
            except Exception:
                pass
        finally:
            if receiver:
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)
            try:
                await ws.close()
            except Exception:
                pass
            busy = False

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.environ.get("SERVER_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("MOVENS_PORT", "8014"))
    )
    parser.add_argument("--checkpoint", default=os.environ.get("MOVENS_CHECKPOINT"))
    parser.add_argument("--checkpoint-sha256", default=os.environ.get("MOVENS_CHECKPOINT_SHA256", ""))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--transport-test",
        action="store_true",
        help="Synthetic transport diagnostic; rejected by the robot launcher",
    )
    args = parser.parse_args()
    settings = server_settings()
    if args.transport_test:
        if args.port == 8014:
            parser.error(
                "Transport diagnostics must use a separate port, not the robot service port 8014"
            )
        app = make_app(TransportFixture(), fixture=True)
    else:
        from backend import checkpoint_preflight, Root40Policy

        verified = checkpoint_preflight(weight=args.checkpoint, expected_sha256=args.checkpoint_sha256)
        print(
            json.dumps({k: v for k, v in verified.items() if k != "config"}), flush=True
        )
        if args.check_only:
            return
        policy = Root40Policy(verified, batched_cfg=settings["batched_cfg"], auto_zoom=settings["auto_zoom"])
        if settings["startup_warmup"]:
            print("[server] warmup seconds: " + ", ".join(f"{x:.3f}" for x in policy.warmup()), flush=True)
        app = make_app(policy, verified["sha256"])
        print(
            f"[server] infer_budget={app.state.infer_budget:.3f}s"
            f" emit_delay={app.state.emit_delay:.3f}s"
            f" batched_cfg={int(settings['batched_cfg'])}"
            f" startup_warmup={int(settings['startup_warmup'])}"
            f" auto_zoom={int(settings['auto_zoom'])}",
            flush=True,
        )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ws_max_size=576 * 1024 * 1024,
        log_level="info",
    )


if __name__ == "__main__":
    main()
