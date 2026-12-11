import argparse
import socket
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Forward a camera byte stream from stdin to the local G1 camera listener."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--connect-timeout", type=float, default=180.0)
    parser.add_argument("--retry-interval", type=float, default=0.2)
    parser.add_argument("--buffer-size", type=int, default=4096)
    parser.add_argument("--log-interval", type=float, default=5.0)
    return parser.parse_args()


def connect_with_retry(
    host: str, port: int, timeout: float, retry_interval: float
) -> socket.socket:
    deadline = time.time() + max(0.0, timeout)
    while True:
        try:
            sock = socket.create_connection(
                (host, port), timeout=min(5.0, max(0.1, timeout))
            )
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock
        except Exception as exc:
            if time.time() >= deadline:
                raise TimeoutError(f"could not connect to {host}:{port}: {exc}") from exc
            time.sleep(max(0.01, retry_interval))


def main() -> int:
    args = parse_args()
    start = time.time()
    try:
        sock = connect_with_retry(
            args.host, args.port, args.connect_timeout, args.retry_interval
        )
    except Exception as exc:
        print(f"[camera-forward] connect failed: {exc}", file=sys.stderr, flush=True)
        return 2
    print(f"[camera-forward] connected {args.host}:{args.port}", file=sys.stderr, flush=True)
    sent = 0
    last_log = time.time()
    try:
        with sock:
            while True:
                chunk = sys.stdin.buffer.read1(max(1, int(args.buffer_size)))
                if not chunk:
                    break
                sock.sendall(chunk)
                sent += len(chunk)
                now = time.time()
                if args.log_interval > 0 and now - last_log >= args.log_interval:
                    mib = sent / (1024.0 * 1024.0)
                    print(
                        f"[camera-forward] sent={mib:.1f}MiB avg={mib / max(1e-06, now - start):.2f}MiB/s",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_log = now
    except BrokenPipeError:
        print("[camera-forward] stream closed by receiver", file=sys.stderr, flush=True)
        return 0
    except Exception as exc:
        print(f"[camera-forward] stopped: {exc}", file=sys.stderr, flush=True)
        return 1
    print("[camera-forward] stdin ended", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
