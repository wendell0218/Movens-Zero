cd "$(dirname "${BASH_SOURCE[0]}")/.."
CAMERA_FORMAT="avfoundation"
CAMERA_INPUT="0:none"
CAMERA_SIZE="640x480"
CAMERA_FPS="30"
REMOTE_CAMERA_PORT="18080"
G1_REPO="Movens-Zero"
if [ -f .sim2real.env ]; then
    set -a
    source .sim2real.env
    set +a
fi
if [ -z "$1" ]; then
    echo "Usage: source sim2real/camera_stream.sh USER@G1_ADDRESS"
else
    ffmpeg -hide_banner -loglevel warning -f "$CAMERA_FORMAT" -framerate "$CAMERA_FPS" \
        -video_size "$CAMERA_SIZE" -i "$CAMERA_INPUT" -an -c:v mpeg2video -q:v 4 \
        -g 15 -bf 0 -muxdelay 0 -muxpreload 0 -f mpegts - \
        | ssh -o ServerAliveInterval=5 -o ServerAliveCountMax=3 "$1" \
            "cd $G1_REPO && python3 -u sim2real/camera_forward.py --port $REMOTE_CAMERA_PORT"
fi
