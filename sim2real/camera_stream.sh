SCRIPT_PATH="${BASH_SOURCE[0]}"
if [ -z "$SCRIPT_PATH" ]; then
    SCRIPT_PATH="$0"
fi
cd "$(dirname "$SCRIPT_PATH")/.."
CAMERA_FORMAT="avfoundation"
CAMERA_INPUT="0:none"
CAMERA_SIZE="640x480"
CAMERA_FPS="30"
REMOTE_CAMERA_PORT="18080"
G1_REPO="Movens-Zero"
CAMERA_TRANSPORT="jpeg"
CAMERA_JPEG_QUALITY="5"
CAMERA_JPEG_SCALE="320:240"
if [ -f .sim2real.env ]; then
    set -a
    source .sim2real.env
    set +a
fi
CAMERA_JPEG_FILTER="null"
if [ -n "$CAMERA_JPEG_SCALE" ]; then
    CAMERA_JPEG_FILTER="scale=$CAMERA_JPEG_SCALE"
fi
if [ -z "$1" ]; then
    echo "Usage: source sim2real/camera_stream.sh USER@G1_ADDRESS"
elif [ "$CAMERA_TRANSPORT" = "jpeg" ]; then
    ffmpeg -hide_banner -loglevel warning -f "$CAMERA_FORMAT" -framerate "$CAMERA_FPS" \
        -video_size "$CAMERA_SIZE" -i "$CAMERA_INPUT" -an -vf "$CAMERA_JPEG_FILTER" \
        -c:v mjpeg -q:v "$CAMERA_JPEG_QUALITY" -threads 1 -f mjpeg - \
        | ssh -o ServerAliveInterval=5 -o ServerAliveCountMax=3 "$1" \
            "cd $G1_REPO && python3 -u sim2real/camera_forward.py --port $REMOTE_CAMERA_PORT"
elif [ "$CAMERA_TRANSPORT" != "mpegts" ]; then
    echo "CAMERA_TRANSPORT must be jpeg or mpegts, got: $CAMERA_TRANSPORT"
else
    ffmpeg -hide_banner -loglevel warning -f "$CAMERA_FORMAT" -framerate "$CAMERA_FPS" \
        -video_size "$CAMERA_SIZE" -i "$CAMERA_INPUT" -an -c:v mpeg2video -q:v 4 \
        -g 15 -bf 0 -muxdelay 0 -muxpreload 0 -f mpegts - \
        | ssh -o ServerAliveInterval=5 -o ServerAliveCountMax=3 "$1" \
            "cd $G1_REPO && python3 -u sim2real/camera_forward.py --port $REMOTE_CAMERA_PORT"
fi
