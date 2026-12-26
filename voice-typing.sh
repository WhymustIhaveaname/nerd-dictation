#!/bin/bash
# Win+H: toggle voice typing.
#
# ENGINE=openai (default): cloud transcription, a fresh process per dictation.
#   Not running -> start recording immediately; each pause-delimited segment is pasted as it is transcribed.
#   Running     -> stop: the segment in progress is transcribed and pasted, then the process exits.
#   It also stops by itself after TIMEOUT seconds without speech.
# ENGINE=sherpa: local model kept resident, suspended (SIGSTOP) between uses.
#   Needs `uv sync --extra local` in nerd-dictation/.
#
# Logs: ~/.cache/voice-typing/voice-typing.log
ENGINE="${VOICE_TYPING_ENGINE:-openai}"
TIMEOUT=5

ROOT="$HOME/Codes/VoiceTyping"
ND_DIR="$ROOT/nerd-dictation"
PYTHON="$ND_DIR/.venv/bin/python"
NERD_DICTATION="$ND_DIR/nerd-dictation"
LOG_DIR="$HOME/.cache/voice-typing"
LOG="$LOG_DIR/voice-typing.log"
PIDFILE="${XDG_RUNTIME_DIR:-/tmp}/voice-typing.pid"
export YDOTOOL_SOCKET="/run/user/$(id -u)/.ydotool_socket"

mkdir -p "$LOG_DIR"
if [ -f "$LOG" ] && [ "$(stat -c %s "$LOG")" -gt 1000000 ]; then
    mv -f "$LOG" "$LOG.1"
fi

# PID of the running dictation process, if any (the pidfile alone may be stale after a crash).
running_pid() {
    local pid
    pid=$(cat "$PIDFILE" 2>/dev/null)
    [ -n "$pid" ] && grep -qa "nerd-dictation" "/proc/$pid/cmdline" 2>/dev/null && echo "$pid"
}

PID=$(running_pid)

if [ "$ENGINE" = "openai" ]; then
    if [ -n "$PID" ]; then
        kill -USR1 "$PID"
        exit 0
    fi
    if [ ! -r "$ROOT/.env" ]; then
        notify-send -t 5000 -u critical "Voice Typing" "Missing $ROOT/.env with OPENAI_API_KEY"
        exit 1
    fi
    set -a
    . "$ROOT/.env"
    set +a
    "$PYTHON" "$NERD_DICTATION" begin \
        --engine=openai \
        --simulate-input-tool=YDOTOOL_CLIPBOARD \
        --ascii-punctuation \
        --no-trailing-period \
        --terminal-context \
        --timeout="$TIMEOUT" \
        --debug-audio-dir="$ND_DIR/debug_audio" \
        >>"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    exit 0
fi

# -- sherpa (local) engine: resident model, suspend/resume.
NVIDIA_LIB="$HOME/.local/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$NVIDIA_LIB/curand/lib:$NVIDIA_LIB/cufft/lib:$NVIDIA_LIB/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
MODEL_DIR="$ROOT/vosk-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"

if [ -z "$PID" ]; then
    notify-send -t 3000 -u normal "Voice Typing" "Loading local model..."
    "$PYTHON" "$NERD_DICTATION" begin \
        --engine=sherpa \
        --vosk-model-dir="$MODEL_DIR" \
        --simulate-input-tool=YDOTOOL_CLIPBOARD \
        --continuous \
        --noise-reduction=0 \
        --timeout=3 \
        --debug-audio-dir="$ND_DIR/debug_audio" \
        --hotwords-file="$ND_DIR/hotwords.txt" \
        >>"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
elif [ "$(awk '/^State:/{print $2}' /proc/"$PID"/status 2>/dev/null)" = "T" ]; then
    kill -CONT "$PID"
    notify-send -t 1500 -u low "Voice Typing" "Recording"
else
    notify-send -t 1500 -u low "Voice Typing" "Already recording (Win+G to kill)"
fi
