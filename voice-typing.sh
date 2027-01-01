#!/bin/bash
# Toggle voice typing; bind this script to a hotkey (e.g. Super+H), and voice-typing-kill.sh to
# another one (cancel).
#
# Personal settings live in ${XDG_CONFIG_HOME:-~/.config}/voice-typing/config (shell syntax):
# copy voice-typing.conf.example from this directory there and edit it.
#
# ENGINE=openai (default): cloud transcription, a fresh process per dictation.
#   Not running -> start recording at once; each pause-delimited segment is pasted as it is transcribed.
#   Running     -> stop: the segment in progress is transcribed and pasted, then the process exits.
#   It also stops by itself after TIMEOUT seconds without speech.
# ENGINE=tinyasr: the same, but transcribed offline by TinyASR (needs `uv sync --extra tinyasr`
#   and TINYASR_MODEL, a language pack).
# ENGINE=sherpa: local model kept resident, suspended (SIGSTOP) between uses.
#   Needs `uv sync --extra local` and SHERPA_MODEL_DIR.
#
# Logs: ${XDG_CACHE_HOME:-~/.cache}/voice-typing/voice-typing.log

ND_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/voice-typing"

# -- Defaults; override them in the config file (see voice-typing.conf.example).
ENGINE=openai
TIMEOUT=3        # seconds of silence after speech that end the dictation
START_TIMEOUT=5  # seconds to wait for the first speech
ENV_FILE="$CONFIG_DIR/env"
PROMPT=""
OPENAI_ARGS=()
TINYASR_MODEL=""
TINYASR_LANG=""
TINYASR_ARGS=()
SIMULATE_INPUT_TOOL=YDOTOOL_CLIPBOARD
DEBUG_AUDIO_DIR=""
SHERPA_MODEL_DIR=""
SHERPA_ARGS=()
SHERPA_LD_LIBRARY_PATH=""
PYTHON="$ND_DIR/.venv/bin/python"

if [ -r "$CONFIG_DIR/config" ]; then
    . "$CONFIG_DIR/config"
fi
ENGINE="${VOICE_TYPING_ENGINE:-$ENGINE}"

NERD_DICTATION="$ND_DIR/nerd-dictation"
LOG_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/voice-typing"
LOG="$LOG_DIR/voice-typing.log"
PIDFILE="${XDG_RUNTIME_DIR:-/tmp}/voice-typing.pid"
export YDOTOOL_SOCKET="${YDOTOOL_SOCKET:-/run/user/$(id -u)/.ydotool_socket}"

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
DEBUG_ARGS=()
if [ -n "$DEBUG_AUDIO_DIR" ]; then
    DEBUG_ARGS=(--debug-audio-dir="$DEBUG_AUDIO_DIR")
fi

if [ "$ENGINE" = "openai" ] || [ "$ENGINE" = "tinyasr" ]; then
    if [ -n "$PID" ]; then
        kill -USR1 "$PID"
        exit 0
    fi
    if [ "$ENGINE" = "openai" ]; then
        if [ -r "$ENV_FILE" ]; then
            set -a
            . "$ENV_FILE"
            set +a
        fi
        if [ -z "$OPENAI_API_KEY" ]; then
            notify-send -t 8000 -u critical "Voice Typing" \
                "No OPENAI_API_KEY: put it in $ENV_FILE (see voice-typing.conf.example in $ND_DIR)"
            exit 1
        fi
        ENGINE_ARGS=(--openai-prompt="$PROMPT" "${OPENAI_ARGS[@]}")
    else
        if [ ! -r "$TINYASR_MODEL" ]; then
            notify-send -t 8000 -u critical "Voice Typing" \
                "Set TINYASR_MODEL in $CONFIG_DIR/config to a TinyASR language pack (see voice-typing.conf.example)"
            exit 1
        fi
        ENGINE_ARGS=(--tinyasr-model="$TINYASR_MODEL")
        if [ -n "$TINYASR_LANG" ]; then
            ENGINE_ARGS+=(--tinyasr-lang="$TINYASR_LANG")
        fi
        ENGINE_ARGS+=("${TINYASR_ARGS[@]}")
    fi
    "$PYTHON" "$NERD_DICTATION" begin \
        --engine="$ENGINE" \
        --simulate-input-tool="$SIMULATE_INPUT_TOOL" \
        --timeout="$TIMEOUT" \
        --start-timeout="$START_TIMEOUT" \
        "${DEBUG_ARGS[@]}" \
        "${ENGINE_ARGS[@]}" \
        >>"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    exit 0
fi

if [ "$ENGINE" != "sherpa" ]; then
    notify-send -t 5000 -u critical "Voice Typing" "Unknown ENGINE=$ENGINE (openai, tinyasr or sherpa)"
    exit 1
fi

# -- sherpa (local) engine: resident model, suspend/resume.
if [ -n "$SHERPA_LD_LIBRARY_PATH" ]; then
    export LD_LIBRARY_PATH="$SHERPA_LD_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [ -z "$PID" ]; then
    if [ ! -d "$SHERPA_MODEL_DIR" ]; then
        notify-send -t 8000 -u critical "Voice Typing" "Set SHERPA_MODEL_DIR in $CONFIG_DIR/config"
        exit 1
    fi
    notify-send --transient -t 3000 -u normal "Voice Typing" "Loading local model..."
    "$PYTHON" "$NERD_DICTATION" begin \
        --engine=sherpa \
        --vosk-model-dir="$SHERPA_MODEL_DIR" \
        --simulate-input-tool="$SIMULATE_INPUT_TOOL" \
        --continuous \
        --timeout="$TIMEOUT" \
        --start-timeout="$START_TIMEOUT" \
        "${DEBUG_ARGS[@]}" \
        "${SHERPA_ARGS[@]}" \
        >>"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
elif [ "$(awk '/^State:/{print $2}' /proc/"$PID"/status 2>/dev/null)" = "T" ]; then
    kill -CONT "$PID"
    notify-send --transient -t 1500 -u low "Voice Typing" "Recording"
else
    notify-send --transient -t 1500 -u low "Voice Typing" "Already recording (use the cancel hotkey to kill)"
fi
