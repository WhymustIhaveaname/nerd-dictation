#!/usr/bin/env python3
"""End-to-end check of --engine=openai (or tinyasr) with a fake microphone that plays test WAVs in real time.

Usage (from nerd-dictation/, needs ../.env with OPENAI_API_KEY):
    uv run --group bench python tests/test_openai_engine.py           # silence-timeout scenario
    uv run --group bench python tests/test_openai_engine.py manual    # SIGUSR1 stop mid-speech
    ATTEN_DB=25 uv run --group bench python tests/test_openai_engine.py   # quiet microphone
    ENGINE=tinyasr uv run --group bench --extra tinyasr python tests/test_openai_engine.py   # local TinyASR
        (TINYASR_MODEL=path/to/pack.tzf.gz, default models/zh.tzf.gz)
"""

import os
import signal
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
from bench_api import ZH_EN_PROMPT, load_env, load_nd  # noqa: E402

WAVS = ["zh_en_lite_slow.wav", "en_normal.wav", "zh_en_heavy_normal.wav"]
GAP_S = 1.5


def read_wav(name):
    with wave.open(str(TESTS_DIR / "test_wavs" / name)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


class FakeCapture:
    """Stand-in for nerd-dictation's _PipeWireCapture: plays a timeline of samples at real-time pace
    through the callback (in irregular block sizes, like pw-record), then silence until stopped."""

    timeline = np.zeros(0, dtype=np.float32)
    t0 = 0.0

    def __init__(self, sample_rate, callback):
        self.sr, self.cb = sample_rate, callback
        self._stop = threading.Event()

    def start(self):
        FakeCapture.t0 = time.monotonic()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        i, sizes = 0, (300, 512, 700, 1024)
        while not self._stop.is_set():
            n = sizes[(i // 300) % len(sizes)]
            block = FakeCapture.timeline[i : i + n]
            if len(block) < n:
                block = np.concatenate([block, np.zeros(n - len(block), dtype=np.float32)])
            self.cb(block.copy())
            i += n
            time.sleep(max(0.0, FakeCapture.t0 + i / self.sr - time.monotonic()))

    def stop(self):
        self._stop.set()


def main(mode):
    engine = os.environ.get("ENGINE", "openai")
    if engine == "openai":
        load_env()
    nd = load_nd()
    parts, ends, pos = [], [], 0
    for name in WAVS:
        x = read_wav(name)
        parts += [x, np.zeros(int(GAP_S * 16000), dtype=np.float32)]
        pos += len(x)
        ends.append(pos / 16000)
        pos += int(GAP_S * 16000)
    # ATTEN_DB=25 simulates a quiet microphone (e.g. the BOYA at 0 dB gain)
    atten = float(os.environ.get("ATTEN_DB", "0"))
    FakeCapture.timeline = (np.concatenate(parts) * 10 ** (-atten / 20)).astype(np.float32)
    nd._PipeWireCapture = FakeCapture

    pasted = []

    def handle_fn(delete_prev_chars, text):
        if delete_prev_chars == nd.SIMULATE_INPUT_CODE_COMMAND:
            return
        t = time.monotonic() - FakeCapture.t0
        pasted.append((t, text))
        print("PASTE at %5.2fs: %r" % (t, text), flush=True)

    if mode == "manual":
        # stop ~1.4 s after speech starts in the second clip: the partial segment must still be transcribed
        stop_at = ends[0] + GAP_S + 2.5
        threading.Timer(stop_at, lambda: os.kill(os.getpid(), signal.SIGUSR1)).start()

    t_start = time.monotonic()
    nd.text_from_vad_pipe(
        engine=engine,
        tinyasr_model=os.environ.get("TINYASR_MODEL", os.path.join(nd.MODELS_DIR, "zh.tzf.gz")),
        exit_fn=lambda handled: 0,
        process_fn=lambda s: s,
        handle_fn=handle_fn,
        timeout=4.0,
        model=nd.OPENAI_DEFAULT_MODEL,
        prompt=ZH_EN_PROMPT,  # the test recordings are Mandarin mixed with English terms
        vad_model=nd.VAD_DEFAULT_MODEL,
        vad_pause=0.7,
        ascii_punctuation=True,
        no_trailing_period=True,
    )
    total = time.monotonic() - t_start
    print("\nutterance ends at:", ["%.2fs" % e for e in ends])
    print("session length %.2fs, %d pastes" % (total, len(pasted)))
    print("joined:", repr("".join(t for _, t in pasted)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "timeout")
