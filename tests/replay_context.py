#!/usr/bin/env python3
"""Replay recorded dictation segments through gpt-transcribe with an extra line in the screen context.

For checking a context change on real speech: each segment is sent exactly as recorded (same prompt, preceding
text and screen context, from the debug JSON next to the audio), once as is and once with EXTRA prepended to the
screen context; the transcripts are printed side by side.

Usage (from nerd-dictation/, needs the OpenAI key as for the other benchmarks):
    uv run --group bench python tests/replay_context.py "Current directory: ~/project" \
        debug_audio/1231-135949.json:0 debug_audio/1226-141703.json ...   # SESSION.json[:SEGMENT_INDEX]
Repeats each request REPEAT times (environment, default 2), since transcripts vary a little between runs.
"""

import io
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
import soundfile

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
from bench_api import load_env, load_nd  # noqa: E402


def segment_flac(session: dict, wav_path: Path, seg: dict) -> bytes:
    with wave.open(str(wav_path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    a, b = int(seg["offset_s"] * 16000), int((seg["offset_s"] + seg["audio_s"]) * 16000)
    x = x[a:b]
    # The engine's per-segment normalization (robust peak to 0.7, true peak at most 0.99, at most +40 dB).
    mag = np.abs(x)
    robust, peak = float(np.percentile(mag, 99.9)), float(mag.max())
    if robust > 0:
        x = x * max(1.0, min(0.7 / robust, 0.99 / peak, 100.0))
    buf = io.BytesIO()
    soundfile.write(buf, (np.clip(x, -1, 1) * 32767).astype(np.int16), 16000, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def main(extra: str, specs: list) -> None:
    load_env()
    nd = load_nd()
    repeat = int(os.environ.get("REPEAT", "2"))
    for spec in specs:
        path, _, index = spec.partition(":")
        session = json.loads(Path(path).read_text())
        indices = [int(index)] if index else range(len(session["segments"]))
        transcriber = nd._OpenAITranscriber(session["model"], session["prompt"])
        for i in indices:
            seg = session["segments"][i]
            flac = segment_flac(session, Path(path).parent / session["audio_file"], seg)
            screen = session.get("terminal_context", "")
            print(
                "== {:s} #{:d} ({:.1f} s)  recorded: {:s}".format(Path(path).name, i, seg["audio_s"], seg["text_raw"])
            )
            for label, context in (("as is ", screen), ("+extra", extra.strip() + "\n\n" + screen)):
                for _ in range(repeat):
                    print("  {:s} {:s}".format(label, transcriber.transcribe(flac, seg.get("previous", ""), context)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
