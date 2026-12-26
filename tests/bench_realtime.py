#!/usr/bin/env python3
"""Benchmark OpenAI realtime transcription (gpt-live-transcribe) on tests/test_wavs.

Audio is streamed at real-time pace in 100 ms chunks, then committed (as client-side VAD would
after end of speech). Reports CER, time to first delta (from audio start) and finalization
latency (from commit to the completed transcript).

Usage (from nerd-dictation/):
    uv run --group bench python tests/bench_realtime.py low medium
"""

import asyncio
import base64
import json
import os
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_api import RESULTS_DIR, WAV_DIR, ZH_EN_PROMPT, cer, load_env  # noqa: E402

CHUNK_S = 0.1
RATE = 24000


def load_pcm24k(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    y = resample_poly(x, 3, 2)
    return np.clip(y, -32768, 32767).astype(np.int16).tobytes()


async def transcribe(pcm: bytes, delay: str) -> dict:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").replace("https://", "wss://")
    url = base + "/realtime?intent=transcription"
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    async with websockets.connect(url, additional_headers=headers, max_size=None) as ws:
        msg = json.loads(await ws.recv())
        assert msg["type"] == "session.created", msg
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "transcription",
                        "audio": {
                            "input": {
                                "format": {"type": "audio/pcm", "rate": RATE},
                                "transcription": {
                                    "model": "gpt-live-transcribe",
                                    "prompt": ZH_EN_PROMPT,
                                    "languages": ["zh", "en"],
                                    "delay": delay,
                                },
                                "turn_detection": None,
                            }
                        },
                    },
                }
            )
        )
        while True:
            msg = json.loads(await ws.recv())
            if msg["type"] == "session.updated":
                break
            if msg["type"] == "error":
                raise RuntimeError(msg)

        state = {"first_delta": None, "deltas": [], "final": None, "t_final": None}
        t_start = time.perf_counter()

        async def reader():
            async for raw in ws:
                m = json.loads(raw)
                t = m["type"]
                if t == "conversation.item.input_audio_transcription.delta":
                    if state["first_delta"] is None:
                        state["first_delta"] = time.perf_counter() - t_start
                    state["deltas"].append(m["delta"])
                elif t == "conversation.item.input_audio_transcription.completed":
                    state["final"] = m["transcript"]
                    state["t_final"] = time.perf_counter()
                    return
                elif t in ("error", "conversation.item.input_audio_transcription.failed"):
                    raise RuntimeError(m)

        read_task = asyncio.create_task(reader())
        step = int(CHUNK_S * RATE) * 2
        for i in range(0, len(pcm), step):
            await ws.send(
                json.dumps(
                    {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[i : i + step]).decode()}
                )
            )
            # pace at real time
            target = t_start + (i + step) / 2 / RATE
            await asyncio.sleep(max(0.0, target - time.perf_counter()))
        t_commit = time.perf_counter()
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await asyncio.wait_for(read_task, timeout=30)
        return {
            "text": state["final"],
            "partial_concat": "".join(state["deltas"]),
            "first_delta_s": round(state["first_delta"], 3) if state["first_delta"] else None,
            "finalize_s": round(state["t_final"] - t_commit, 3),
        }


async def main(delays):
    load_env()
    manifest = json.loads((WAV_DIR / "manifest.json").read_text())
    RESULTS_DIR.mkdir(exist_ok=True)
    out = {}
    for delay in delays:
        rows = []
        for m in manifest:
            try:
                r = await transcribe(load_pcm24k(WAV_DIR / m["wav"]), delay)
                r["cer"] = round(cer(r["text"] or "", m["text"]), 4)
            except Exception as ex:
                r = {"error": str(ex)[:300], "cer": 1.0}
            r["wav"] = m["wav"]
            rows.append(r)
        fin = [r["finalize_s"] for r in rows if "finalize_s" in r]
        first = [r["first_delta_s"] for r in rows if r.get("first_delta_s")]
        out[delay] = {"rows": rows}
        print(
            "live-%-8s CER %5.1f%%  finalize median %.2fs max %.2fs  first-delta median %.2fs  errors %d  per-wav: %s"
            % (
                delay,
                100 * statistics.mean(r["cer"] for r in rows),
                statistics.median(fin) if fin else -1,
                max(fin) if fin else -1,
                statistics.median(first) if first else -1,
                sum(1 for r in rows if "error" in r),
                " ".join("%.0f" % (100 * r["cer"]) for r in rows),
            ),
            flush=True,
        )
    path = RESULTS_DIR / time.strftime("realtime-%Y%m%d-%H%M%S.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("saved", path)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or ["low", "medium"]))
