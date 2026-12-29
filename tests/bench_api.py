#!/usr/bin/env python3
"""Benchmark cloud ASR APIs (and local TinyASR) on tests/test_wavs (CER and latency).

Usage (from nerd-dictation/):
    uv run --group bench python tests/bench_api.py              # all providers
    uv run --group bench python tests/bench_api.py oai-4o oai-mini   # selected providers
    uv run --group bench --extra tinyasr python tests/bench_api.py tinyasr-zh   # local TinyASR

OPENAI_API_KEY comes from the environment or an env file (see ENV_FILES). Results go to tests/bench_results/.
Latency is measured from request start to full transcript, on a warm HTTP connection
(one unscored warm-up request per provider), i.e. what a resident daemon would see.
"""

import importlib.machinery
import importlib.util
import io
import json
import os
import re
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cn2an
import httpx
import jiwer
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
WAV_DIR = TESTS_DIR / "test_wavs"
RESULTS_DIR = TESTS_DIR / "bench_results"
# Where to find OPENAI_API_KEY if it is not already in the environment (first existing file wins):
# $VOICE_TYPING_ENV_FILE, the launcher's default ~/.config/voice-typing/env, or a .env next to the repo.
ENV_FILES = (
    Path(os.environ.get("VOICE_TYPING_ENV_FILE", "/nonexistent")),
    Path.home() / ".config" / "voice-typing" / "env",
    TESTS_DIR.parent.parent / ".env",
)

# Generic context, no test-set vocabulary (avoid leaking ground truth).
ZH_EN_PROMPT = "以下是普通话夹杂英文技术术语的口述，使用简体中文，英文单词保持英文拼写。"


def load_env() -> None:
    if os.environ.get("OPENAI_API_KEY"):
        return
    for env_file in ENV_FILES:
        if env_file.is_file():
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k, v.strip().strip("\"'"))
            return
    sys.exit("OPENAI_API_KEY not set and no env file found in: " + ", ".join(map(str, ENV_FILES)))


def normalize(s: str) -> str:
    # Arabic numerals / percent -> Chinese reading form, so "95%" matches "百分之九十五".
    try:
        s = cn2an.transform(s, "an2cn")
    except Exception:  # cn2an fails on some exotic strings; fall back to raw text
        pass
    s = s.lower()
    return re.sub(r"[\W_]+", "", s)


def cer(hyp: str, ref: str) -> float:
    ref_n, hyp_n = normalize(ref), normalize(hyp)
    if not hyp_n:
        return 1.0
    return jiwer.cer(ref_n, hyp_n)


# -----------------------------------------------------------------------------
# Providers: each returns a function wav_bytes -> (text, latency_seconds)

Transcriber = Callable[[bytes], Tuple[str, float]]


def openai_batch(model: str, language: str = "", prompt: str = "") -> Callable[[], Transcriber]:
    def make() -> Transcriber:
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        client = httpx.Client(timeout=60, headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})

        def run(wav: bytes) -> Tuple[str, float]:
            data = {"model": model, "response_format": "json"}
            if language:
                data["language"] = language
            if prompt:
                data["prompt"] = prompt
            t0 = time.perf_counter()
            r = client.post(base + "/audio/transcriptions", files={"file": ("a.wav", wav, "audio/wav")}, data=data)
            dt = time.perf_counter() - t0
            r.raise_for_status()
            return r.json()["text"], dt

        return run

    return make


def load_nd():
    """The nerd-dictation script as a module (it has no .py suffix)."""
    loader = importlib.machinery.SourceFileLoader("nd", str(TESTS_DIR.parent / "nerd-dictation"))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("nd", loader))
    loader.exec_module(mod)
    return mod


def tinyasr_local(pack: str = "zh.tzf.gz") -> Callable[[], Transcriber]:
    """
    Local TinyASR (files in models/), like ``--engine=tinyasr``: the native library if built (tinyasr-build.sh,
    4 threads), else the WebAssembly build (``--extra tinyasr``). Latency is the compute time on this machine.
    """

    def make() -> Transcriber:
        nd = load_nd()
        lib = nd.TINYASR_DEFAULT_LIB if os.path.isfile(nd.TINYASR_DEFAULT_LIB) else ""
        t = nd._TinyASRTranscriber(
            nd.TINYASR_DEFAULT_WASM, os.path.join(nd.MODELS_DIR, pack), nd.VAD_DEFAULT_MODEL, lang="", lib_path=lib
        )
        error = t.warm_up()
        if error:
            raise RuntimeError(error)
        print("TinyASR:", t.backend, flush=True)

        def run(wav: bytes) -> Tuple[str, float]:
            with wave.open(io.BytesIO(wav)) as w:
                assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
            t0 = time.perf_counter()
            text = t.transcribe(x, "")
            return text, time.perf_counter() - t0

        return run

    return make


PROVIDERS: Dict[str, Callable[[], Transcriber]] = {
    "oai-whisper1": openai_batch("whisper-1", language="zh", prompt=ZH_EN_PROMPT),
    "oai-4o": openai_batch("gpt-4o-transcribe", prompt=ZH_EN_PROMPT),
    "oai-4o-zh": openai_batch("gpt-4o-transcribe", language="zh", prompt=ZH_EN_PROMPT),
    "oai-mini": openai_batch("gpt-4o-mini-transcribe-2025-12-15", prompt=ZH_EN_PROMPT),
    "oai-mini-zh": openai_batch("gpt-4o-mini-transcribe-2025-12-15", language="zh", prompt=ZH_EN_PROMPT),
    "oai-gpt-transcribe": openai_batch("gpt-transcribe", prompt=ZH_EN_PROMPT),
    "oai-gpt-transcribe-zh": openai_batch("gpt-transcribe", language="zh", prompt=ZH_EN_PROMPT),
    "tinyasr-zh": tinyasr_local("zh.tzf.gz"),
}


def main(argv: List[str]) -> None:
    names = argv or list(PROVIDERS)
    if any(name.startswith("oai-") for name in names):
        load_env()
    manifest = [m for m in json.loads((WAV_DIR / "manifest.json").read_text())]
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / time.strftime("%Y%m%d-%H%M%S.json")
    results: Dict[str, dict] = {}

    for name in names:
        run = PROVIDERS[name]()
        rows = []
        try:
            run((WAV_DIR / manifest[0]["wav"]).read_bytes())  # warm-up, unscored
        except Exception as ex:
            print("%-26s FAILED warm-up: %s" % (name, ex))
            results[name] = {"error": str(ex)}
            continue
        for m in manifest:
            wav = (WAV_DIR / m["wav"]).read_bytes()
            try:
                text, dt = run(wav)
                rows.append(
                    {"wav": m["wav"], "text": text, "latency": round(dt, 3), "cer": round(cer(text, m["text"]), 4)}
                )
            except Exception as ex:
                rows.append({"wav": m["wav"], "error": str(ex)[:300], "cer": 1.0, "latency": None})
        lat = [r["latency"] for r in rows if r.get("latency") is not None]
        summary = {
            "avg_cer": round(statistics.mean(r["cer"] for r in rows), 4),
            "median_latency": round(statistics.median(lat), 3) if lat else None,
            "max_latency": round(max(lat), 3) if lat else None,
            "errors": sum(1 for r in rows if "error" in r),
        }
        results[name] = {"summary": summary, "rows": rows}
        print(
            "%-26s CER %5.1f%%  latency median %.2fs max %.2fs  errors %d   per-wav: %s"
            % (
                name,
                100 * summary["avg_cer"],
                summary["median_latency"] or -1,
                summary["max_latency"] or -1,
                summary["errors"],
                " ".join("%.0f" % (100 * r["cer"]) for r in rows),
            ),
            flush=True,
        )
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))

    print("per-wav order:", " ".join(m["wav"].replace(".wav", "") for m in manifest))
    print("saved", out_path)


if __name__ == "__main__":
    main(sys.argv[1:])
