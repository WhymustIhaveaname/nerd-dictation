#!/usr/bin/env python3
"""Compare ASR systems on real dictation recordings from debug_audio (no ground truth).

Picks a fixed stratified random sample of sessions, runs every system, and renders an HTML
page with audio players and side-by-side transcripts. Without ground truth, the "diff" column
is the character difference vs gpt-transcribe, NOT an error rate.

Usage (from nerd-dictation/, needs `uv sync --extra local --extra tinyasr --group bench`):
    uv run --group bench python tests/bench_real.py
Outputs go to ../asr-eval-real/ (outside the git repo: personal audio). Re-running resumes.
"""

import asyncio
import difflib
import glob
import html
import json
import os
import random
import runpy
import statistics
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
from bench_api import ZH_EN_PROMPT, cer, load_env, openai_batch, tinyasr_local  # noqa: E402
from bench_realtime import transcribe as realtime_transcribe  # noqa: E402

ROOT = TESTS_DIR.parent  # nerd-dictation/
DEBUG_DIR = ROOT / "debug_audio"
OUT = ROOT.parent / "asr-eval-real"
CLIPS = OUT / "clips"
RESULTS = OUT / "results.json"
MODEL_DIR = ROOT.parent / "vosk-models" / "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
PER_MONTH = {"03": 9, "04": 8, "05": 2, "06": 1}
SEED = 20261225
REF = "gpt-transcribe"

SYSTEMS = {
    # name: (label, $/min, kind)
    "local-sherpa": ("Local sherpa-onnx (previous engine)", 0.0, "local"),
    "tinyasr-zh": ("Local TinyASR, zh pack (latency: compute time on this machine)", 0.0, "local"),
    "gpt-transcribe": ("OpenAI gpt-transcribe", 0.0045, "batch"),
    "gpt-4o-transcribe": ("OpenAI gpt-4o-transcribe", 0.006, "batch"),
    "gpt-4o-mini-zh": ("OpenAI gpt-4o-mini-transcribe (language=zh)", 0.003, "batch"),
    "whisper-1": ("OpenAI whisper-1", 0.006, "batch"),
    "gpt-live-transcribe": ("OpenAI gpt-live-transcribe (streaming)", 0.017, "stream"),
}


def read_debug_wav(path: Path) -> np.ndarray:
    # nerd-dictation saved float32 samples with sampwidth=4 (i.e. mislabelled as int32 PCM)
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 4 and w.getframerate() == 16000
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.float32).copy()


def speech_seconds(x: np.ndarray, sr: int = 16000) -> float:
    n = int(0.03 * sr)
    frames = x[: len(x) // n * n].reshape(-1, n)
    e = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    return float(np.sum(e > np.percentile(e, 10) + 12) * 0.03)


def select_clips() -> list:
    sel_path = OUT / "selection.json"
    if sel_path.exists():
        return json.loads(sel_path.read_text())
    rng = random.Random(SEED)
    chosen = []
    for month, k in PER_MONTH.items():
        files = sorted(glob.glob(str(DEBUG_DIR / (month + "*.wav"))))
        rng.shuffle(files)
        for f in files:
            if len([c for c in chosen if c["month"] == month]) >= k:
                break
            x = read_debug_wav(Path(f))
            dur = len(x) / 16000
            if not (2 <= dur <= 45) or speech_seconds(x) < 2.0:
                continue
            chosen.append({"src": os.path.basename(f), "month": month, "duration": round(dur, 1)})
    CLIPS.mkdir(parents=True, exist_ok=True)
    for c in chosen:
        x = read_debug_wav(DEBUG_DIR / c["src"])
        pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
        with wave.open(str(CLIPS / c["src"]), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm.tobytes())
    sel_path.write_text(json.dumps(chosen, indent=1))
    return chosen


# -----------------------------------------------------------------------------
# Runners: name -> function(clip_path) -> (text, latency or None)


def make_local():
    import sherpa_onnx

    user_cfg = runpy.run_path(os.path.expanduser("~/.config/nerd-dictation/nerd-dictation.py"))
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=str(MODEL_DIR / "encoder-epoch-99-avg-1.int8.onnx"),
        decoder=str(MODEL_DIR / "decoder-epoch-99-avg-1.onnx"),
        joiner=str(MODEL_DIR / "joiner-epoch-99-avg-1.int8.onnx"),
        tokens=str(MODEL_DIR / "tokens.txt"),
        num_threads=2,
        sample_rate=16000,
        feature_dim=80,
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=1.2,
        rule3_min_utterance_length=300,
        decoding_method="modified_beam_search",
        hotwords_file=str(ROOT / "hotwords.txt"),
        hotwords_score=0.5,
        provider="cpu",
    )

    def run(path: Path):
        with wave.open(str(path)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        x = np.concatenate([x, np.zeros(8000, dtype=np.float32)])
        stream = rec.create_stream()
        segments = []
        # mimic production: 0.1 s chunks, reset at endpoints, each segment pasted in turn
        for i in range(0, len(x), 1600):
            stream.accept_waveform(16000, x[i : i + 1600])
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            if rec.is_endpoint(stream):
                r = rec.get_result(stream)
                if r:
                    segments.append(r)
                rec.reset(stream)
        r = rec.get_result(stream)
        if r:
            segments.append(r)
        return "".join(user_cfg["nerd_dictation_process"](s) for s in segments), None

    return run


def make_api(factory):
    fn = factory()

    def run(path: Path):
        return fn(path.read_bytes())

    return run


def make_stream():
    def run(path: Path):
        with wave.open(str(path)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
        pcm = np.clip(resample_poly(x, 3, 2), -32768, 32767).astype(np.int16).tobytes()
        r = asyncio.run(realtime_transcribe(pcm, "low"))
        return r["text"] or "", r["finalize_s"]

    return run


def runner(name):
    return {
        "local-sherpa": make_local,
        "tinyasr-zh": lambda: make_api(tinyasr_local("zh.tzf.gz")),
        "gpt-transcribe": lambda: make_api(openai_batch("gpt-transcribe", prompt=ZH_EN_PROMPT)),
        "gpt-4o-transcribe": lambda: make_api(openai_batch("gpt-4o-transcribe", prompt=ZH_EN_PROMPT)),
        "gpt-4o-mini-zh": lambda: make_api(
            openai_batch("gpt-4o-mini-transcribe-2025-12-15", language="zh", prompt=ZH_EN_PROMPT)
        ),
        "whisper-1": lambda: make_api(openai_batch("whisper-1", language="zh", prompt=ZH_EN_PROMPT)),
        "gpt-live-transcribe": make_stream,
    }[name]()


def run_system(name, run, clips, results):
    todo = [c for c in clips if c["src"] not in results.get(name, {})]
    if SYSTEMS[name][2] == "batch":
        try:
            run(CLIPS / clips[0]["src"])  # warm-up, unscored
        except Exception:
            pass
    for c in todo:
        try:
            text, lat = run(CLIPS / c["src"])
            res = {"text": text, "latency": None if lat is None else round(lat, 3)}
        except Exception as ex:
            res = {"error": str(ex)[:300]}
        results.setdefault(name, {})[c["src"]] = res
    return name


# -----------------------------------------------------------------------------


def diff_html(ref: str, hyp: str) -> str:
    out = []
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        seg = html.escape(hyp[j1:j2])
        if op == "equal":
            out.append(seg)
        elif op in ("replace", "insert"):
            out.append('<mark title="%s">%s</mark>' % (html.escape(ref[i1:i2]), seg))
        else:
            out.append('<del title="%s">∧</del>' % html.escape(ref[i1:i2]))
    return "".join(out)


def render(clips, results):
    rows_sum = []
    for name, (label, price, kind) in SYSTEMS.items():
        r = results.get(name, {})
        lats = [v["latency"] for v in r.values() if v.get("latency") is not None]
        diffs = [
            cer(v["text"], results[REF][c["src"]]["text"])
            for c in clips
            if (v := r.get(c["src"])) and "text" in v and "text" in results.get(REF, {}).get(c["src"], {})
        ]
        errs = sum(1 for v in r.values() if "error" in v)
        rows_sum.append(
            "<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%d</td></tr>"
            % (
                html.escape(label),
                "—" if name == REF else ("%.1f%%" % (100 * statistics.mean(diffs)) if diffs else "—"),
                ("%.2f s" % statistics.median(lats)) if lats else "—",
                ("$%.4f" % price) if price is not None else "per token",
                errs,
            )
        )
    blocks = []
    for i, c in enumerate(clips, 1):
        ref = results.get(REF, {}).get(c["src"], {}).get("text", "")
        trs = []
        for name, (label, _, _) in SYSTEMS.items():
            v = results.get(name, {}).get(c["src"], {})
            if "error" in v:
                body, d = '<span class="err">failed: %s</span>' % html.escape(v["error"][:160]), ""
            else:
                t = v.get("text", "")
                body = html.escape(t) if name == REF else diff_html(ref, t)
                d = "" if name == REF else "%.0f%%" % (100 * cer(t, ref))
            lat = v.get("latency")
            trs.append(
                '<tr class="%s"><td class="sys">%s</td><td class="num">%s</td><td class="num">%s</td><td>%s</td></tr>'
                % ("ref" if name == REF else "", html.escape(label), d, "" if lat is None else "%.2fs" % lat, body)
            )
        blocks.append(
            '<section><h2>#%d <span class="meta">%s · month %s · %.1f s</span></h2>'
            '<audio controls preload="none" src="clips/%s"></audio>'
            "<table><tr><th>System</th><th>Diff vs ref</th><th>Latency</th><th>Transcript</th></tr>%s</table></section>"
            % (i, c["src"], c["month"].lstrip("0"), c["duration"], c["src"], "".join(trs))
        )
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><title>ASR comparison on real dictation recordings</title>
<style>
body{font:15px/1.6 system-ui,"Noto Sans CJK SC",sans-serif;max-width:1180px;margin:2em auto;padding:0 1em;color:#1d1d1f}
h1{font-size:1.5em}h2{font-size:1.1em;margin:1.8em 0 .4em}.meta{color:#888;font-weight:normal;font-size:.85em}
table{border-collapse:collapse;width:100%%;margin:.4em 0}td,th{border-bottom:1px solid #e5e5e5;padding:.35em .5em;vertical-align:top;text-align:left}
th{font-weight:600;color:#555;font-size:.9em}.sys{white-space:nowrap;color:#444;width:17em}.num{white-space:nowrap;color:#666;width:5em}
tr.ref td{background:#f3f7ff}mark{background:#ffd9d9;border-radius:2px}del{color:#d33;text-decoration:none;font-weight:bold}
.err{color:#b00}.note{background:#fafafa;border-left:3px solid #999;padding:.6em 1em;color:#444}audio{width:100%%;max-width:520px}
</style>
<h1>ASR comparison on %d real dictation recordings</h1>
<p class="note">Recordings are a random sample of the voice typing debug audio, without ground truth.
"Diff vs ref" is the character difference from <b>gpt-transcribe</b> (blue row): how different, <b>not an error rate</b>; listen to judge.
Red background marks characters that differ from the reference (hover for the reference text), a red ∧ marks missing text.
Latency is request start to full transcript; for streaming, end of audio to final transcript; for TinyASR, compute time on this machine; none for sherpa.</p>
<table><tr><th>System</th><th>Mean diff</th><th>Median latency</th><th>$/min</th><th>Failures</th></tr>%s</table>
%s</html>""" % (
        len(clips),
        "".join(rows_sum),
        "".join(blocks),
    )
    (OUT / "index.html").write_text(page)


def main():
    load_env()
    OUT.mkdir(exist_ok=True)
    clips = select_clips()
    print("clips:", len(clips), "total %.0f s" % sum(c["duration"] for c in clips), flush=True)
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    names = [n for n in (sys.argv[1:] or list(SYSTEMS)) if any(c["src"] not in results.get(n, {}) for c in clips)]
    # Build clients serially: concurrent SSLContext creation races in OpenSSL ("unknown error").
    runners = {n: runner(n) for n in names}
    # one thread per system; each thread only touches its own results[name], dump after all finish
    try:
        with ThreadPoolExecutor(max_workers=max(1, len(names))) as ex:
            futures = {n: ex.submit(run_system, n, runners[n], clips, results) for n in names}
            for n, fut in futures.items():
                try:
                    fut.result()
                    print("done", n, flush=True)
                except Exception as e:
                    print("FAILED", n, e, flush=True)
    finally:
        RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    render(clips, results)
    print("wrote", OUT / "index.html")


if __name__ == "__main__":
    main()
