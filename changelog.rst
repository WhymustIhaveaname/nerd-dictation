
#########
Changelog
#########

- 2027/01/01: Notifications only for errors the user must see (missing setup, failed transcription or paste,
  stalled audio, a killed process) and sherpa's model loading. No more "Recording", "Stopped", "Cancelled" or
  "Not running": recording shows as GNOME's microphone indicator and success as the pasted text. GNOME Shell keeps
  each ``notify-send`` notification in its list as a separate source (it groups them by process ID), so they had
  piled up by the thousand and opening the calendar / notification list froze the shell for seconds
  (``--transient`` does not prevent that with Do Not Disturb on).
- 2027/01/01: Clipboard commands no longer crash or hang a dictation: restoring the clipboard at the end is best
  effort (a ``wl-paste`` that did not answer within its 2 s timeout had crashed the process, twice in 1443
  dictations, before the debug recording was saved), and every ``wl-copy`` has a 2 s timeout.
- 2026/12/31: Fix ``--terminal-context`` finding no terminal in about one dictation in four with
  ``--clipboard=restore``: the clipboard snapshot ran ``wl-paste`` at the start, which on GNOME briefly takes the
  keyboard focus (it maps a window); it is now taken just before the first paste (and not at all without speech).
- 2026/12/31: The debug JSON and the log also record the focused terminal's title and the directory shown in its
  window (not sent to the model: on real recordings it did not help with directory names).
  ``tests/replay_context.py`` replays recorded segments with extra screen context.
- 2026/12/29: ``--engine=tinyasr`` can use TinyASR's native library (optional, built by ``tinyasr-build.sh`` into
  ``models/libtinyasr.so``, used when present): multi-threaded (``--tinyasr-threads``, default 4), a 6 s segment in
  0.16 s instead of 0.9 s with the WebAssembly build; ``--tinyasr-lib`` for another location.
- 2026/12/29: Add ``--engine=tinyasr``: offline recognition with Telegram's TinyASR (its WebAssembly build run by
  wasmtime, extra ``tinyasr``), in the same segmenting pipeline as ``openai`` (``text_from_openai_pipe`` is now
  ``text_from_vad_pipe``). New options ``--tinyasr-model``, ``--tinyasr-lang``, ``--tinyasr-wasm``;
  ``--terminal-context`` biases it towards the words on screen. ``voice-typing.sh``: ``ENGINE=tinyasr``,
  ``TINYASR_MODEL``, ``TINYASR_LANG``, ``TINYASR_ARGS``. Benchmarks: ``tinyasr-zh`` in ``bench_api.py`` and
  ``bench_real.py``.
- 2026/12/29: Timing in the log and the debug JSON, to locate slow dictations: per segment the time it was
  queued, sent and pasted, the FLAC size, every HTTP attempt (duration, status or error, OpenAI's own processing
  time from ``openai-processing-ms``); per session the warm-up request and the time from stop to done.
  Retries, slow warm-ups and slow pastes are logged.
- 2026/12/28: Add ``--start-timeout`` (wait for the first speech; was a hardcoded minimum of 8 s).
  ``voice-typing.sh`` defaults: ``TIMEOUT=3`` (was 5) and ``START_TIMEOUT=5``.
- 2026/12/26: The per-session debug JSON also records the input source (microphone) used.
- 2026/12/26: Add ``--clipboard=keep|restore`` for ``YDOTOOL_CLIPBOARD``: ``restore`` puts back the clipboard
  content from before the dictation (unless something else was copied meanwhile); ``keep`` is the old behavior.
- 2026/12/25: Personal settings moved out of the code and scripts: no default prompt, English context labels,
  ``voice-typing.sh`` reads ``~/.config/voice-typing/config`` (documented in ``voice-typing.conf.example``)
  and locates itself; the OpenAI engine checks for the VAD model, ``pw-record`` and the API key at start.
- 2026/12/25: Add ``--engine=openai``: Silero VAD splits speech at pauses, each segment is transcribed by the
  OpenAI API (``--openai-model``, default ``gpt-transcribe``) and pasted in order.
  New options ``--openai-prompt``, ``--vad-pause``, ``--vad-model``, ``--ascii-punctuation``.
- 2026/12/25: ``voice-typing.sh`` defaults to the OpenAI engine (fresh process per dictation, pidfile, log file);
  ``voice-typing-kill.sh`` cancels and force-kills unresponsive processes.
- 2026/12/25: Manage dependencies with uv (``pyproject.toml``); sherpa-onnx and sounddevice moved to the ``local`` extra.
- 2026/12/25: OpenAI engine records through ``pw-record`` instead of PortAudio, whose ALSA probing woke the
  suspended discrete GPU and delayed recording by ~2 s; recording now starts ~0.15 s after the hotkey.
- 2026/12/25: Adaptive input gain in front of the VAD (no fixed level threshold), segments uploaded as FLAC
  and peak-normalized.
- 2026/12/25: Add ``--no-trailing-period`` (a segment's final period is typed only when more text follows) and
  ``--terminal-context`` (text on the focused terminal's screen, read via AT-SPI, is sent as context).
- 2026/12/25: ``--debug-audio-dir`` also writes a JSON per session (screen context, prompts, per-segment results).
- 2026/02/28: Add ``--engine=sherpa`` for sherpa-onnx streaming speech recognition with CUDA GPU acceleration.
- 2026/02/28: Add ``--simulate-input-tool=YDOTOOL_CLIPBOARD`` for Wayland clipboard injection via ``wl-copy``.
- 2026/02/28: Timeout auto-suspend in ``--continuous`` mode (``SIGUSR1`` instead of exit).
- 2023/02/09: Add ``--vosk-grammar-file`` allowing a restricted set of words.
- 2023/02/09: Use ``SIGHUB`` to reload the user configuration at run-time.
- 2023/02/02: Add ``--suspend-on-start`` argument to the ``begin`` sub-command.
- 2023/02/02: Add ``suspend`` & ``resume`` sub-commands for process level suspend/resume.
- 2022/11/03: Add ``dotool`` support with ``--simpulate-input-tool=DOTOOL``.
- 2022/06/05: Add packaging script for PIP/setup-tools to optionally install via PIP.
- 2022/05/16: Add ``ydotool`` support with ``--simpulate-input-tool=YDOTOOL``.
- 2022/04/18: Add ``--input`` option to specify audio recording command, added ``sox`` input.
- 2022/01/21: Add ``--config`` option to specify a custom configuration file location.
- 2022/01/21: Correct error reporting an error when evaluating the user configuration fails.
- 2022/01/10: Improve error message when ``xdotool`` is not found.
- 2022/01/09: Fix ``--numbers-as-digits`` bug where numbers with the same decimal place value where accumulated,
  e.g. "one hundred two hundred" is now interrupted as "100 200" instead of "10,200".
- 2022/01/05: Fix ``--numbers-as-digits`` bug adding where quoted numbers would accumulate,
  e.g. "one hundred and fifty twelve" would be interpreted as "162" instead of "150 12".
- 2022/01/05: Fix bug interpreting a series of numbers over 9, as well as stripping leading zeros.
- 2021/10/05: Fix bug where quickly running begin/end would leave dictation enabled.
- 2021/07/08: Add ``--sample-rate``, optionally set the sample rate used for recording.
- 2021/06/25: Add ``--idle-time``, optionally idle to avoid high CPU usage for no perceptual gain (fixes #6).
- 2021/06/07: Add ``--delay-exit``, convenient when pushed to talk is used.
- 2021/06/07: Improve recording logic to capture more of the end of the recording before exiting.
- 2021/05/30: Fix error with ``xdotool`` mistaking text as arguments.
- 2021/05/30: Fix adding numbers with "and", "one and two" now resolve to "1 and 2" not "3".
- 2021/05/30: Add numeric scales up to 'centillion' (10**303).
- 2021/05/30: Fix error converting isolated scales to numerals so ``thousands`` becomes ``1000s``.
- 2021/05/29: Support typing during dictation (disable with ``--defer-output``).
- 2021/05/28: Add ``--timeout`` flag to finish when no speech is detected for a given number of seconds.
- 2021/05/27: Add an ``--output`` flag so text can be printed to the standard output using ``--output=STDOUT``.
  which may be useful for some tasks.
- 2021/05/27: Ignore arguments after ``-`` (so they can be read by user configuration script).
