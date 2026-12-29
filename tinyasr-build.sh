#!/bin/bash
# Optional: build TinyASR's native library into models/libtinyasr.so. --engine=tinyasr then uses it instead of
# the WebAssembly build: multi-threaded and several times faster (on an i9-13900H laptop ~56x realtime with the
# default 4 threads, against ~8x), and wasmtime is no longer needed.
#
# Needs git and Rust >= 1.85 (e.g. `sudo dnf install cargo`, or https://rustup.rs). The crate has no dependencies
# and no build script. The source is pinned to the version the language packs and the wasm build come from.
set -euo pipefail

COMMIT=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
ND_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

command -v cargo >/dev/null || { echo "cargo not found: install Rust >= 1.85 first" >&2; exit 1; }
git clone --quiet --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git "$WORK/tinyasr"
cd "$WORK/tinyasr"
git sparse-checkout set --no-cone /src/ /include/ /Cargo.toml /LICENSE  # skip the model files in the repository
git checkout --quiet "$COMMIT"
# The crate builds a static library for C; a shared one is what Python loads.
cargo rustc --release --lib --features c-api --crate-type cdylib
mkdir -p "$ND_DIR/models"
cp target/release/libtinyasr.so "$ND_DIR/models/libtinyasr.so"
echo "Built $ND_DIR/models/libtinyasr.so"
