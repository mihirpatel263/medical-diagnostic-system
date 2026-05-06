#!/usr/bin/env bash
# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# setup.sh — Install dependencies and start the Medical Diagnostic System
#           in development mode (no Docker required).
#           All inference is performed by real VLM/BiomedCLIP models.
#           Models are downloaded from HuggingFace on first use.
#
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PYTHON=${PYTHON:-/usr/bin/python3.12}
VENV_DIR=".venv"

log() { echo -e "\033[1;34m[setup]\033[0m $*"; }
ok()  { echo -e "\033[1;32m[ ok ]\033[0m $*"; }
err() { echo -e "\033[1;31m[err ]\033[0m $*" >&2; }

# ─── Check Python ──────────────────────────────────────────────────────────────
log "Checking Python version…"
PY_VERSION=$($PYTHON --version 2>&1)
log "Found: $PY_VERSION"

# ─── Create virtual environment ───────────────────────────────────────────────
if [[ ! -d "$VENV_DIR" ]]; then
  log "Creating virtual environment at $VENV_DIR…"
  $PYTHON -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
ok "Activated virtual environment"

# ─── Install dependencies ─────────────────────────────────────────────────────
log "Installing core dependencies…"
pip install --quiet --upgrade pip
pip install --quiet \
  uvicorn fastapi "pydantic>=2" pydantic-settings \
  sqlalchemy aiosqlite greenlet httpx \
  Pillow numpy python-multipart aiofiles

log "Installing ML / inference dependencies (torch, transformers, open_clip)…"
pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --quiet transformers accelerate huggingface_hub open_clip_torch
ok "All dependencies installed"

# ─── HuggingFace token ────────────────────────────────────────────────────────
HF_TOKEN_FILE="$HOME/.cache/huggingface/token"
if [[ -z "${HF_TOKEN:-}" ]] && [[ ! -f "$HF_TOKEN_FILE" ]]; then
  log "No HuggingFace token found.  Models will be downloaded on first request."
  log "To enable gated model access, set:  export HF_TOKEN=hf_..."
elif [[ -n "${HF_TOKEN:-}" ]]; then
  mkdir -p "$HOME/.cache/huggingface"
  echo -n "$HF_TOKEN" > "$HF_TOKEN_FILE"
  chmod 600 "$HF_TOKEN_FILE"
  ok "HuggingFace token saved to cache."
else
  ok "HuggingFace token found at $HF_TOKEN_FILE"
fi

# ─── Copy env file ────────────────────────────────────────────────────────────
if [[ ! -f ".env" ]]; then
  cp .env.example .env 2>/dev/null || true
  log "Created .env from .env.example"
fi

# ─── Create required directories ──────────────────────────────────────────────
mkdir -p uploads
ok "Upload directory ready"

# ─── Start server ─────────────────────────────────────────────────────────────
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8080}

log "Starting Medical Diagnostic System on http://${HOST}:${PORT}"
echo ""
echo "  ╔══════════════════════════════════════════════╗"
echo "  ║  Intelligent Multimodal Medical Diagnostic  ║"
echo "  ╠══════════════════════════════════════════════╣"
echo "  ║  UI:   http://localhost:${PORT}/             ║"
echo "  ║  Docs: http://localhost:${PORT}/docs         ║"
echo "  ║  Models download automatically on first use ║"
echo "  ╚══════════════════════════════════════════════╝"
echo ""

HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token" 2>/dev/null || echo '')}" \
  PYTHONPATH="$DIR" \
  uvicorn app.server:app --host "$HOST" --port "$PORT" --reload
