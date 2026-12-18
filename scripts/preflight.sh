#!/usr/bin/env bash
# Preflight: reports what this VM can run. READ-ONLY: changes nothing.
#   usage: bash scripts/preflight.sh      (also saves logs/preflight.txt)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/logs/preflight.txt"
mkdir -p "$ROOT/logs"
{
echo "== OS ==";      (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") || uname -a
echo "kernel: $(uname -r)   arch: $(uname -m)"
echo "== CPU ==";     echo "cores: $(nproc 2>/dev/null)"; grep -m1 'model name' /proc/cpuinfo 2>/dev/null || true
echo "== RAM ==";     free -h 2>/dev/null | sed -n '1,2p'
echo "== DISK (project volume) =="; df -h "$ROOT" | sed -n '1,2p'
echo "== GPU ==";     if command -v nvidia-smi >/dev/null 2>&1; then
                         nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
                       else echo "no NVIDIA GPU or driver found"; fi
echo "== PYTHON =="
for p in python3 python3.13 python3.12 python3.11 python3.10 python3.9; do
  command -v "$p" >/dev/null 2>&1 && echo "$p: $($p --version 2>&1)"
done
python3 -c "import venv, ensurepip; print('venv + ensurepip: OK')" 2>/dev/null \
  || echo "venv/ensurepip: MISSING (sudo apt install python3-venv)"
echo "== TOOLS =="
for t in git curl unzip make docker ollama; do
  command -v "$t" >/dev/null 2>&1 && echo "$t: yes" || echo "$t: no"
done
echo "== NETWORK =="
for u in https://pypi.org https://ollama.com https://huggingface.co; do
  curl -fsS -m 6 -o /dev/null "$u" 2>/dev/null && echo "$u: reachable" || echo "$u: NOT reachable"
done
echo "== USER =="
echo "user: $(whoami)   passwordless sudo: $(sudo -n true 2>/dev/null && echo yes || echo no)"
} 2>&1 | tee "$OUT"
echo; echo "Saved to $OUT"
