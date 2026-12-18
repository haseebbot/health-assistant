#!/usr/bin/env bash
# =====================================================================================
# STEP 3: install the raw data (checksum-verified), run the cleaning pipeline, verify.
#   usage: bash install_step3.sh [PROJECT_DIR]        (default: ~/health-assistant)
# Safe to re-run. It refuses to overwrite raw data that differs from what it carries.
# =====================================================================================
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${1:-$HOME/health-assistant}"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
[ -d "$ROOT/data/raw" ] || { echo "Project not found at $ROOT. Run Step 1 first."; exit 1; }
command -v "$PY" >/dev/null 2>&1 || { echo "Python environment not found at $PY. Run Step 2 first."; exit 1; }

echo ">> 1/5 verifying the transferred files against SHA256SUMS"
( cd "$HERE/raw" && sha256sum -c ../SHA256SUMS | sed 's/^/   /' )

echo ">> 2/5 installing raw data into data/raw (made read-only)"
for f in "$HERE"/raw/*.csv; do
  b="$(basename "$f")"; dest="$ROOT/data/raw/$b"
  if [ -e "$dest" ]; then
    if cmp -s "$f" "$dest"; then echo "   unchanged: $b"
    else echo "   CONFLICT: $dest exists and differs. Refusing to overwrite raw data."; exit 1; fi
  else cp "$f" "$dest"; chmod 444 "$dest"; echo "   installed: $b"; fi
done
install -m 755 "$HERE/clean_pipeline.py" "$ROOT/scripts/clean_pipeline.py"

echo ">> 3/5 running the cleaning pipeline (it asserts consistency at every step)"
mkdir -p "$ROOT/data/processed" "$ROOT/logs"
if ! "$PY" "$ROOT/scripts/clean_pipeline.py" --input "$ROOT/data/raw" --output "$ROOT/data/processed" \
      > "$ROOT/logs/clean_pipeline.log" 2>&1; then
  echo "   cleaning FAILED. Last lines of logs/clean_pipeline.log:"; tail -n 20 "$ROOT/logs/clean_pipeline.log"; exit 1
fi
grep -E "consistency|round-trip|ALL CHECKS PASSED" "$ROOT/logs/clean_pipeline.log" | sed 's/^/   /'

echo ">> 4/5 checking output sizes"
"$PY" - "$ROOT/data/processed" <<'PYEOF'
import sys, pandas as pd
d = sys.argv[1]
exp = {"diseases.csv": 41, "symptoms.csv": 131, "disease_symptoms.csv": 321,
       "precautions.csv": 162, "cases.csv": 304, "ml_dataset.csv": 304}
bad = 0
for f, n in exp.items():
    got = len(pd.read_csv(f"{d}/{f}", keep_default_na=False))
    print(f"   {f:<24} rows={got:>4}  expected={n:>4}  {'OK' if got == n else 'MISMATCH'}")
    bad += got != n
docs = sum(1 for _ in open(f"{d}/rag_documents.jsonl", encoding="utf-8"))
print(f"   {'rag_documents.jsonl':<24} rows={docs:>4}  expected= 254  {'OK' if docs == 254 else 'MISMATCH'}")
bad += docs != 254
sys.exit(1 if bad else 0)
PYEOF

echo ">> 5/5 comparing with the reference build (the VM uses different library versions than mine)"
( cd "$ROOT/data/processed" && sha256sum -c "$HERE/SHA256SUMS.processed" | sed 's/^/   /' ) \
  || echo "   (a difference is not necessarily an error; send me this output and I will check)"

echo
echo "STEP 3 COMPLETE. Raw data: $ROOT/data/raw   Cleaned data: $ROOT/data/processed"
