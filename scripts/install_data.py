#!/usr/bin/env python3
"""Install and verify the data. Works the same on Windows and Linux.

  1. verifies data/raw/*.csv against data/reference/raw.sha256
  2. runs the cleaning pipeline (data/raw -> data/processed)
  3. checks row counts and compares with the reference build

usage (project folder, venv active):   python scripts/install_data.py
"""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, REF = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "data" / "reference"
EXPECTED_ROWS = {"diseases.csv": 41, "symptoms.csv": 131, "disease_symptoms.csv": 321,
                 "precautions.csv": 162, "cases.csv": 304, "ml_dataset.csv": 304}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(path: Path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                digest, name = line.strip().split(None, 1)
                out[name.strip().lstrip("*")] = digest
    return out


def fail(msg: str):
    print(f"\nFAILED: {msg}")
    sys.exit(1)


print(">> 1/4 verifying raw data against checksums")
for name, expected in sorted(read_sums(REF / "raw.sha256").items()):
    p = RAW / name
    if not p.exists():
        fail(f"{p} is missing")
    ok = sha256(p) == expected
    print(f"   {name}: {'OK' if ok else 'CHECKSUM MISMATCH'}")
    if not ok:
        fail(f"{name} differs from the original (edited, damaged, or its line endings were converted by Git?)")

print(">> 2/4 running the cleaning pipeline (it asserts consistency at every step)")
PROC.mkdir(parents=True, exist_ok=True)
(ROOT / "logs").mkdir(exist_ok=True)
run = subprocess.run([sys.executable, str(ROOT / "scripts" / "clean_pipeline.py"),
                      "--input", str(RAW), "--output", str(PROC)],
                     capture_output=True, text=True, encoding="utf-8", errors="replace")
(ROOT / "logs" / "clean_pipeline.log").write_text(run.stdout + run.stderr, encoding="utf-8")
if run.returncode != 0:
    print("\n".join((run.stdout + run.stderr).splitlines()[-20:]))
    fail("the cleaning pipeline failed (full log: logs/clean_pipeline.log)")
for line in run.stdout.splitlines():
    if any(k in line for k in ("consistency", "round-trip", "ALL CHECKS PASSED")):
        print("  ", line.strip())

print(">> 3/4 checking output sizes")
import pandas as pd  # noqa: E402  (imported late so a missing package gives a clear message above)
bad = 0
for name, want in EXPECTED_ROWS.items():
    got = len(pd.read_csv(PROC / name, keep_default_na=False))
    print(f"   {name:<24} rows={got:>4}  expected={want:>4}  {'OK' if got == want else 'MISMATCH'}")
    bad += got != want
with open(PROC / "rag_documents.jsonl", encoding="utf-8") as f:
    docs = sum(1 for _ in f)
print(f"   {'rag_documents.jsonl':<24} rows={docs:>4}  expected= 254  {'OK' if docs == 254 else 'MISMATCH'}")
bad += docs != 254
if bad:
    fail("row counts do not match what the cleaning should produce")

print(">> 4/4 comparing with the reference build (library versions differ between machines)")
same = True
for name, expected in sorted(read_sums(REF / "processed.sha256").items()):
    ok = sha256(PROC / name) == expected
    same &= ok
    print(f"   {name}: {'OK' if ok else 'DIFFERENT'}")
if not same:
    print("   (a difference is not necessarily an error; send me this output and I will check)")

print("\nDATA INSTALL COMPLETE")
