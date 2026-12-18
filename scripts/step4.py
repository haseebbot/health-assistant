#!/usr/bin/env python3
"""Step 4 runner (works the same in PowerShell and bash).

Creates the review sheet and status file (never overwrites an existing sheet), rebuilds the RAG documents
from the tables, audits the data, and runs the automated tests. Stops at the first failure.

usage (from the project folder, with the venv active):   python scripts/step4.py
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = os.environ.get("TEST_RUNNER", "unittest")    # "pytest" also works (needs pytest 9+ for subtests)
TESTS = ([sys.executable, "-m", "pytest", "-q"] if RUNNER == "pytest"
         else [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-q"])
kb = [sys.executable, "-m", "app.kb.kb_tools"]
STEPS = [
    ("create review sheet + status file", kb + ["export-review"]),
    ("rebuild RAG documents from the tables", kb + ["build"]),
    ("audit data integrity and verification coverage", kb + ["audit"]),
    ("run the automated tests", TESTS),
]

for i, (title, cmd) in enumerate(STEPS, 1):
    print(f"\n>> {i}/{len(STEPS)} {title}", flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        print(f"\nSTEP 4 FAILED at: {title}")
        sys.exit(1)
print("\nSTEP 4 COMPLETE: the RAG core runs from app/ and all tests pass.")
