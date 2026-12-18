#!/usr/bin/env python3
"""Step 2 check: is the Python environment ready? Exit code 0 = ready.
usage: python scripts/verify_env.py [--no-dev]"""
import importlib
import platform
import sys

NEEDED = [("numpy", (1, 26)), ("pandas", (2, 0)), ("sklearn", (1, 3))]
DEV = [("pytest", (7, 4))]
problems = []


def vt(v):
    out = []
    for x in v.split(".")[:2]:
        out.append(int("".join(c for c in x if c.isdigit()) or 0))
    return tuple(out)


print(f"python    {platform.python_version()}   {sys.executable}")
if sys.version_info < (3, 10):
    problems.append("Python 3.10+ required")
in_venv = sys.prefix != sys.base_prefix
print("venv      " + ("active" if in_venv else "NOT ACTIVE"))
if not in_venv:
    problems.append("virtual environment not active: run  source .venv/bin/activate")

for name, minimum in NEEDED + ([] if "--no-dev" in sys.argv else DEV):
    try:
        v = importlib.import_module(name).__version__
        good = vt(v) >= minimum
        print(f"{name:<9} {v}" + ("" if good else f"   TOO OLD (need >= {'.'.join(map(str, minimum))})"))
        if not good:
            problems.append(f"{name} is too old")
    except ImportError:
        print(f"{name:<9} MISSING")
        problems.append(f"{name} is missing: pip install -r requirements-dev.txt")

if not problems:  # smoke test the exact features the assistant relies on
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        assert pd.DataFrame({"a": [1]}).to_csv(index=False, lineterminator="\n") == "a\n1\n"
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                              token_pattern=r"(?u)\b\w+\b").fit(["high fever and chills", "itching and skin rash"])
        assert (vec.transform(["fever"]) @ vec.transform(["high fever and chills"]).T).toarray()[0, 0] > 0
        print("smoke     pandas CSV + TF-IDF retrieval: OK")
    except Exception as e:
        problems.append(f"smoke test failed: {type(e).__name__}: {e}")

print("\nRESULT: " + ("READY" if not problems else "NOT READY\n  - " + "\n  - ".join(problems)))
sys.exit(0 if not problems else 1)
