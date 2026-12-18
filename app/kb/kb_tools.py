#!/usr/bin/env python3
"""
kb_tools.py - data governance for the knowledge base.

The CSV tables in data/ are the single source of truth. RAG documents are always *derived* from them, so a
fact that is rejected or not yet reviewed can never leak into an answer when the pipeline runs in verified mode.

  python -m app.kb.kb_tools export-review                    -> review/review_sheet.csv  (give to a clinician)
  python -m app.kb.kb_tools apply-review review/done.csv     -> data/review_status.csv   (+ rebuilds documents)
  python -m app.kb.kb_tools build [--mode all|verified]      -> data/rag_documents.jsonl
  python -m app.kb.kb_tools audit                            -> integrity + verification coverage report

Fact types and ids (one review decision per fact):
  description   D001            symptom_link   D001:S002
  precaution    D001:2          severity       S002
Decisions: approve | reject | edit (edit allowed for description, precaution and severity only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path(os.environ.get("ASSISTANT_DATA_DIR") or PROJECT_ROOT / "data" / "processed")
if not DEFAULT_DATA.is_absolute():
    DEFAULT_DATA = PROJECT_ROOT / DEFAULT_DATA
DEFAULT_REVIEW = PROJECT_ROOT / "data" / "review" / "review_sheet.csv"
STATUS_COLS = ["fact_type", "fact_id", "status", "edited_value", "reviewer", "reviewed_on", "notes"]
FACT_TYPES = ("description", "symptom_link", "precaution", "severity")
GOOD = ("approved", "edited")


# ------------------------------------------------------------------------------------------ status file
def read_status(d: Path) -> pd.DataFrame:
    p = Path(d) / "review_status.csv"
    if p.exists():
        return pd.read_csv(p, keep_default_na=False, dtype=str)
    return pd.DataFrame(columns=STATUS_COLS)


def _raw(d: Path):
    return (pd.read_csv(d / "diseases.csv", keep_default_na=False),
            pd.read_csv(d / "symptoms.csv", keep_default_na=False),
            pd.read_csv(d / "disease_symptoms.csv"),
            pd.read_csv(d / "precautions.csv", keep_default_na=False))


def all_fact_ids(d: Path) -> list[tuple[str, str]]:
    dis, sym, edg, pre = _raw(Path(d))
    return ([("description", i) for i in dis.disease_id] +
            [("symptom_link", f"{r.disease_id}:{r.symptom_id}") for r in edg.itertuples()] +
            [("precaution", f"{r.disease_id}:{r.precaution_order}") for r in pre.itertuples()] +
            [("severity", i) for i in sym.symptom_id])


def coverage(d: Path) -> dict:
    d = Path(d)
    sm = {(r.fact_type, r.fact_id): r.status for r in read_status(d).itertuples()}
    out = {}
    for t in FACT_TYPES:
        ids = [i for tt, i in all_fact_ids(d) if tt == t]
        c = Counter(sm.get((t, i), "pending") for i in ids)
        out[t] = {"total": len(ids), **{k: c.get(k, 0) for k in ("approved", "edited", "rejected", "pending")}}
    tot = sum(v["total"] for v in out.values())
    good = sum(v["approved"] + v["edited"] for v in out.values())
    out["_overall"] = {"total": tot, "verified": good, "verified_pct": round(100 * good / tot, 1) if tot else 0.0}
    return out


# ------------------------------------------------------------------------------------------ load + filter
def load_tables(data_dir: str | Path, mode: str = "all") -> dict:
    """mode='all': everything except rejected facts. mode='verified': only approved/edited facts."""
    assert mode in ("all", "verified"), "mode must be 'all' or 'verified'"
    d = Path(data_dir)
    dis, sym, edg, pre = _raw(d)
    sm = {(r.fact_type, r.fact_id): (r.status, r.edited_value) for r in read_status(d).itertuples()}
    st = lambda t, i: sm.get((t, i), ("pending", ""))
    keep = (lambda s: s in GOOD) if mode == "verified" else (lambda s: s != "rejected")

    desc = []
    for r in dis.itertuples():
        s, e = st("description", r.disease_id)
        desc.append("" if not keep(s) else (e if s == "edited" and e else r.description))
    dis = dis.assign(description=desc)

    sev = []
    for r in sym.itertuples():
        s, e = st("severity", r.symptom_id)
        sev.append(np.nan if not keep(s) else (float(e) if s == "edited" and e else float(r.severity_weight)))
    sym = sym.assign(severity_weight=sev)

    edg = edg[[keep(st("symptom_link", f"{r.disease_id}:{r.symptom_id}")[0]) for r in edg.itertuples()]].copy()
    edg["severity_weight"] = edg.symptom_id.map(dict(zip(sym.symptom_id, sym.severity_weight)))

    rows = []
    for r in pre.itertuples():
        s, e = st("precaution", f"{r.disease_id}:{r.precaution_order}")
        if not keep(s):
            continue
        rows.append({"disease_id": r.disease_id, "disease": r.disease,
                     "precaution": e if s == "edited" and e else r.precaution,
                     "review_flag": 0 if s in GOOD else r.review_flag, "review_reason": r.review_reason})
    pre = pd.DataFrame(rows, columns=["disease_id", "disease", "precaution", "review_flag", "review_reason"])
    pre.insert(2, "precaution_order", pre.groupby("disease_id").cumcount() + 1)

    has = set(edg.disease_id) | set(pre.disease_id) | set(dis.loc[dis.description != "", "disease_id"])
    dis = dis[dis.disease_id.isin(has)].reset_index(drop=True)
    return {"diseases": dis, "symptoms": sym, "edges": edg.reset_index(drop=True),
            "precautions": pre.reset_index(drop=True)}


# ------------------------------------------------------------------------------------------ documents
def build_documents(diseases, symptoms, edges, precautions) -> list[dict]:
    """Self-contained RAG chunks derived from the tables (condition name is in every chunk)."""
    sev_txt = lambda w: "" if pd.isna(w) else f" (severity {int(w)})"
    edges = edges.sort_values(["disease_id", "support_ratio", "severity_weight", "symptom"],
                              ascending=[True, False, False, True], na_position="last")
    ftype = dict(zip(symptoms.symptom, symptoms.feature_type))
    disp = dict(zip(symptoms.symptom, symptoms.display_name))
    docs = []
    for r in diseases.itertuples():
        did, d = r.disease_id, r.disease
        aliases = [a for a in str(r.aliases).split("|") if a]
        e = edges[edges.disease_id == did]
        p = precautions[precautions.disease_id == did]
        if r.description:
            text = f"Condition: {d}\n" + (f"Also known as: {', '.join(aliases)}\n" if aliases else "") \
                   + f"Description: {r.description}"
            docs.append({"id": f"disease_overview::{did}", "text": text,
                         "metadata": {"doc_type": "disease_overview", "disease_id": did, "disease": d,
                                      "aliases": aliases}})
        if len(e):
            fmt = lambda df: ", ".join(f"{disp[x.symptom]}{sev_txt(x.severity_weight)}" for x in df.itertuples())
            sym_e = e[e.symptom.map(lambda s: ftype[s] == "symptom")]
            rf_e = e[e.symptom.map(lambda s: ftype[s] != "symptom")]
            text = (f"Condition: {d}\nSymptoms and signs associated with {d} in this dataset, "
                    f"most consistently reported first: {fmt(sym_e)}.")
            if len(rf_e):
                text += f"\nRisk factors or history associated with {d}: {fmt(rf_e)}."
            if e.severity_weight.notna().any():
                text += "\nSeverity scale: 1 (lowest) to 7 (highest)."
            docs.append({"id": f"disease_symptoms::{did}", "text": text,
                         "metadata": {"doc_type": "disease_symptoms", "disease_id": did, "disease": d,
                                      "symptoms": list(e.symptom), "n_symptoms": len(e)}})
        if len(p):
            text = f"Condition: {d}\nPrecautions and self-care suggestions for {d}:\n" + \
                   "\n".join(f"{x.precaution_order}. {x.precaution}" for x in p.itertuples())
            docs.append({"id": f"disease_precautions::{did}", "text": text,
                         "metadata": {"doc_type": "disease_precautions", "disease_id": did, "disease": d,
                                      "needs_clinical_review": bool(p.review_flag.astype(int).any())}})
    for r in symptoms.itertuples():
        e = edges[edges.symptom_id == r.symptom_id].sort_values(["support_ratio", "disease"], ascending=[False, True])
        if not len(e):
            continue
        kind = "symptom" if r.feature_type == "symptom" else "risk factor or history"
        n = len(e)
        text = (f"Symptom: {r.display_name}\nType: {kind}\n"
                + ("" if pd.isna(r.severity_weight) else f"Severity weight: {int(r.severity_weight)} (scale 1 to 7)\n")
                + f"Conditions in this dataset that list {r.display_name}: {', '.join(e.disease)} "
                  f"({n} condition{'s' if n != 1 else ''}).")
        docs.append({"id": f"symptom::{r.symptom_id}", "text": text,
                     "metadata": {"doc_type": "symptom", "symptom_id": r.symptom_id, "symptom": r.symptom,
                                  "severity_weight": None if pd.isna(r.severity_weight) else int(r.severity_weight),
                                  "feature_type": kind, "disease_ids": list(e.disease_id)}})
    return docs


def docs_for(data_dir, mode="all"):
    t = load_tables(data_dir, mode)
    return build_documents(t["diseases"], t["symptoms"], t["edges"], t["precautions"])


def write_jsonl(docs, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------------------ review sheet
def _description_flags(kb, ext, did, text, listed):
    flags = []
    mentioned = {m.symptom for m in ext.extract(text) if m.kind != "weak" and not m.negated}
    extra = sorted(mentioned - listed)
    if extra:
        flags.append("description mentions symptoms not linked in data: " + ", ".join(extra))
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if re.search(r"\b(uncommon|rare|rarely|seldom|does not|doesn't|no symptoms|not cause)\b", sent, re.I):
            hit = {m.symptom for m in ext.extract(sent) if m.kind != "weak" and not m.negated} & listed
            if hit or re.search(r"cause\w*\s+(any\s+)?symptoms", sent, re.I):
                flags.append("description says this is uncommon/absent but data links it: "
                             + (", ".join(sorted(hit)) or "all symptoms"))
    return " | ".join(flags)


def export_review(data_dir, out, force=False):
    from app.rag.core import KnowledgeBase, SymptomExtractor      # lazy: core imports this module
    d = Path(data_dir)
    if Path(out).exists() and not force:
        print(f"[export-review] {out} already exists, left untouched (use --force to overwrite)")
        ensure_status_file(d)
        return
    kb = KnowledgeBase(d, mode="all")
    ext = SymptomExtractor(kb)
    dis, sym, edg, pre = _raw(d)
    disp = dict(zip(sym.symptom_id, sym.display_name))
    ftype = dict(zip(sym.symptom_id, sym.feature_type))
    listed = edg.groupby("disease_id").symptom.apply(set).to_dict()
    rows = []
    for r in dis.itertuples():
        rows.append(("description", r.disease_id, r.disease, r.description,
                     _description_flags(kb, ext, r.disease_id, r.description, listed.get(r.disease_id, set()))))
    for r in edg.itertuples():
        flag = "risk factor / history, not a symptom" if ftype[r.symptom_id] != "symptom" else ""
        rows.append(("symptom_link", f"{r.disease_id}:{r.symptom_id}", r.disease,
                     f"{r.disease} -> {disp[r.symptom_id]}  (present in {r.n_cases_with_symptom} of {r.n_cases} "
                     f"source records)", flag))
    for r in pre.itertuples():
        rows.append(("precaution", f"{r.disease_id}:{r.precaution_order}", r.disease, r.precaution, r.review_reason))
    for r in sym.itertuples():
        rows.append(("severity", r.symptom_id, "(all diseases)",
                     f"{r.display_name}: severity weight {r.severity_weight} on a 1-7 scale", ""))
    df = pd.DataFrame(rows, columns=["fact_type", "fact_id", "disease", "content", "auto_flags"])
    for c in ("decision", "edited_value", "reviewer", "reviewed_on", "notes"):
        df[c] = ""
    order = {t: i for i, t in enumerate(("description", "precaution", "symptom_link", "severity"))}
    df = df.sort_values(["disease", "fact_type"], key=lambda s: s.map(order) if s.name == "fact_type" else s)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig", lineterminator="\n")
    flagged = int((df.auto_flags != "").sum())
    print(f"[export-review] {len(df)} facts -> {out}  ({flagged} carry automatic flags)")
    ensure_status_file(d)


def ensure_status_file(d: Path):
    p = Path(d) / "review_status.csv"
    if not p.exists():
        rows = [{"fact_type": t, "fact_id": i, "status": "pending", "edited_value": "", "reviewer": "",
                 "reviewed_on": "", "notes": ""} for t, i in all_fact_ids(d)]
        pd.DataFrame(rows, columns=STATUS_COLS).to_csv(p, index=False, lineterminator="\n")
        print(f"[status] created {p} with {len(rows)} facts, all pending")


def apply_review(data_dir, sheet):
    d = Path(data_dir)
    ensure_status_file(d)
    st = read_status(d).set_index(["fact_type", "fact_id"])
    sh = pd.read_csv(sheet, keep_default_na=False, dtype=str, encoding="utf-8-sig")
    need = {"fact_type", "fact_id", "decision", "edited_value", "reviewer", "reviewed_on", "notes"}
    if not need <= set(sh.columns):
        sys.exit(f"[apply-review] sheet is missing columns: {sorted(need - set(sh.columns))}")
    errors, applied = [], 0
    seen = set()
    for n, r in enumerate(sh.itertuples(), start=2):
        dec = r.decision.strip().lower()
        if not dec:
            continue
        key = (r.fact_type, r.fact_id)
        if key in seen:
            errors.append(f"row {n}: duplicate decision for {key}")
        seen.add(key)
        if key not in st.index:
            errors.append(f"row {n}: unknown fact {key}")
        if dec not in ("approve", "reject", "edit"):
            errors.append(f"row {n}: decision must be approve/reject/edit, got {dec!r}")
        if not r.reviewer.strip():
            errors.append(f"row {n}: reviewer name is required")
        if dec == "edit":
            if r.fact_type == "symptom_link":
                errors.append(f"row {n}: symptom links cannot be edited, use reject")
            if not r.edited_value.strip():
                errors.append(f"row {n}: edit needs edited_value")
            if r.fact_type == "severity" and not re.fullmatch(r"[1-7]", r.edited_value.strip()):
                errors.append(f"row {n}: severity must be an integer 1-7")
    if errors:
        print("[apply-review] NOTHING APPLIED. Fix these rows:\n  " + "\n  ".join(errors[:40]))
        sys.exit(1)
    for r in sh.itertuples():
        dec = r.decision.strip().lower()
        if not dec:
            continue
        st.loc[(r.fact_type, r.fact_id), ["status", "edited_value", "reviewer", "reviewed_on", "notes"]] = [
            {"approve": "approved", "reject": "rejected", "edit": "edited"}[dec],
            r.edited_value.strip() if dec == "edit" else "", r.reviewer.strip(),
            r.reviewed_on.strip() or str(date.today()), r.notes.strip()]
        applied += 1
    st.reset_index().to_csv(d / "review_status.csv", index=False, lineterminator="\n")
    print(f"[apply-review] applied {applied} decisions")
    write_jsonl(docs_for(d, "all"), d / "rag_documents.jsonl")
    audit(d)


# ------------------------------------------------------------------------------------------ audit
def data_hash(d: Path) -> str:
    h = hashlib.sha256()
    for f in ("diseases.csv", "symptoms.csv", "disease_symptoms.csv", "precautions.csv", "review_status.csv"):
        p = Path(d) / f
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def audit(data_dir) -> bool:
    d = Path(data_dir)
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    dis, sym, edg, pre = _raw(d)
    print("Integrity")
    check("disease ids unique", dis.disease_id.is_unique)
    check("symptom ids unique", sym.symptom_id.is_unique)
    check("edges reference known diseases and symptoms",
          set(edg.disease_id) <= set(dis.disease_id) and set(edg.symptom_id) <= set(sym.symptom_id))
    check("precautions reference known diseases", set(pre.disease_id) <= set(dis.disease_id))
    check("no duplicate disease-symptom links", not edg.duplicated(["disease_id", "symptom_id"]).any())
    check("every disease has description, symptoms and precautions",
          (dis.description != "").all() and set(dis.disease_id) <= set(edg.disease_id) and set(dis.disease_id) <= set(pre.disease_id))
    check("no non-ASCII characters in text fields",
          all(all(ord(c) < 128 for c in str(v)) for v in list(dis.description) + list(pre.precaution)))
    p = d / "rag_documents.jsonl"
    if not p.exists():
        check("rag_documents.jsonl exists", False, "(missing: run `python -m app.kb.kb_tools build`)")
    else:
        with open(p, encoding="utf-8") as f:
            on_disk = [json.loads(line) for line in f]
        fresh = on_disk == docs_for(d, "all")
        check("rag_documents.jsonl matches documents rebuilt from tables", fresh,
              "" if fresh else "(stale: run `python -m app.kb.kb_tools build`)")
    cov = coverage(d)
    print("\nClinical verification coverage")
    for t in FACT_TYPES:
        v = cov[t]
        print(f"  {t:<13} total {v['total']:>4} | approved {v['approved']:>4} | edited {v['edited']:>3} | "
              f"rejected {v['rejected']:>3} | pending {v['pending']:>4}")
    o = cov["_overall"]
    full = o["verified"] == o["total"]
    print(f"  OVERALL       {o['verified']}/{o['total']} facts verified ({o['verified_pct']}%)")
    print("  STATUS: " + ("FULLY VERIFIED" if full else "NOT FULLY VERIFIED. Use --mode verified to serve only signed-off facts."))
    rep = {"data_hash": data_hash(d), "coverage": cov, "fully_verified": full, "integrity_ok": ok}
    with open(d / "verification_report.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rep, indent=2))
    print(f"  data version hash: {rep['data_hash']}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("export-review"); a.add_argument("--out", default=str(DEFAULT_REVIEW))
    a.add_argument("--force", action="store_true", help="overwrite an existing review sheet")
    b = sub.add_parser("apply-review"); b.add_argument("sheet")
    c = sub.add_parser("build"); c.add_argument("--mode", choices=["all", "verified"], default="all")
    c.add_argument("--out", default=None)
    sub.add_parser("audit")
    args = ap.parse_args()
    d = Path(args.data_dir)
    if args.cmd == "export-review":
        export_review(d, args.out, force=args.force)
    elif args.cmd == "apply-review":
        apply_review(d, args.sheet)
    elif args.cmd == "build":
        docs = docs_for(d, args.mode)
        out = args.out or (d / "rag_documents.jsonl" if args.mode == "all" else d / "rag_documents_verified.jsonl")
        write_jsonl(docs, out)
        print(f"[build] {len(docs)} documents ({args.mode}) -> {out}")
    else:
        sys.exit(0 if audit(d) else 1)


if __name__ == "__main__":
    main()
