#!/usr/bin/env python3
"""
Clean, validate and restructure the 6 disease/symptom CSV files into a
consistent knowledge base for ML training and RAG.

Usage:  python clean_pipeline.py [--input DIR] [--output DIR]

Inputs  : Training.csv, Testing.csv, dataset__1_.csv, Symptom_severity.csv,
          symptom_Description.csv, symptom_precaution.csv
Outputs : diseases.csv, symptoms.csv, disease_symptoms.csv, precautions.csv,
          cases.csv, ml_dataset.csv, rag_documents.jsonl

Every step ends in an assertion, so the script fails loudly if the data
(or a future edit to this script) breaks an invariant.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ROOT = Path(__file__).resolve().parents[1]
ap.add_argument("--input", default=str(ROOT / "data" / "raw"))
ap.add_argument("--output", default=str(ROOT / "data" / "processed"))
args = ap.parse_args()
IN, OUT = Path(args.input), Path(args.output)
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Name normalisation rules
# ----------------------------------------------------------------------------
def squeeze_key(s: str) -> str:
    """Whitespace/underscore/case-insensitive key used only for matching."""
    return re.sub(r"[\s_]+", "", s.strip().lower())

# Symptom typos / formatting defects -> canonical snake_case name
SYMPTOM_FIXES = {
    "spottingurination": "spotting_urination",        # 'spotting_ urination'
    "foulsmellofurine": "foul_smell_of_urine",        # 'foul_smell_of urine' / 'foul_smell_ofurine'
    "dischromicpatches": "dyschromic_patches",        # 'dischromic _patches'
    "coldhandsandfeets": "cold_hands_and_feet",
    "swollenextremeties": "swollen_extremities",
    "scurring": "scarring",
    "toxiclook(typhos)": "toxic_look_typhos",         # parentheses removed
}
SYMPTOM_RE = re.compile(r"^[a-z]+(_[a-z]+)*$")

def clean_symptom(raw: str) -> str:
    k = squeeze_key(raw)
    if k in SYMPTOM_FIXES:
        return SYMPTOM_FIXES[k]
    if re.search(r"\s", raw.strip()):
        raise ValueError(f"Unmapped symptom with whitespace: {raw!r}")
    return raw.strip().lower()

DISPLAY_OVERRIDES = {"pus_filled_pimples": "pus-filled pimples", "toxic_look_typhos": "toxic look (typhos)"}

# Symptoms that are risk factors / history, not clinical symptoms (analyst judgement)
RISK_FACTORS = {
    "extra_marital_contacts", "history_of_alcohol_consumption", "family_history",
    "receiving_blood_transfusion", "receiving_unsterile_injections",
}

# Disease names: every spelling variant found across the 6 files -> canonical
DISEASE_FIXES = {
    "fungal infection": "Fungal infection", "allergy": "Allergy", "gerd": "GERD",
    "chronic cholestasis": "Chronic cholestasis", "drug reaction": "Drug reaction",
    "peptic ulcer diseae": "Peptic ulcer disease", "aids": "AIDS", "diabetes": "Diabetes",
    "gastroenteritis": "Gastroenteritis", "bronchial asthma": "Bronchial asthma",
    "hypertension": "Hypertension", "migraine": "Migraine",
    "cervical spondylosis": "Cervical spondylosis",
    "paralysis (brain hemorrhage)": "Paralysis (brain hemorrhage)",
    "jaundice": "Jaundice", "malaria": "Malaria", "chicken pox": "Chickenpox",
    "dengue": "Dengue", "typhoid": "Typhoid", "hepatitis a": "Hepatitis A",
    "hepatitis b": "Hepatitis B", "hepatitis c": "Hepatitis C", "hepatitis d": "Hepatitis D",
    "hepatitis e": "Hepatitis E", "alcoholic hepatitis": "Alcoholic hepatitis",
    "tuberculosis": "Tuberculosis", "common cold": "Common cold", "pneumonia": "Pneumonia",
    "dimorphic hemmorhoids(piles)": "Dimorphic hemorrhoids (piles)",
    "dimorphic hemorrhoids(piles)": "Dimorphic hemorrhoids (piles)",
    "heart attack": "Heart attack", "varicose veins": "Varicose veins",
    "hypothyroidism": "Hypothyroidism", "hyperthyroidism": "Hyperthyroidism",
    "hypoglycemia": "Hypoglycemia", "osteoarthristis": "Osteoarthritis",
    "arthritis": "Arthritis",
    "(vertigo) paroymsal positional vertigo": "Benign paroxysmal positional vertigo (BPPV)",
    "acne": "Acne", "urinary tract infection": "Urinary tract infection",
    "psoriasis": "Psoriasis", "impetigo": "Impetigo",
}

def clean_disease(raw: str) -> str:
    k = re.sub(r"\s+", " ", raw.strip()).lower()
    if k not in DISEASE_FIXES:
        raise ValueError(f"Unmapped disease name: {raw!r}")
    return DISEASE_FIXES[k]

# Aliases are taken only from the dataset itself (original spellings + names
# that appear inside the description texts).
EXTRA_ALIASES = {
    "Hypertension": ["High blood pressure", "HTN"],
    "Dengue": ["Dengue fever", "Breakbone fever"],
    "Dimorphic hemorrhoids (piles)": ["Hemorrhoids", "Haemorrhoids", "Piles"],
    "GERD": ["Gastroesophageal reflux disease"],
    "Tuberculosis": ["TB"],
    "Urinary tract infection": ["UTI"],
    "AIDS": ["Acquired immunodeficiency syndrome"],
    "Hypothyroidism": ["Underactive thyroid", "Low thyroid"],
    "Hyperthyroidism": ["Overactive thyroid"],
    "Drug reaction": ["Adverse drug reaction", "ADR"],
    "Benign paroxysmal positional vertigo (BPPV)": ["BPPV", "Vertigo"],
    "Chickenpox": ["Chicken pox"],
    "Peptic ulcer disease": ["PUD"],
    "Paralysis (brain hemorrhage)": ["Intracerebral hemorrhage", "ICH"],
}

# ----------------------------------------------------------------------------
# 2. Load raw files (csv module: pandas would silently rename the duplicate header)
# ----------------------------------------------------------------------------
def read_rows(name):
    with open(IN / name, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.reader(f) if any(c.strip() for c in r)]  # drop blank lines

train_raw, test_raw = read_rows("Training.csv"), read_rows("Testing.csv")
hdr = train_raw[0]
assert test_raw[0] == hdr, "Training/Testing headers differ"
sym_hdr = hdr[:-1]

def to_matrix(rows):
    X = [[int(v) for v in r[:-1]] for r in rows[1:]]
    y = [r[-1] for r in rows[1:]]
    assert all(v in (0, 1) for row in X for v in row), "non-binary value"
    return X, y

Xtr, ytr = to_matrix(train_raw)
Xte, yte = to_matrix(test_raw)

# ---- duplicate / ghost columns -------------------------------------------------
clean_hdr = [clean_symptom(h) for h in sym_hdr]
dup_names = [n for n, c in Counter(clean_hdr).items() if c > 1]
drop_idx = set()
for n in dup_names:
    idxs = [i for i, h in enumerate(clean_hdr) if h == n]
    live = [i for i in idxs if any(row[i] for row in Xtr)]
    assert len(live) == 1, f"cannot resolve duplicate column {n}: live={live}"
    drop_idx |= set(idxs) - set(live)
    print(f"[columns] duplicate '{n}' at {idxs}: keeping index {live[0]}, dropping all-zero {sorted(set(idxs)-set(live))}")
for i, h in enumerate(clean_hdr):  # any other all-zero column is a data defect too
    if i not in drop_idx:
        assert any(row[i] for row in Xtr), f"all-zero column {h}"
keep_idx = [i for i in range(len(sym_hdr)) if i not in drop_idx]
symptom_names = [clean_hdr[i] for i in keep_idx]
assert len(set(symptom_names)) == len(symptom_names) == 131
assert all(SYMPTOM_RE.match(s) for s in symptom_names), "bad symptom name"

# ---- severity -------------------------------------------------------------------
sev_rows = read_rows("Symptom_severity.csv")
assert len(sev_rows) == len(sym_hdr)
assert [clean_symptom(r[0]) for r in sev_rows] == clean_hdr, "severity order != training column order"
severity = {clean_hdr[i]: int(sev_rows[i][1]) for i in keep_idx}   # positional alignment
assert all(1 <= w <= 7 for w in severity.values())

# ----------------------------------------------------------------------------
# 3. Diseases, cases (de-duplicated), cross-file consistency
# ----------------------------------------------------------------------------
def rows_to_cases(X, y):
    out = []
    for xr, d in zip(X, y):
        syms = frozenset(symptom_names[j] for j, i in enumerate(keep_idx) if xr[i] == 1)
        out.append((clean_disease(d), syms))
    return out

train_cases = rows_to_cases(Xtr, ytr)
test_cases = rows_to_cases(Xte, yte)

# long-format file: first line is blank, then Disease, sym1, sym2, ...
ds_rows = [r for r in read_rows("dataset__1_.csv") if any(c.strip() for c in r)]
ds_cases = [(clean_disease(r[0]), frozenset(clean_symptom(s) for s in r[1:] if s.strip())) for r in ds_rows]

assert Counter(train_cases) == Counter(ds_cases), "dataset__1_.csv disagrees with Training.csv after cleaning"
print("[consistency] dataset__1_.csv == Training.csv (as multisets, after cleaning):", len(ds_cases), "rows")

disease_names = sorted({d for d, _ in train_cases}, key=str.lower)
assert len(disease_names) == 41
did = {n: f"D{i:03d}" for i, n in enumerate(disease_names, 1)}
sid = {n: f"S{i:03d}" for i, n in enumerate(symptom_names, 1)}

# conflicts: one symptom set -> two diseases
by_set = defaultdict(set)
for d, s in set(train_cases):
    by_set[s].add(d)
assert all(len(v) == 1 for v in by_set.values()), "identical symptom sets map to different diseases"

raw_count = Counter(train_cases)
test_set = set(test_cases)
assert test_set <= set(raw_count), "unexpected: test row not in train"   # documents leakage
first_seen, seen = [], set()
for c in train_cases:
    if c not in seen:
        seen.add(c); first_seen.append(c)
first_seen.sort(key=lambda c: did[c[0]])  # stable: keeps first-appearance order within disease
cases = []
for n, (d, s) in enumerate(first_seen, 1):
    ordered = [x for x in symptom_names if x in s]
    cases.append({
        "case_id": f"C{n:03d}", "disease_id": did[d], "disease": d,
        "symptoms": "|".join(ordered), "n_symptoms": len(ordered),
        "total_severity": sum(severity[x] for x in ordered),
        "original_duplicate_rows": raw_count[(d, s)],
        "in_original_test_set": int((d, s) in test_set),
    })
assert len(cases) == 304 and len({c["case_id"] for c in cases}) == 304

# ----------------------------------------------------------------------------
# 4. Descriptions
# ----------------------------------------------------------------------------
HEMORRHOID_REWRITE = (
    "Hemorrhoids, also spelled haemorrhoids and commonly called piles, are vascular "
    "structures in the anal canal. When they become swollen or inflamed they cause "
    "symptoms; the condition is also known as hemorrhoidal disease."
)
DESC_REPLACEMENTS = [
    ("body.They", "body. They"),
    ("vertigo \u2014 the sudden", "vertigo: the sudden"),
    ("conditions \u2014 many rare \u2014 can", "conditions, many of them rare, can"),
    ("and a rash. \u2014 called also breakbone fever, dengue fever.",
     "and a rash. Also called breakbone fever or dengue fever."),
]

def clean_description(disease, text):
    t = text
    if disease == "Dimorphic hemorrhoids (piles)":
        return HEMORRHOID_REWRITE, "rewritten_truncated_source"
    for a, b in DESC_REPLACEMENTS:
        t = t.replace(a, b)
    t = re.sub(r"\s+([,.;:])", r"\1", t)      # 'nausea , and' -> 'nausea, and'
    t = re.sub(r"\s+", " ", t).strip()
    t = t[0].upper() + t[1:]
    if not t.endswith((".", "!", "?")):
        t += "."
    status = "original" if t == text else "normalized"
    return t, status

desc_raw = {clean_disease(r[0]): r[1] for r in read_rows("symptom_Description.csv")}
assert set(desc_raw) == set(disease_names)
desc = {d: clean_description(d, t) for d, t in desc_raw.items()}
assert all(all(ord(c) < 128 for c in t) for t, _ in desc.values()), "non-ASCII left in descriptions"

# ----------------------------------------------------------------------------
# 5. Precautions
# ----------------------------------------------------------------------------
PREC_FIXES = {
    "wash hands through": "wash hands thoroughly",
    "avoid non veg food": "avoid non-vegetarian food",
    "keep mosquitos out": "keep mosquitoes out",
    "keep mosquitos away": "keep mosquitoes away",
    "chew or swallow asprin": "chew or swallow aspirin",
    "consume alovera juice": "consume aloe vera juice",
    "use oinments": "use ointments",
    "dont stand still for long": "don't stand still for long",
    "avoid abrupt head movment": "avoid abrupt head movement",
    "eat high calorie vegitables": "eat high calorie vegetables",
    "antiboitic therapy": "antibiotic therapy",
    "use poloroid glasses in sun": "use polarized glasses in sun",
    "switch to loose cloothing": "switch to loose clothing",
    "eat fruits and high fiberous food": "eat fruits and high-fiber food",
    "take otc pain reliver": "take OTC pain reliever",
    "use detol or neem in bathing water": "use Dettol or neem in bathing water",
    "wear ppe if possible": "wear PPE if possible",
    "check in pulse": "check pulse",
    "take vapour": "inhale steam (vapour)",
    "drink vitamin c rich drinks": "drink vitamin C-rich drinks",
    "increase vitamin c intake": "increase vitamin C intake",
    "bath twice": "bathe twice",
}

def clean_precaution(p):
    k = re.sub(r"\s+", " ", p.strip()).lower()
    out = PREC_FIXES.get(k, k)
    return out[0].upper() + out[1:]

# Heuristic review flags: NOT a clinical validation, just items a clinician should check.
REVIEW = {
    ("Psoriasis", "Wash hands with warm soapy water"): "off_topic_first_aid",
    ("Psoriasis", "Stop bleeding using pressure"): "off_topic_first_aid",
    ("Hyperthyroidism", "Use lemon balm"): "unverified_remedy",
    ("Hyperthyroidism", "Take radioactive iodine treatment"): "prescription_treatment_as_self_care",
    ("Impetigo", "Use antibiotics"): "prescription_treatment_as_self_care",
    ("Typhoid", "Antibiotic therapy"): "prescription_treatment_as_self_care",
    ("Chickenpox", "Use neem in bathing"): "unverified_remedy",
    ("Chickenpox", "Consume neem leaves"): "unverified_remedy",
    ("Fungal infection", "Use Dettol or neem in bathing water"): "unverified_remedy",
    ("Dengue", "Drink papaya leaf juice"): "unverified_remedy",
    ("Malaria", "Avoid oily food"): "unverified_remedy",
    ("Malaria", "Avoid non-vegetarian food"): "unverified_remedy",
    ("Dimorphic hemorrhoids (piles)", "Consume witch hazel"): "possible_safety_issue_topical_product",
    ("Jaundice", "Consume milk thistle"): "unverified_remedy",
    ("Heart attack", "Chew or swallow aspirin"): "safety_critical_verify_contraindications",
    ("Osteoarthritis", "Acetaminophen"): "drug_mention_no_dosing",
    ("Cervical spondylosis", "Take OTC pain reliever"): "drug_mention_no_dosing",
}
prec_rows = []
for r in read_rows("symptom_precaution.csv"):
    d = clean_disease(r[0])
    items = [clean_precaution(p) for p in r[1:] if p.strip()]      # drops blanks -> no gaps
    assert len(items) == len(set(items)), f"duplicate precaution in {d}"
    for order, p in enumerate(items, 1):
        reason = REVIEW.get((d, p))
        if reason is None and p == "Medication":
            reason = "vague_unspecified_medication"
        prec_rows.append({"disease_id": did[d], "disease": d, "precaution_order": order,
                          "precaution": p, "review_flag": int(reason is not None),
                          "review_reason": reason or ""})
assert {p["disease"] for p in prec_rows} == set(disease_names)
used = {(p["disease"], p["precaution"]) for p in prec_rows}
assert all(k in used for k in REVIEW), "a REVIEW key does not match any precaution"

# ----------------------------------------------------------------------------
# 6. Relational tables
# ----------------------------------------------------------------------------
orig_disease_names = defaultdict(set)
for raw in ytr + yte:
    orig_disease_names[clean_disease(raw)].add(raw)
for r in read_rows("symptom_Description.csv") + read_rows("symptom_precaution.csv"):
    orig_disease_names[clean_disease(r[0])].add(r[0])

case_df = pd.DataFrame(cases)
edge = defaultdict(lambda: [0, 0])   # (disease, symptom) -> [n_cases_with, n_cases]
n_cases_by_disease = case_df.groupby("disease").size().to_dict()
for c in cases:
    for s in c["symptoms"].split("|"):
        edge[(c["disease"], s)][0] += 1
edges = []
for (d, s), (k, _) in edge.items():
    n = n_cases_by_disease[d]
    edges.append({"disease_id": did[d], "disease": d, "symptom_id": sid[s], "symptom": s,
                  "severity_weight": severity[s], "n_cases_with_symptom": k, "n_cases": n,
                  "support_ratio": round(k / n, 3), "always_present": int(k == n)})
edges_df = pd.DataFrame(edges).sort_values(
    ["disease_id", "support_ratio", "severity_weight", "symptom"], ascending=[True, False, False, True]
).reset_index(drop=True)

diseases_df = pd.DataFrame([{
    "disease_id": did[d], "disease": d,
    "aliases": "|".join(EXTRA_ALIASES.get(d, [])),
    "original_names": "|".join(sorted({x.strip() for x in orig_disease_names[d] if x.strip() != d},
                                      key=str.lower)),
    "description": desc[d][0], "description_status": desc[d][1],
    "n_unique_cases": n_cases_by_disease[d],
    "n_symptoms": int((edges_df.disease == d).sum()),
    "n_precautions": sum(1 for p in prec_rows if p["disease"] == d),
} for d in disease_names])

n_dis_per_symptom = edges_df.groupby("symptom").disease.nunique().to_dict()
orig_sym_names = {clean_hdr[i]: sym_hdr[i] for i in keep_idx}
symptoms_df = pd.DataFrame([{
    "symptom_id": sid[s], "symptom": s, "display_name": DISPLAY_OVERRIDES.get(s, s.replace("_", " ")),
    "feature_type": "risk_factor_or_history" if s in RISK_FACTORS else "symptom",
    "severity_weight": severity[s], "n_diseases": n_dis_per_symptom[s],
    "original_column_name": orig_sym_names[s],
} for s in symptom_names])
assert set(symptoms_df.symptom) == set(edges_df.symptom), "symptom with no disease"
precautions_df = pd.DataFrame(prec_rows)

# ML matrix: one row per unique case; original Testing rows become the test split
ml_rows = []
for c in cases:
    have = set(c["symptoms"].split("|"))
    row = {"case_id": c["case_id"], "split": "test" if c["in_original_test_set"] else "train",
           "disease_id": c["disease_id"], "disease": c["disease"]}
    row.update({s: int(s in have) for s in symptom_names})
    ml_rows.append(row)
ml_df = pd.DataFrame(ml_rows)
assert (ml_df[symptom_names].sum(axis=1).values == case_df.n_symptoms.values).all()
assert ml_df[ml_df.split == "test"].disease.nunique() == 41 and (ml_df.split == "test").sum() == 41

# ----------------------------------------------------------------------------
# 7. RAG documents (self-contained chunks; the condition name is in every chunk)
# ----------------------------------------------------------------------------
disp = lambda s: DISPLAY_OVERRIDES.get(s, s.replace("_", " "))
docs = []
for d in disease_names:
    row = diseases_df[diseases_df.disease == d].iloc[0]
    e = edges_df[edges_df.disease == d]
    sym_e = e[e.symptom.map(lambda s: s not in RISK_FACTORS)]
    rf_e = e[e.symptom.map(lambda s: s in RISK_FACTORS)]
    aliases = [a for a in str(row.aliases).split("|") if a and a != "nan"]

    text = f"Condition: {d}\n"
    if aliases:
        text += f"Also known as: {', '.join(aliases)}\n"
    text += f"Description: {row.description}"
    docs.append({"id": f"disease_overview::{row.disease_id}", "text": text,
                 "metadata": {"doc_type": "disease_overview", "disease_id": row.disease_id,
                              "disease": d, "aliases": aliases}})

    fmt = lambda df: ", ".join(f"{disp(r.symptom)} (severity {r.severity_weight})" for r in df.itertuples())
    text = (f"Condition: {d}\nSymptoms and signs associated with {d} in this dataset, "
            f"most consistently reported first: {fmt(sym_e)}.")
    if len(rf_e):
        text += f"\nRisk factors or history associated with {d}: {fmt(rf_e)}."
    text += "\nSeverity scale: 1 (lowest) to 7 (highest)."
    docs.append({"id": f"disease_symptoms::{row.disease_id}", "text": text,
                 "metadata": {"doc_type": "disease_symptoms", "disease_id": row.disease_id,
                              "disease": d, "symptoms": list(e.symptom),
                              "n_symptoms": len(e)}})

    p = precautions_df[precautions_df.disease == d]
    text = f"Condition: {d}\nPrecautions and self-care suggestions for {d}:\n" + \
           "\n".join(f"{r.precaution_order}. {r.precaution}" for r in p.itertuples())
    docs.append({"id": f"disease_precautions::{row.disease_id}", "text": text,
                 "metadata": {"doc_type": "disease_precautions", "disease_id": row.disease_id,
                              "disease": d, "needs_clinical_review": bool(p.review_flag.any())}})

for s in symptom_names:
    e = edges_df[edges_df.symptom == s].sort_values(["support_ratio", "disease"], ascending=[False, True])
    kind = "risk factor or history" if s in RISK_FACTORS else "symptom"
    text = (f"Symptom: {disp(s)}\nType: {kind}\nSeverity weight: {severity[s]} (scale 1 to 7)\n"
            f"Conditions in this dataset that list {disp(s)}: {', '.join(e.disease)} "
            f"({len(e)} condition{'s' if len(e) != 1 else ''}).")
    docs.append({"id": f"symptom::{sid[s]}", "text": text,
                 "metadata": {"doc_type": "symptom", "symptom_id": sid[s], "symptom": s,
                              "severity_weight": severity[s], "feature_type": kind,
                              "disease_ids": list(e.disease_id)}})
assert len(docs) == 41 * 3 + 131 and len({d["id"] for d in docs}) == len(docs)

# ----------------------------------------------------------------------------
# 8. Round-trip proof + write
# ----------------------------------------------------------------------------
rebuilt = Counter()
for c in cases:
    rebuilt[(c["disease"], frozenset(c["symptoms"].split("|")))] += c["original_duplicate_rows"]
assert rebuilt == Counter(train_cases), "cleaned cases do not reproduce original Training.csv"
print("[round-trip] cleaned tables re-expand to exactly the original 4,920 Training rows")

for name, df in [("diseases", diseases_df), ("symptoms", symptoms_df), ("disease_symptoms", edges_df),
                 ("precautions", precautions_df), ("cases", case_df), ("ml_dataset", ml_df)]:
    assert not df.isna().any().any(), f"nulls in {name}"
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"[write] {name}.csv  {df.shape}")
with open(OUT / "rag_documents.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for d in docs:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
print(f"[write] rag_documents.jsonl  {len(docs)} documents")

# ---- stats used in the written report --------------------------------------
print("\n=== STATS ===")
print("raw train rows:", len(train_cases), "| unique:", len(set(train_cases)))
print("test rows in train:", sum(c in set(train_cases) for c in test_cases), "/", len(test_cases))
print("descriptions by status:", Counter(v[1] for v in desc.values()))
print("precautions:", len(precautions_df), "| flagged:", int(precautions_df.review_flag.sum()),
      "| diseases with a flagged item:", precautions_df[precautions_df.review_flag == 1].disease.nunique())
print("review reasons:", Counter(precautions_df[precautions_df.review_flag == 1].review_reason))
print("symptom feature types:", Counter(symptoms_df.feature_type))
print("disease-symptom edges:", len(edges_df), "| always_present:", int(edges_df.always_present.sum()))
print("n_symptoms per disease min/max:", diseases_df.n_symptoms.min(), diseases_df.n_symptoms.max())
print("split:", Counter(ml_df.split))
print("diseases w/ <=4 symptoms:", int((diseases_df.n_symptoms <= 4).sum()))
t = edges_df[(edges_df.disease == "Typhoid") & (edges_df.symptom == "diarrhoea")]
print("Typhoid lists diarrhoea:", len(t) > 0)
print("Hypertension symptoms:", list(edges_df[edges_df.disease == "Hypertension"].symptom))
print("ALL CHECKS PASSED")
