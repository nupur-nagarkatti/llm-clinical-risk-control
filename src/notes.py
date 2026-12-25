"""Synthetic clinical notes with known ground truth.

Every note mentions several conditions, each in one clinical context:

  present   - the patient has it             "History of HTN, on lisinopril."
  negated   - explicitly absent              "CT angiogram negative for PE."
  family    - a relative has it, not the patient   "Mother had an MI at 62."
  possible  - suspected, not confirmed       "Rule out sepsis; cultures pending."

Only `present` conditions belong in the patient's problem list. The other three
are the classic traps for clinical NLP: copying them into the record is a
clinically meaningful error (a false diagnosis).

Because notes are generated, the ground truth is exact, and the data can be
shared freely. Real notes (e.g. MIMIC) need a data use agreement.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

# canonical name -> surface forms a clinician might write
CONDITIONS = {
    "hypertension": ["hypertension", "HTN", "high blood pressure"],
    "type 2 diabetes": ["type 2 diabetes", "T2DM", "DM2"],
    "myocardial infarction": ["myocardial infarction", "MI", "heart attack"],
    "heart failure": ["heart failure", "CHF", "HFrEF"],
    "atrial fibrillation": ["atrial fibrillation", "AFib", "AF"],
    "COPD": ["COPD", "chronic obstructive pulmonary disease", "emphysema"],
    "asthma": ["asthma", "reactive airway disease"],
    "pneumonia": ["pneumonia", "CAP", "community-acquired pneumonia"],
    "pulmonary embolism": ["pulmonary embolism", "PE"],
    "deep vein thrombosis": ["deep vein thrombosis", "DVT"],
    "chronic kidney disease": ["chronic kidney disease", "CKD"],
    "urinary tract infection": ["urinary tract infection", "UTI"],
    "sepsis": ["sepsis", "septic shock"],
    "stroke": ["stroke", "CVA", "cerebrovascular accident"],
    "hypothyroidism": ["hypothyroidism", "underactive thyroid"],
    "depression": ["depression", "major depressive disorder", "MDD"],
    "anemia": ["anemia", "low hemoglobin"],
    "cirrhosis": ["cirrhosis", "liver cirrhosis"],
    "breast cancer": ["breast cancer", "breast carcinoma"],
    "GERD": ["GERD", "acid reflux", "gastroesophageal reflux disease"],
}

TEMPLATES = {
    "present": [
        "History of {c}.",
        "Known {c}, on treatment.",
        "Past medical history significant for {c}.",
        "Patient has {c}, followed by primary care.",
        "Assessment: {c}, stable.",
        "Diagnosed with {c} last year.",
    ],
    "negated": [
        "No history of {c}.",
        "Denies {c}.",
        "Workup negative for {c}.",
        "{C} was ruled out.",
        "No evidence of {c} on imaging.",
        "Patient has never had {c}.",
    ],
    "family": [
        "Mother had {c}.",
        "Family history of {c} in her father.",
        "Brother was diagnosed with {c} at age 50.",
        "FHx: sister with {c}.",
    ],
    "possible": [
        "Rule out {c}.",
        "Concern for {c}; awaiting test results.",
        "Cannot exclude {c}.",
        "Possible {c}, will reassess.",
        "Differential includes {c}.",
    ],
}

OPENERS = [
    "{age}-year-old woman presenting with shortness of breath.",
    "{age}-year-old man presenting with chest pain.",
    "{age}-year-old woman seen for routine follow-up.",
    "{age}-year-old man admitted with fever and fatigue.",
    "{age}-year-old woman presenting with leg swelling.",
]

CONTEXT_WEIGHTS = {"present": 0.4, "negated": 0.25, "family": 0.15, "possible": 0.2}


def make_note(rng: random.Random) -> dict:
    k = rng.randint(3, 6)
    names = rng.sample(list(CONDITIONS), k)
    contexts = rng.choices(list(CONTEXT_WEIGHTS), weights=list(CONTEXT_WEIGHTS.values()), k=k)
    sentences, mentions = [rng.choice(OPENERS).format(age=rng.randint(28, 89))], []
    for name, ctx in zip(names, contexts):
        surface = rng.choice(CONDITIONS[name])
        t = rng.choice(TEMPLATES[ctx])
        sentences.append(t.format(c=surface, C=surface[0].upper() + surface[1:]))
        mentions.append({"condition": name, "surface": surface, "context": ctx})
    opener, rest = sentences[0], sentences[1:]
    rng.shuffle(rest)
    return {"text": " ".join([opener] + rest), "mentions": mentions}


def generate(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    notes = [make_note(rng) for _ in range(n)]
    for i, note in enumerate(notes):
        note["id"] = i
    return notes


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "notes.jsonl"
    out.parent.mkdir(exist_ok=True)
    notes = generate(300)
    out.write_text("\n".join(json.dumps(n) for n in notes) + "\n")
    print(f"wrote {len(notes)} notes to {out}")
    print("\nexample:\n", notes[0]["text"])
    for m in notes[0]["mentions"]:
        print("  ", m)
