"""Ask an open LLM, for every condition mentioned in every note:
"Does the patient currently have <condition>?"  and record P(Yes).

P(Yes) is read directly from the model's next-token probabilities over the
answers "Yes" and "No", so every answer comes with a confidence score.

Run:  python src/score.py Qwen/Qwen2.5-0.5B-Instruct [batch] [dtype] [v1|v2]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = {
    # v1: ambiguous. "currently" conflicts with notes like "History of MI".
    "v1": (
        "Clinical note:\n{note}\n\n"
        "Question: Based only on this note, does the patient currently have {condition}? "
        "Answer Yes or No."
    ),
    # v2: states exactly what counts, matching the labels.
    "v2": (
        "Clinical note:\n{note}\n\n"
        "Question: Based only on this note, does this patient have a confirmed diagnosis of "
        "{condition}, either now or in their past medical history? Answer No if the condition "
        "is denied or ruled out, belongs to a family member, or is only suspected or "
        "being ruled out. Answer Yes or No."
    ),
}


def main(model_name: str, batch_size: int = 8, dtype: str = "float32", prompt: str = "v2"):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=getattr(torch, dtype))
    model.eval()
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]

    notes = [json.loads(l) for l in (ROOT / "data" / "notes.jsonl").read_text().splitlines()]
    items = [(n["id"], m) for n in notes for m in n["mentions"]]
    texts = {n["id"]: n["text"] for n in notes}
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": "You are a careful clinical documentation assistant."},
             {"role": "user", "content": PROMPTS[prompt].format(note=texts[i], condition=m["condition"])}],
            tokenize=False, add_generation_prompt=True)
        for i, m in items
    ]

    out, t0 = [], time.time()
    for b in range(0, len(prompts), batch_size):
        enc = tok(prompts[b:b + batch_size], return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :]
        logits = logits.float()
        two = torch.stack([logits[:, yes_id], logits[:, no_id]], dim=1).softmax(dim=1)
        for (nid, m), p in zip(items[b:b + batch_size], two[:, 0].tolist()):
            out.append({"note_id": nid, **m, "p_yes": p})
        if b % (batch_size * 25) == 0:
            print(f"{b + batch_size}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)

    dest = ROOT / "results" / prompt / f"scores_{model_name.split('/')[-1]}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(json.dumps(r) for r in out) + "\n")
    print(f"saved {len(out)} scores to {dest} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], batch_size=int(sys.argv[2]) if len(sys.argv) > 2 else 8,
         dtype=sys.argv[3] if len(sys.argv) > 3 else "float32",
         prompt=sys.argv[4] if len(sys.argv) > 4 else "v2")
