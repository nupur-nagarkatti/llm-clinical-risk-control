# Can you trust an LLM to build a patient's problem list?

**Calibration and conformal risk control for LLM clinical information extraction**

A clinical note says *"No history of MI. Mother had breast cancer. Rule out PE."*
The patient has none of those three conditions. An LLM that copies them into the
problem list creates **false diagnoses**: wrong billing codes, wrong risk scores,
and wrong decisions downstream.

This project asks three open LLMs (Qwen2.5 0.5B, 1.5B and 3B, running locally on
a CPU) whether a patient has each condition mentioned in 300 clinical notes. It
then measures how often they fall for the three classic traps, **negation, family
history and uncertainty**. Finally, it uses **conformal risk control** to choose
a decision threshold with a *mathematical guarantee* on the false-diagnosis rate.

## Main results

| | Qwen2.5-0.5B | Qwen2.5-1.5B | Qwen2.5-3B |
|---|---|---|---|
| AUROC (present vs. trap) | 0.635 | 0.864 | **0.962** |
| Recall at the naive 0.5 threshold | 0.0% | 0.6% | 44.6% |
| Calibration error (ECE), raw | 0.347 | 0.390 | 0.229 |
| ECE after temperature scaling | 0.042 | 0.059 | **0.026** |
| **Recall at a guaranteed ≤5% false-diagnosis rate** | 5.8% | 45.7% | **91.8%** |
| Observed false-diagnosis rate on held-out notes (target 5%) | 3.3% | 4.1% | 4.3% |

*Precise prompt (v2), 500 random 50/50 calibration/test splits of the notes. Full output: [`results/results.txt`](results/results.txt).*

**Five findings**

1. **The guarantee works.** For every model and every target α, the false-diagnosis
   rate on unseen notes stays at or below α. This holds even for the 0.5B model,
   which is barely better than chance. Conformal risk control doesn't need a good
   model to be *safe*. It needs a good model to be *useful*.
2. **A better model buys recall, not safety.** At the same guaranteed 5% risk,
   the 3B model keeps 92% of true diagnoses, while the 0.5B model keeps 6%.
3. **Raw LLM probabilities are badly calibrated.** All three models are strongly
   *underconfident* about "Yes". At the default 0.5 cut-off, the 1.5B model finds
   0.6% of real diagnoses. A two-parameter refit of the log-odds (temperature plus a bias term) brings calibration error
   from 0.23–0.39 down to 0.03–0.06. Never use an LLM's raw probability as a
   threshold.
4. **The question wording changes the model ranking.** The first prompt asked
   *"does the patient **currently** have X?"*. The 3B model read "History of MI" as
   *not current* and said No (median P(Yes) ≈ 0 for that template), so the larger
   model scored *worse* than the 1.5B model (AUROC 0.856 vs 0.906). A prompt that
   defines exactly what counts flips the ranking (0.962 vs 0.864). Evaluation
   results are a property of the model **and** the question.
5. **Family history is the hardest trap.** Even at the guaranteed threshold,
   the remaining false diagnoses come mostly from relatives' conditions
   (24.9% of family-history mentions for the 3B model, against 2.3% for
   "rule out" mentions).

![risk control](figures/risk_control.png)

![score distributions](figures/score_distributions.png)

## The math

### Getting a probability out of an LLM
For each (note, condition) pair, the model reads the note and the question, and
we take its next-token logits for `Yes` and `No`:

$$\hat p = \frac{e^{z_\text{Yes}}}{e^{z_\text{Yes}} + e^{z_\text{No}}}$$

No sampling and no text parsing. Each answer is one forward pass with a
confidence score.

### Calibration and temperature scaling
A model is calibrated if, among all answers given with confidence $p$, a
fraction $p$ are correct. The expected calibration error (ECE) bins predictions
and averages $|\text{accuracy} - \text{confidence}|$ weighted by bin size.
Temperature scaling refits the log-odds with two parameters,
$\tilde p = \sigma\big(\operatorname{logit}(\hat p)/T + b\big)$, by minimising
the negative log-likelihood on half the notes. It's then evaluated on the other half.

### Conformal risk control
Say "present" when $\hat p \ge \lambda$. For note $i$, define the loss

$$L_i(\lambda) = \frac{\#\{\text{trap mentions in note } i \text{ with } \hat p \ge \lambda\}}{\#\{\text{trap mentions in note } i\}} \in [0, 1]$$

This is the share of things that are *not* the patient's diagnoses that the model
wrongly puts in the problem list. $L_i$ only goes down as $\lambda$ goes up.
Given $n$ calibration notes, choose

$$\hat\lambda = \inf\Big\{\lambda : \frac{n}{n+1}\,\hat R_n(\lambda) + \frac{1}{n+1} \le \alpha\Big\}, \qquad \hat R_n(\lambda) = \frac1n\sum_{i=1}^n L_i(\lambda).$$

If the notes are exchangeable, then for a new note

$$\mathbb E\big[L_{n+1}(\hat\lambda)\big] \le \alpha.$$

This guarantee is distribution-free and holds in finite samples (Angelopoulos,
Bates, Fisch, Lei & Schuster, *Conformal Risk Control*, 2022). It needs no
assumption about the model, and no assumption that the LLM's probabilities mean
anything. The $+1/(n+1)$ term is the price of not knowing the test note in advance.
Split conformal prediction is the special case where the loss is the 0/1
miscoverage.

## The data

Real clinical notes (MIMIC) require a data use agreement and can't be shared in a
public repo. Instead, [`src/notes.py`](src/notes.py) generates 300 notes with
**exact ground truth**. There are 20 common conditions, each with clinical
abbreviations (HTN, T2DM, CHF, AFib, PE ...), and each mention is written in one
of four contexts:

| context | example | in problem list? |
|---|---|---|
| present | "Known CHF, on treatment." | yes |
| negated | "Workup negative for PE." / "Denies MI." | no |
| family | "Mother had breast cancer." | no |
| possible | "Rule out sepsis." / "Cannot exclude DVT." | no |

There are 1,349 mentions in total, and 40% are truly present. The templates are
simpler than real notes, so absolute numbers would be lower on real
documentation. The *methods* (logit-based scoring, calibration, conformal risk
control) carry over unchanged.

## Reproduce

```bash
pip install -r requirements.txt
python src/notes.py                                        # generate notes
for m in 0.5B 1.5B 3B; do
  python src/score.py Qwen/Qwen2.5-$m-Instruct 4 bfloat16 v2   # ~2 / 5 / 10 min on 4 CPU cores
done
python src/analyze.py                                      # tables + figures
```

To reproduce the prompt-wording comparison, also run `score.py` with `v1` as
the last argument. Models download automatically from Hugging Face. No GPU or
API key is needed.

## Limitations

- **The notes are synthetic.** Real notes have longer-range negation
  ("no chest pain, fever, or **MI**"), copy-pasted history and typos. The next
  step is to validate on MIMIC-IV notes with clinician labels.
- **The guarantee is on average over notes, not for every note.** It also assumes
  the deployment notes look like the calibration notes. A hospital change
  breaks exchangeability.
- Only small open models were tested. The same pipeline works for any model that
  exposes token log-probabilities.

## Files

```
src/notes.py      synthetic note generator with ground truth
src/score.py      LLM scoring via Yes/No next-token probabilities
src/analyze.py    AUROC, ECE, temperature scaling, conformal risk control, figures
results/          per-mention scores for each model and prompt version, results.txt
figures/          risk_control.png, score_distributions.png, reliability.png
```
