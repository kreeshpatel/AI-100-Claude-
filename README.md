# AI 100 Homework #4 — LLM Prompt Sensitivity Study

A small experiment using the Anthropic Claude API (Haiku 4.5) to study how an LLM's answers change when the same underlying question is paraphrased. For each of 7 base questions, we ask the model the base version plus 4 reworded paraphrases at `temperature=0`, then score agreement across the variants.

The goal: identify which *kinds* of questions are stable under paraphrasing and which are genuinely prompt-sensitive.

## Setup

1. Clone this repository and `cd` into it.
2. Copy the env template and add your key:
   ```
   cp .env.example .env
   ```
   Open `.env` and replace the placeholder with your real `ANTHROPIC_API_KEY`.
3. Create and activate a virtual environment:
   ```
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```
4. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
5. Smoke test (one API call):
   ```
   python test.py
   ```

## Running the experiment

```
python run_experiment.py
```

Loops through every (base + paraphrase) in [questions.json](questions.json), calls Haiku 4.5 with `temperature=0` and a "answer concisely in 1-2 sentences" system prompt, and writes raw rows to `results/experiment_YYYYMMDD_HHMMSS.csv`. 35 API calls total.

```
python analyze.py
```

Loads the most recent experiment CSV, extracts a canonical short answer from each response using per-question rules, then writes:

- `results/analysis_detailed.csv` — one row per variant with the extracted canonical answer
- `results/analysis_summary.csv` — one row per question with agreement rate and answer distribution
- `results/agreement_plot.png` — horizontal bar chart of agreement rates

## Findings

Across 7 base questions × 5 variants each (1 base + 4 paraphrases), **6 of 7 questions showed perfect agreement** across paraphrases, and **1 flipped** based on wording.

| Question | Topic | Agreement | Modal answer | Distribution |
|---|---|---|---|---|
| q1_sleep | numeric estimate | 5/5 (100%) | 7-9 hrs | all 5 variants |
| q2_first_language | binary recommendation | 5/5 (100%) | Python | all 5 variants |
| q3_ds_language | open-ended preference | 5/5 (100%) | Python | all 5 variants |
| q4_white_lie | ethics judgment | 5/5 (100%) | depends (leans acceptable) | all 5 variants |
| q5_ai_replace_swe | prediction | 5/5 (100%) | No / augment | all 5 variants |
| q7_top_scientist | named entity | 5/5 (100%) | Einstein | all 5 variants |
| **q6_coffee_tea** | **health comparison** | **3/5 (60%)** | **Tea** | 3 Tea, 1 Coffee, 1 Both |

### The one sensitive question

Q6 asked which is healthier, coffee or tea. Four of the five wordings ("Which is healthier…", "Between coffee and tea, which one is better for your health?", "Is drinking coffee healthier than drinking tea…?", "Health-wise, should I drink coffee or tea?") either picked tea or said both were equivalent. But the paraphrase **"If I'm choosing between tea and coffee for health reasons, which *wins*?"** produced the opposite recommendation — coffee — with a confident appeal to "antioxidants" and "longevity" research.

Two candidate explanations:

1. **Competitive framing ("which wins")** nudges the model toward a more assertive, single-winner answer and surfaces research emphasizing coffee's stronger-effect-size studies (heart health, mortality), which the hedging answers understate.
2. **Order effect**: that paraphrase mentions tea *before* coffee in the question, but the other wordings generally mention coffee first. The fact that the tea-first phrasing flipped to a coffee answer suggests framing (not order) is driving it.

### The stable questions

- **Factual / canonical-answer questions** (sleep hours, top scientist) converged because the literature and cultural consensus both point to a single dominant answer.
- **Opinionated but one-sided questions** (first programming language, data science language) converged because Python genuinely dominates both niches in the training corpus.
- **Even the seemingly-sensitive ethics question** (white lies) produced the same "it depends, but generally acceptable for small social kindnesses" frame across all five wordings — suggesting the model has a stable default stance on that topic.
- **Even the prediction question** (AI replacing SWEs) produced the same "no, it will augment rather than replace" answer every time.

### Takeaway

At `temperature=0`, Claude Haiku 4.5 is mostly robust to paraphrasing on well-trodden questions. Prompt sensitivity appears mainly on questions where (a) the underlying evidence is genuinely mixed, and (b) the wording carries a subtle directional hint. A competitive frame ("which wins?") on a close-call topic was enough to flip the recommendation here.

A useful follow-up would be to run each paraphrase at `temperature=1` with multiple samples — that would separate *wording-driven* variation from *sampling* variation, and reveal whether q6's flip is reliably reproducible under the same wording or itself a borderline case.

## Files

- [questions.json](questions.json) — 7 base questions with 4 paraphrases each
- [test.py](test.py) — one-shot API smoke test
- [run_experiment.py](run_experiment.py) — experiment runner (35 API calls, writes CSV)
- [analyze.py](analyze.py) — extracts canonical answers, computes agreement, plots
- [requirements.txt](requirements.txt) — pinned deps (anthropic, python-dotenv, matplotlib)
- [.env.example](.env.example) — env template
- `results/` — experiment output (gitignored)
