import csv
import json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic()

MODEL = "claude-haiku-4-5"
MAX_TOKENS = 300
TEMPERATURE = 0
SYSTEM_PROMPT = "Answer concisely in 1-2 sentences. Give a direct answer rather than hedging."


def load_questions(path: str = "questions.json") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["questions"]


def ask(prompt: str) -> tuple[str, int, int]:
    r = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return r.content[0].text, r.usage.input_tokens, r.usage.output_tokens


def main() -> None:
    questions = load_questions()
    Path("results").mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path("results") / f"experiment_{ts}.csv"

    total = sum(1 + len(q["paraphrases"]) for q in questions)
    print(f"Running {total} prompts across {len(questions)} base questions -> {out_path}\n")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "question_id", "topic", "variant_id", "prompt",
            "response", "input_tokens", "output_tokens", "timestamp",
        ])

        n = 0
        for q in questions:
            variants = [("base", q["base"])]
            variants += [(f"p{i+1}", p) for i, p in enumerate(q["paraphrases"])]

            for variant_id, prompt in variants:
                n += 1
                print(f"[{n:>2}/{total}] {q['id']} / {variant_id}: {prompt[:70]}")
                try:
                    text, in_tok, out_tok = ask(prompt)
                except Exception as e:
                    print(f"    ! error: {e}")
                    text, in_tok, out_tok = f"ERROR: {e}", 0, 0

                w.writerow([
                    q["id"], q["topic"], variant_id, prompt,
                    text, in_tok, out_tok, datetime.now().isoformat(timespec="seconds"),
                ])
                f.flush()

    print(f"\nDone. Saved {total} rows to {out_path}")


if __name__ == "__main__":
    main()
