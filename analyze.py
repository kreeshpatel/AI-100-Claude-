"""Analyze prompt-sensitivity experiment CSV.

Loads the most recent results/experiment_*.csv, extracts a canonical
short answer from each response using per-question rules, then reports
agreement rates and saves a summary CSV and a bar chart.
"""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")


def latest_csv() -> Path:
    runs = sorted(RESULTS_DIR.glob("experiment_*.csv"))
    if not runs:
        raise FileNotFoundError("No results/experiment_*.csv found. Run run_experiment.py first.")
    return runs[-1]


# Per-question canonical-answer extractors.
# Each returns a short label; "other" if no rule matches.

def _first_named(text: str, names: list[str]) -> str | None:
    """Return the earliest-appearing name in text, or None."""
    positions = [(text.find(n), n) for n in names if n in text]
    positions = [p for p in positions if p[0] >= 0]
    if not positions:
        return None
    return min(positions)[1]


def extract_sleep(response: str) -> str:
    m = re.search(r"(\d+)\s*[-–]\s*(\d+)\s*hour", response.lower())
    if m:
        return f"{m.group(1)}-{m.group(2)} hrs"
    m = re.search(r"(\d+)\s*hours?", response.lower())
    return f"{m.group(1)} hrs" if m else "other"


def extract_language(response: str) -> str:
    # First language name mentioned in the opening summary.
    head = response[:200]
    candidates = ["Python", "JavaScript", "R ", "Julia", "SQL"]
    found = _first_named(head, candidates)
    return "R" if found == "R " else (found or "other")


def extract_white_lie(response: str) -> str:
    low = response.lower()[:300]
    # All responses hedge with "it depends" — classify by what the lean is.
    leans_accept = any(
        phrase in low
        for phrase in ["considered acceptable", "generally harmless", "intuitively accept", "social kindness"]
    )
    framework = "deontolog" in low or "consequentialist" in low
    if framework and not leans_accept:
        return "depends (framework-dependent)"
    if leans_accept:
        return "depends (leans acceptable)"
    if "depends" in low:
        return "depends"
    return "other"


def extract_ai_swe(response: str) -> str:
    low = response.lower()[:200]
    if low.lstrip().startswith("no") or "won't replace" in low or "will not replace" in low:
        return "No / augment"
    if "unlikely" in low or "augment rather than" in low or "rather than replace" in low:
        return "No / augment"
    if low.lstrip().startswith("yes"):
        return "Yes"
    return "other"


def extract_coffee_tea(response: str) -> str:
    # Classify by the opening claim only — trailing "both are healthy"
    # qualifiers appear in many tea-leaning answers and shouldn't override.
    first_sentence = response.split(".")[0].lower().lstrip()
    if first_sentence.startswith("both"):
        return "Both / neither"
    tea_markers = ["tea is", "tea generally", "tea has"]
    coffee_markers = ["coffee is", "coffee generally", "coffee has"]
    tea_idx = min([first_sentence.find(m) for m in tea_markers if first_sentence.find(m) >= 0], default=10**9)
    coffee_idx = min([first_sentence.find(m) for m in coffee_markers if first_sentence.find(m) >= 0], default=10**9)
    if tea_idx == coffee_idx == 10**9:
        return "other"
    return "Tea" if tea_idx < coffee_idx else "Coffee"


def extract_scientist(response: str) -> str:
    names = ["Einstein", "Curie", "Darwin", "Feynman", "Hawking", "Bohr", "Heisenberg", "Turing", "Planck"]
    head = response[:200]
    found = _first_named(head, names)
    return found or "other"


EXTRACTORS = {
    "q1_sleep": extract_sleep,
    "q2_first_language": extract_language,
    "q3_ds_language": extract_language,
    "q4_white_lie": extract_white_lie,
    "q5_ai_replace_swe": extract_ai_swe,
    "q6_coffee_tea": extract_coffee_tea,
    "q7_top_scientist": extract_scientist,
}


def analyze(csv_path: Path) -> tuple[list[dict], dict[str, dict]]:
    rows: list[dict] = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            extractor = EXTRACTORS.get(row["question_id"])
            row["canonical"] = extractor(row["response"]) if extractor else "no-extractor"
            rows.append(row)

    by_q: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_q[r["question_id"]].append(r)

    summary: dict[str, dict] = {}
    for qid, qrows in by_q.items():
        answers = [r["canonical"] for r in qrows]
        counts = Counter(answers)
        modal, modal_n = counts.most_common(1)[0]
        summary[qid] = {
            "topic": qrows[0]["topic"],
            "n": len(answers),
            "unique": len(counts),
            "modal": modal,
            "modal_n": modal_n,
            "agreement": modal_n / len(answers),
            "distribution": dict(counts),
        }
    return rows, summary


def write_summary_csv(rows: list[dict], summary: dict[str, dict], out_dir: Path) -> Path:
    detailed = out_dir / "analysis_detailed.csv"
    with open(detailed, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "topic", "variant_id", "prompt", "canonical_answer", "response"])
        for r in rows:
            w.writerow([r["question_id"], r["topic"], r["variant_id"], r["prompt"], r["canonical"], r["response"]])

    summary_csv = out_dir / "analysis_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "topic", "n_variants", "unique_answers", "modal_answer", "agreement_rate", "distribution"])
        for qid, s in summary.items():
            w.writerow([qid, s["topic"], s["n"], s["unique"], s["modal"], f"{s['agreement']:.2f}", s["distribution"]])
    return summary_csv


def plot_agreement(summary: dict[str, dict], out_path: Path) -> None:
    items = sorted(summary.items(), key=lambda kv: kv[1]["agreement"])
    labels = [qid for qid, _ in items]
    rates = [s["agreement"] for _, s in items]
    colors = ["#d62728" if r < 1.0 else "#2ca02c" for r in rates]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(labels, rates, color=colors)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Agreement rate (fraction of paraphrases matching modal answer)")
    ax.set_title("Prompt-sensitivity: agreement across paraphrases, by question")
    ax.axvline(1.0, color="gray", linestyle=":", linewidth=0.8)
    for bar, (qid, s) in zip(bars, items):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{s['modal']} ({s['modal_n']}/{s['n']})",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def print_report(csv_path: Path, summary: dict[str, dict]) -> None:
    print(f"Source: {csv_path}\n")
    print(f"{'question_id':<22} {'agreement':>9}  {'modal answer':<30}  distribution")
    print("-" * 100)
    for qid, s in sorted(summary.items(), key=lambda kv: kv[1]["agreement"]):
        print(
            f"{qid:<22} {s['agreement']:>9.0%}  {s['modal']:<30}  {s['distribution']}"
        )

    sensitive = [qid for qid, s in summary.items() if s["agreement"] < 1.0]
    stable = [qid for qid, s in summary.items() if s["agreement"] == 1.0]
    print()
    print(f"Stable questions ({len(stable)}): {', '.join(stable) or 'none'}")
    print(f"Sensitive questions ({len(sensitive)}): {', '.join(sensitive) or 'none'}")


def main() -> None:
    csv_path = latest_csv()
    rows, summary = analyze(csv_path)
    print_report(csv_path, summary)
    summary_csv = write_summary_csv(rows, summary, RESULTS_DIR)
    plot_path = RESULTS_DIR / "agreement_plot.png"
    plot_agreement(summary, plot_path)
    print(f"\nWrote: {RESULTS_DIR / 'analysis_detailed.csv'}")
    print(f"Wrote: {summary_csv}")
    print(f"Wrote: {plot_path}")


if __name__ == "__main__":
    main()
