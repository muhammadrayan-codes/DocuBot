import argparse
import json
import re
import time
from pathlib import Path
from bot import answer, MODEL

BASE_DIR = Path(__file__).parent
DEFAULT_QUESTIONS_FILE = "eval_questions.json"
SAFE_MODEL = re.sub(r'[<>:"/\\|?*]', "_", MODEL)


def resolve_paths(questions_file=DEFAULT_QUESTIONS_FILE):
    """Resolve the questions JSON path and matching model-specific results path."""
    eval_path = Path(questions_file)
    if not eval_path.exists():
        eval_path = BASE_DIR / questions_file
    safe_stem = re.sub(r'[<>:"/\\|?*]', "_", eval_path.stem)
    results_path = BASE_DIR / f"eval_results_{safe_stem}_{SAFE_MODEL}.md"
    return eval_path, results_path


def format_entry(item_id, question, reply, headings, expected):
    lines = [
        f"## {item_id}: {question}\n",
        f"**Bot answer:**\n{reply}\n",
        "**Retrieved chunk headings:**\n",
    ]
    for idx, heading in enumerate(headings, start=1):
        lines.append(f"{idx}. `{heading}`")
    lines.append("")
    lines.append(f"**Expected answer:**\n{expected}\n")
    lines.append("---\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run single_turn evaluation questions.")
    parser.add_argument(
        "questions_file",
        nargs="?",
        default=DEFAULT_QUESTIONS_FILE,
        help="Optional path to questions JSON file (default: eval_questions.json).",
    )
    parser.add_argument(
        "--from",
        dest="start_id",
        default=None,
        help="Optional question ID to start from (e.g. E16) and append to the results file.",
    )
    args = parser.parse_args()

    eval_path, results_path = resolve_paths(args.questions_file)
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    single_turn = data["single_turn"]

    if args.start_id:
        ids = [item["id"] for item in single_turn]
        if args.start_id not in ids:
            raise ValueError(f"Unknown question ID: {args.start_id}")
        start_index = ids.index(args.start_id)
        items = single_turn[start_index:]

        # Keep existing results prior to start_id so we can cleanly append from start_id onward
        existing = results_path.read_text(encoding="utf-8") if results_path.exists() else ""
        marker = f"\n## {args.start_id}:"
        if marker in existing:
            existing = existing.split(marker, 1)[0].rstrip() + "\n\n"
        elif existing and not existing.endswith("\n\n"):
            existing = existing.rstrip() + "\n\n"
        elif not existing:
            existing = "# Saffron & Smoke RAG Bot Evaluation Results\n\n"
        lines = [existing.rstrip("\n")]
    else:
        items = single_turn
        lines = ["# Saffron & Smoke RAG Bot Evaluation Results\n"]

    for i, item in enumerate(items, start=1):
        if i > 1:
            time.sleep(7)  # Respect free-tier Gemini API rate limits

        item_id = item["id"]
        question = item["question"]
        expected = item["expected"]

        print(f"Running {item_id} ({i}/{len(items)}): {question}", flush=True)
        reply, hits = answer(question)
        headings = [chunk.split("\n")[0] for chunk, _ in hits]
        lines.append(format_entry(item_id, question, reply, headings, expected))

    results_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved evaluation results to {results_path}", flush=True)


if __name__ == "__main__":
    main()
