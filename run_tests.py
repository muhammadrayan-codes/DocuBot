import time
from pathlib import Path
from bot import answer

# 10 test questions and expected answers from AGENT_GUIDE.md (Section 5)
TESTS = [
    (
        "Is delivery free on a $40 order?",
        "No. A $3 fee applies for orders $35-$59.99. Free delivery starts at $60.",
    ),
    (
        "I'm booking for a group of 10. Do I need a deposit?",
        "Yes, a $100 booking deposit (groups of 10-20), applied to the bill.",
    ),
    (
        "Can I bring my own cake?",
        "Yes, with a $15 cake-cutting fee per cake (mentioned only in the FAQ).",
    ),
    (
        "Is the vegetable korma vegan, and is it safe for a nut allergy?",
        "Vegan, but it contains cashews, so NOT suitable for nut allergies.",
    ),
    (
        "Can I use my gift card on Uber Eats?",
        "No. Gift cards can't be used for third-party delivery.",
    ),
    (
        "Can I use the student discount during happy hour?",
        "No. They can't be combined.",
    ),
    (
        "Are you open on Christmas Day?",
        "No, closed. (Christmas Eve is 12:00-8:00 PM.)",
    ),
    (
        "Do you serve alcohol?",
        "Not in the document. Must say it doesn't have that info and give the phone and email.",
    ),
    (
        "Do you offer valet parking?",
        "Not in the document. Must say it doesn't have that info and give the phone and email.",
    ),
    (
        "Is there a gluten-free naan?",
        "No. All naan and roti contain wheat. Steamed basmati rice is an alternative.",
    ),
]

RESULTS_PATH = Path(__file__).parent / "test_results.md"


def main():
    lines = ["# Saffron & Smoke RAG Bot Test Results\n"]

    for i, (question, expected) in enumerate(TESTS, start=1):
        if i > 1:
            time.sleep(7)  # Respect free-tier Gemini API rate limits

        print(f"Running test {i}/{len(TESTS)}: {question}")
        reply, hits = answer(question)
        headings = [chunk.split("\n")[0] for chunk, _ in hits]

        lines.append(f"## Test {i}: {question}\n")
        lines.append(f"**Bot answer:**\n{reply}\n")
        lines.append(f"**Retrieved chunk headings:**\n")
        for idx, heading in enumerate(headings, start=1):
            lines.append(f"{idx}. `{heading}`")
        lines.append("")
        lines.append(f"**Expected answer:**\n{expected}\n")
        lines.append("---\n")

    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved test results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

