import re
import sys
import pymupdf as pdf
from argparse import ArgumentParser
from pathlib import Path
from typing import Dict, Tuple, Final, cast
from collections import Counter

KEYWORDS: Final[Dict[str, Tuple[str, ...]]] = {
    "Skills": (
        r"\bpython\b",
        r"\bjava\b",
        r"(?<!\w)c\+\+(?!\w)",
        r"\bsap\b",
        r"\babap\b",
        r"\bsql\b",
        r"\bexcel\b",
        r"\breact\b",
        r"\bjavascript\b",
        r"\bmachine learning\b",
        r"\b(?:generative ai|genai)\b",
        r"\baws\b",
        r"\bazure\b",
        r"\bdocker\b",
        r"\bgit\b",
    ),
    "Experience": (
        r"\bexperience\b",
        r"\bworked\b",
        r"\bdeveloped\b",
        r"\bbuilt\b",
        r"\bimplemented\b",
        r"\bmanaged\b",
        r"\bdesigned\b",
        r"\bautomated\b",
        r"\bdeployed\b",
        r"\bintern(?:ship)?\b",
    ),
    "Projects": (
        r"\bprojects?\b",
        r"\bapplication\b",
        r"\bsystem\b",
        r"\bprototype\b",
        r"\bsolution\b",
    ),
    "Education": (
        r"\beducation\b",
        r"\bb\.?tech\b",
        r"\bbachelor(?:'s)?\b",
        r"\bmaster(?:'s)?\b",
        r"\bdegree\b",
        r"\buniversity\b",
        r"\bcollege\b",
    ),
    "Achievements": (
        r"\bcertif(?:ied|ication)\b",
        r"\baward\b",
        r"\bachiev(?:ed|ement)\b",
        r"\bimprov(?:ed|ement)\b",
        r"\breduc(?:ed|tion)\b",
        r"\d+(?:\.\d+)?\s?%",
        r"\b\d+\s?(?:years?|months?)\b",
    ),
}

SECTION_RE = re.compile(
    r"^(?:summary|profile|objective|skills|technical skills|experience|work experience|projects|education|certifications|achievements|internships)\s*:?$",
    re.I,
)

CONTACT_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|https?://\S+|www\.\S+", re.I)


def extract_text(file: Path) -> str:
    with pdf.open(file) as document:
        if document.needs_pass:
            raise ValueError("Password protected PDFs are not supported.")
        if len(document) > 50:
            raise ValueError("PDF too big")

        return "\n".join(
            cast(str, page.get_text("text", sort=True)) for page in document
        )


def clean_raw_text(text: str) -> list[str]:
    seen: set[str] = set()
    sentences: list[str] = []

    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip(" \t•-–")

        if not line or SECTION_RE.fullmatch(line) or CONTACT_RE.search(line):
            continue

        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
            sentence = sentence.strip()
            if not 4 <= len(sentence.split()) <= 65:
                continue
            if sentence.casefold() not in seen:
                sentences.append(sentence)
                seen.add(sentence.casefold())

    return sentences


def score(sentence: str) -> Tuple[float, list[str]]:
    categories = [
        name
        for name, patterns in KEYWORDS.items()
        if any(re.search(p, sentence, re.I) for p in patterns)
    ]

    keyword_hits = sum(
        bool(re.search(p, sentence, re.I))
        for patterns in KEYWORDS.values()
        for p in patterns
    )

    points = keyword_hits * 2 + len(categories) * 1.5

    if re.search(
        r"\b(?:developed|built|implemented|designed|automated|led|improved|created)\b",
        sentence,
        re.I,
    ):
        points += 2

    if len(sentence.split()) > 35:
        points -= 2
    return points, categories


def summarize(text: str, max_words: int = 100) -> Tuple[str, Dict[str, int]]:
    """Select top-scoring original statements without exceeding the word limit."""
    if not 1 <= max_words <= 100:
        raise ValueError("max_words must be between 1 and 100")

    sentences = clean_raw_text(text)
    ranked = sorted(
        enumerate(sentences), key=lambda pair: (-score(pair[1])[0], pair[0])
    )

    selected: list[Tuple[int, str]] = []
    category_counts: Counter[str] = Counter()
    used_words = 0

    for index, sentence in ranked:
        points, categories = score(sentence)
        if points <= 0 or used_words + len(sentence.split()) > max_words:
            continue
        selected.append((index, sentence))
        category_counts.update(categories)
        used_words += len(sentence.split())

    if not selected and sentences:
        selected = [(0, " ".join(sentences[0].split()[:max_words]))]

    selected.sort(key=lambda pair: pair[0])

    return " ".join(sentence.rstrip(" .") + "." for _, sentence in selected), dict(
        category_counts
    )


def main() -> None:
    parser = ArgumentParser(description="Summarize a resume document (PDF only)")
    parser.add_argument("pdf", type=Path, help="Path to the resume PDF")
    parser.add_argument(
        "--max-words",
        type=int,
        default=100,
        help="Summary word limit, 1 to 100 (default: 100)",
    )
    parser.add_argument(
        "--output", type=Path, help="Optional path to save the summary as UTF-8 text"
    )
    parser.add_argument(
        "--show-matches", action="store_true", help="Show matched keyword categories"
    )
    args = parser.parse_args()

    if not 1 <= args.max_words <= 100:
        parser.error("--max-words must be between 1 and 100")
    if not args.pdf.is_file() or args.pdf.suffix.lower() != ".pdf":
        parser.error("Provide an existing .pdf file")

    try:
        text = extract_text(args.pdf)
        if not text.strip():
            raise ValueError("No selectable text found.")

        summary, categories = summarize(text, args.max_words)
        if not summary:
            raise ValueError("No usable resume statements found in the PDF.")
        if args.output:
            args.output.write_text(summary + "\n", encoding="utf-8")

    except (OSError, ValueError, RuntimeError, pdf.FileDataError) as exc:
        print(f"{exc}", file=sys.stderr)
        exit(1)

    print("\nResume Summary\n\n" + "*" * 14 + "\n\n" + summary + "\n")
    if args.show_matches:
        print(
            "Matched categories: "
            + (
                ", ".join(f"{key} ({value})" for key, value in categories.items())
                or "None"
            )
        )
    if args.output:
        print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
