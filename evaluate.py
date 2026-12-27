"""Benchmark retrieval quality across k values. Usage: python evaluate.py"""
import json
from pathlib import Path

import rag

K_VALUES = (3, 6)
STANDARD_FILE = Path("eval_questions.json")
HARD_FILE = Path("eval/hard_questions.json")
EXACT_FILE = Path("eval/exact_questions.json")


def normalize(text: str) -> str:
    """Collapse whitespace and lowercase so line wraps never hide a matching sentence."""
    return " ".join(text.split()).lower()


def fetch_normalized(cases: list[dict], index, max_k: int) -> list[list[str]]:
    """Retrieve top max_k chunks once per question and normalize their text."""
    return [
        [normalize(c["text"]) for c in rag.retrieve(case["question"], index, k=max_k)]
        for case in cases
    ]


def score_single(
    label: str,
    cases: list[dict],
    index,
    k_values: tuple[int, ...] = K_VALUES,
) -> dict[int, tuple[int, float]]:
    """Measure hit rate and MRR for suites with one expected_text per question."""
    retrieved = fetch_normalized(cases, index, max(k_values))
    results: dict[int, tuple[int, float]] = {}

    for k in k_values:
        hits, reciprocal = 0, 0.0
        misses = []
        for case, texts in zip(cases, retrieved):
            target = normalize(case["expected_text"])
            rank = next((n for n, t in enumerate(texts[:k], 1) if target in t), None)
            if rank is not None:
                hits += 1
                reciprocal += 1 / rank
            else:
                misses.append(case["question"])

        mrr = reciprocal / len(cases)
        results[k] = (hits, mrr)
        print(f"\n[{label} k={k}] Hits: {hits}/{len(cases)} ({hits / len(cases):.2f}) | MRR@{k}: {mrr:.2f}")
        if k == k_values[0]:
            for q in misses:
                print(f"  MISS: {q}")
    return results


def score_hard(
    cases: list[dict],
    index,
    k_values: tuple[int, ...] = K_VALUES,
) -> dict[int, tuple[int, float]]:
    """Measure all-evidence pass rate and worst-evidence MRR on eval/hard_questions.json."""
    retrieved = fetch_normalized(cases, index, max(k_values))
    results: dict[int, tuple[int, float]] = {}

    for k in k_values:
        passed, reciprocal = 0, 0.0
        misses = []
        for case, texts in zip(cases, retrieved):
            subset = texts[:k]
            ranks = [
                next((n for n, t in enumerate(subset, 1) if normalize(e) in t), None)
                for e in case["evidence"]
            ]
            if all(r is not None for r in ranks):
                passed += 1
                reciprocal += 1 / max(ranks)
            else:
                misses.append((case["trap"], case["question"]))

        mrr = reciprocal / len(cases)
        results[k] = (passed, mrr)
        print(f"\n[Hard k={k}] All evidence found: {passed}/{len(cases)} ({passed / len(cases):.2f}) | MRR@{k}: {mrr:.2f}")
        if k == k_values[0]:
            for trap, q in misses:
                print(f"  MISS ({trap}): {q}")
    return results


def print_summary_row(label: str, total: int, results: dict[int, tuple[int, float]] | None) -> None:
    if not results:
        return
    parts = [f"k={k}: {h}/{total} (MRR {m:.2f})" for k, (h, m) in results.items()]
    print(f"{label:<9}", " | ".join(parts))


def main() -> None:
    index = rag.build_index()
    if index is None:
        raise SystemExit("No chunks indexed. Add files to data/ and re-run.")
    print(f"Indexed chunks: {index.count()}")

    std_cases = json.loads(STANDARD_FILE.read_text(encoding="utf-8")) if STANDARD_FILE.exists() else []
    hard_cases = json.loads(HARD_FILE.read_text(encoding="utf-8")) if HARD_FILE.exists() else []
    exact_cases = json.loads(EXACT_FILE.read_text(encoding="utf-8")) if EXACT_FILE.exists() else []

    std_results = score_single("Standard", std_cases, index) if std_cases else None
    hard_results = score_hard(hard_cases, index) if hard_cases else None
    exact_results = score_single("Exact", exact_cases, index) if exact_cases else None

    print("\n=== Summary ===")
    print_summary_row("Standard:", len(std_cases), std_results)
    print_summary_row("Hard:", len(hard_cases), hard_results)
    print_summary_row("Exact:", len(exact_cases), exact_results)


if __name__ == "__main__":
    main()
