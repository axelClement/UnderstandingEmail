#!/usr/bin/env python3
"""Two-rater annotation export & inter-rater agreement calculator (Final Report Sec. 3.2 & 4.2).

Commands:
  Export blind annotation CSVs for two teammates:
    python scripts/annotate_letters.py --export-sheets

  Compute exact agreement, Cohen's kappa, disagreements, and Wilson 95% CI:
    python scripts/annotate_letters.py --compute-agreement rater_a.csv rater_b.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
LETTER_TEST_PATH = CODE_ROOT / "data" / "letter_test_set.json"
ANNOT_DIR = CODE_ROOT / "data" / "annotations"


def wilson_interval(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (lower, upper) in [0, 1]."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute Cohen's kappa for two aligned categorical label lists."""
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        return 0.0
    cats = sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    p_e = sum(
        (labels_a.count(c) / n) * (labels_b.count(c) / n) for c in cats
    )
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def export_blank_sheets() -> None:
    """Export blind annotation CSVs (no gold labels) for independent dual annotation."""
    if not LETTER_TEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing {LETTER_TEST_PATH}. Run `python scripts/build_datasets.py` first."
        )
    letters = json.loads(LETTER_TEST_PATH.read_text(encoding="utf-8"))
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Ground-truth letter annotation sheet (topic, action, deadline, source sentence)
    annot_csv = ANNOT_DIR / "blank_letter_annotation_sheet.csv"
    with annot_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "group",
                "title",
                "text_preview",
                "has_action",
                "action_summary",
                "has_deadline",
                "deadline_type",
                "deadline_text",
                "source_sentence",
            ],
        )
        writer.writeheader()
        for item in letters:
            writer.writerow(
                {
                    "id": item["id"],
                    "group": item["group"],
                    "title": item["title"],
                    "text_preview": item["text"][:350].replace("\n", " "),
                    "has_action": "",
                    "action_summary": "",
                    "has_deadline": "",
                    "deadline_type": "",
                    "deadline_text": "",
                    "source_sentence": "",
                }
            )

    # 2. Three-question proxy evaluation & meaning preservation rubric sheet (Report Sec. 2.1 & 4.2)
    rubric_csv = ANNOT_DIR / "blank_three_question_eval_sheet.csv"
    with rubric_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "group",
                "q1_about_correct",
                "q2_action_correct",
                "q3_deadline_correct",
                "meaning_kept_no_invented_facts",
                "notes",
            ],
        )
        writer.writeheader()
        for item in letters:
            writer.writerow(
                {
                    "id": item["id"],
                    "group": item["group"],
                    "q1_about_correct": "",
                    "q2_action_correct": "",
                    "q3_deadline_correct": "",
                    "meaning_kept_no_invented_facts": "",
                    "notes": "",
                }
            )

    print(f"Exported blind annotation sheets:\n  - {annot_csv}\n  - {rubric_csv}")


def _norm_vote(val: str) -> str:
    v = val.strip().lower()
    if v in ("1", "y", "yes", "true", "si", "sí", "t"):
        return "1"
    if v in ("0", "n", "no", "false", "f"):
        return "0"
    return v


def compute_agreement(path_a: Path, path_b: Path, columns: list[str]) -> None:
    """Compare two filled annotation CSV files and print agreement, kappa & Table 4.1 rates."""
    with path_a.open("r", encoding="utf-8-sig") as fa:
        rows_a = {r["id"]: r for r in csv.DictReader(fa)}
    with path_b.open("r", encoding="utf-8-sig") as fb:
        rows_b = {r["id"]: r for r in csv.DictReader(fb)}

    common_ids = sorted(set(rows_a) & set(rows_b))
    if not common_ids:
        raise ValueError("No matching `id` rows found between the two CSV files.")

    n = len(common_ids)
    print(f"Comparing {n} shared items between {path_a.name} and {path_b.name}:")
    for col in columns:
        if col not in rows_a[common_ids[0]] or col not in rows_b[common_ids[0]]:
            continue
        vals_a = [_norm_vote(rows_a[i][col]) for i in common_ids]
        vals_b = [_norm_vote(rows_b[i][col]) for i in common_ids]
        if all(v == "" for v in vals_a) or all(v == "" for v in vals_b):
            continue
        matches = sum(1 for a, b in zip(vals_a, vals_b) if a == b)
        lo, hi = wilson_interval(matches, n)
        kappa = cohens_kappa(vals_a, vals_b)
        pos_info = ""
        if set(vals_a + vals_b) <= {"0", "1"}:
            pa = sum(1 for v in vals_a if v == "1")
            pb = sum(1 for v in vals_b if v == "1")
            pboth = sum(1 for a, b in zip(vals_a, vals_b) if a == "1" and b == "1")
            plo, phi = wilson_interval(pboth, n)
            pos_info = (
                f" | Positive: A={pa}/{n}, B={pb}/{n}, Both={pboth}/{n} "
                f"({pboth/n:.1%}, 95% Wilson [{plo:.0%}–{phi:.0%}])"
            )
        print(
            f"  - {col}: agree {matches}/{n} ({matches/n:.1%}, "
            f"95% Wilson [{lo:.1%}, {hi:.1%}]) | Cohen's kappa = {kappa:.3f}{pos_info}"
        )
        disagreements = [
            (i, rows_a[i][col], rows_b[i][col])
            for i, va, vb in zip(common_ids, vals_a, vals_b)
            if va != vb
        ]
        if disagreements:
            print(f"    Disagreements ({len(disagreements)}):")
            for item_id, va, vb in disagreements[:10]:
                print(f"      * {item_id}: A='{va}' vs B='{vb}'")

    q_cols = ("q1_about_correct", "q2_action_correct", "q3_deadline_correct")
    if all(c in rows_a[common_ids[0]] and c in rows_b[common_ids[0]] for c in q_cols):
        all3_a = [
            "1" if all(_norm_vote(rows_a[i][c]) == "1" for c in q_cols) else "0"
            for i in common_ids
        ]
        all3_b = [
            "1" if all(_norm_vote(rows_b[i][c]) == "1" for c in q_cols) else "0"
            for i in common_ids
        ]
        if any(_norm_vote(rows_a[i][q_cols[0]]) != "" for i in common_ids):
            m3 = sum(1 for a, b in zip(all3_a, all3_b) if a == b)
            k3 = cohens_kappa(all3_a, all3_b)
            pa3 = sum(1 for v in all3_a if v == "1")
            pb3 = sum(1 for v in all3_b if v == "1")
            pboth3 = sum(1 for a, b in zip(all3_a, all3_b) if a == "1" and b == "1")
            lo3, hi3 = wilson_interval(pboth3, n)
            print(
                f"\n  [Table 4.1 Outcome 2.1 — All 3 Questions Correct]: "
                f"A={pa3}/{n} ({pa3/n:.1%}), B={pb3}/{n} ({pb3/n:.1%}), "
                f"Both={pboth3}/{n} ({pboth3/n:.1%}, 95% Wilson [{lo3:.0%}–{hi3:.0%}]) | "
                f"Agreement={m3}/{n} ({m3/n:.1%}), kappa={k3:.3f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export annotation sheets or compute inter-rater agreement.")
    parser.add_argument("--export-sheets", action="store_true", help="Export blank blind CSV sheets.")
    parser.add_argument(
        "--compute-agreement",
        nargs=2,
        metavar=("RATER_A_CSV", "RATER_B_CSV"),
        help="Compute exact agreement, Cohen's kappa, and Wilson 95% CI between two filled CSVs.",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        default=[
            "has_action",
            "has_deadline",
            "deadline_type",
            "q1_about_correct",
            "q2_action_correct",
            "q3_deadline_correct",
            "meaning_kept_no_invented_facts",
        ],
        help="Columns to compare when running --compute-agreement.",
    )
    args = parser.parse_args()

    if args.export_sheets:
        export_blank_sheets()
    if args.compute_agreement:
        compute_agreement(
            Path(args.compute_agreement[0]),
            Path(args.compute_agreement[1]),
            args.columns,
        )
    if not args.export_sheets and not args.compute_agreement:
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
