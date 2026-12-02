#!/usr/bin/env python3
"""Command-line interface for testing UnderstandingEmail on .txt, .eml, or .pdf files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.llm_backends import LlamaServerBackend, OllamaBackend
from src.parsers import parse_text_input, parse_uploaded_file
from src.pipeline import analyze_message
from src.schemas import PrivacyViolationError, UnreadableInputError


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Explain Spanish/Catalan healthcare & administrative letters locally."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--file", type=Path, help="Path to a .txt, .eml, or .pdf letter.")
    src_group.add_argument("--text", type=str, help="Raw letter/email text.")
    parser.add_argument("--lang", choices=["es", "ca"], default="es", help="Output language.")
    parser.add_argument(
        "--backend",
        choices=["auto", "ollama", "llama-server", "offline"],
        default="auto",
        help="Local inference backend.",
    )
    parser.add_argument("--url", type=str, default=None, help="Local loopback server URL.")
    parser.add_argument("--model", type=str, default="qwen2.5:3b", help="Model name (for Ollama).")
    parser.add_argument(
        "--rule-mode",
        choices=["permissive", "balanced", "strict"],
        default="balanced",
        help="Verifier decision threshold.",
    )
    parser.add_argument("--no-verifier", action="store_true", help="Disable grounding gate (ablation).")
    parser.add_argument("--json", action="store_true", help="Print OutputCard as JSON.")
    args = parser.parse_args()

    try:
        if args.file:
            doc = parse_uploaded_file(args.file.read_bytes(), args.file.name)
        else:
            doc = parse_text_input(args.text)
    except UnreadableInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    backend = None
    try:
        if args.backend == "ollama":
            backend = OllamaBackend(
                base_url=args.url or "http://127.0.0.1:11434",
                model_name=args.model,
            )
        elif args.backend == "llama-server":
            backend = LlamaServerBackend(
                base_url=args.url or "http://127.0.0.1:8080",
                model_name=args.model,
            )
        elif args.backend == "auto":
            ol = OllamaBackend(
                base_url=args.url or "http://127.0.0.1:11434",
                model_name=args.model,
            )
            if ol.is_available():
                backend = ol
            else:
                ls = LlamaServerBackend(
                    base_url=args.url or "http://127.0.0.1:8080",
                    model_name=args.model,
                )
                if ls.is_available():
                    backend = ls
    except PrivacyViolationError as exc:
        print(f"PRIVACY BLOCKED: {exc}", file=sys.stderr)
        return 3

    card = analyze_message(
        text=doc.body_text,
        language=args.lang,
        backend=backend,
        use_verifier=not args.no_verifier,
        rule_mode=args.rule_mode,
    )

    if args.json:
        print(json.dumps(card.model_dump(), ensure_ascii=False, indent=2))
        return 0

    print("=" * 68)
    print(f"[{card.backend_used} / {card.model_name}] | {card.ai_disclosure}")
    print("-" * 68)
    print(f"1. DE QUÉ TRATA : {card.topic}")
    for line in card.plain_explanation_lines:
        print(f"   {line}")
    print(f"2. QUÉ HACER    : {card.action_text}")
    print(f"3. PLAZO        : {card.deadline_display}")
    print(f"FRASE ORIGINAL  : \"{card.source_sentence}\"")
    print("-" * 68)
    print(
        f"INFLESZ={card.inflesz_score} ({card.inflesz_label}) | "
        f"Palabras={card.word_count} | Decisión={card.decision} | Flags={card.verification_flags}"
    )
    print(card.safety_footer)
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
