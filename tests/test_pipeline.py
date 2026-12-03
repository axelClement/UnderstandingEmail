"""Unit and integration tests for UnderstandingEmail (AHCT Red Group)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.baseline_rules import run_baseline_rules
from src.llm_backends import OllamaBackend, assert_loopback_url
from src.parsers import parse_pdf_bytes, parse_text_input, parse_uploaded_file
from src.pipeline import analyze_message
from src.readability import compute_inflesz, sentence_sari
from src.schemas import LLMExtraction, PrivacyViolationError, UnreadableInputError
from src.verifier import verify_extraction

CODE_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = CODE_ROOT / "data" / "sample_inputs"
LETTER_TEST_PATH = CODE_ROOT / "data" / "letter_test_set.json"


def test_in_memory_parsers_txt_eml_pdf() -> None:
    txt_bytes = (SAMPLE_DIR / "sample_health_kit_es.txt").read_bytes()
    doc_txt = parse_uploaded_file(txt_bytes, "sample_health_kit_es.txt")
    assert doc_txt.source_format == "txt"
    assert "nevera" in doc_txt.body_text

    eml_bytes = (SAMPLE_DIR / "sample_ibi_email.eml").read_bytes()
    doc_eml = parse_uploaded_file(eml_bytes, "sample_ibi_email.eml")
    assert doc_eml.source_format == "eml"
    assert "Impuesto sobre Bienes Inmuebles" in doc_eml.subject
    assert "20 de noviembre de 2026" in doc_eml.body_text

    pdf_bytes = (SAMPLE_DIR / "sample_boe_notice.pdf").read_bytes()
    doc_pdf = parse_uploaded_file(pdf_bytes, "sample_boe_notice.pdf")
    assert doc_pdf.source_format == "pdf"
    assert "diez días" in doc_pdf.body_text


def test_unreadable_inputs_fail_clearly_sec54() -> None:
    with pytest.raises(UnreadableInputError):
        parse_text_input("   ")

    # Minimal valid PDF with zero text (simulates image-only scanned PDF)
    blank_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >> endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
        b"0000000058 00000 n \n0000000115 00000 n \n"
        b"trailer << /Size 4 /Root 1 0 R >>\nstartxref\n190\n%%EOF\n"
    )
    with pytest.raises(UnreadableInputError):
        parse_pdf_bytes(blank_pdf, "scan_only.pdf")

    with pytest.raises(UnreadableInputError):
        parse_uploaded_file(b"hello", "letter.docx")


def test_inflesz_and_sari_metrics() -> None:
    letters = json.loads(LETTER_TEST_PATH.read_text(encoding="utf-8"))
    boe_11817 = next(x for x in letters if x["id"] == "admin_01_boe_2012_11817")
    boe_score = compute_inflesz(boe_11817["text"])
    assert 25.0 <= boe_score <= 40.0  # Report 1 observed ~33

    plain = (
        "Tiene que ir a su centro de salud.\n"
        "Lleve esta carta con usted.\n"
        "El médico le dará una nueva cita.\n"
        "Si tiene dudas, llame por teléfono."
    )
    assert compute_inflesz(plain) >= 65.0

    sari = sentence_sari(
        "Deberá presentar la documentación preceptiva en un plazo de diez días hábiles.",
        "Debe entregar los papeles en diez días hábiles.",
        ["Tiene diez días hábiles para entregar los documentos."],
    )
    assert 20.0 < sari <= 100.0


def test_concept_a_baseline_matches_report1_counts() -> None:
    letters = json.loads(LETTER_TEST_PATH.read_text(encoding="utf-8"))
    r17 = [x for x in letters if x["in_report1_17"]]
    assert len(r17) == 17

    t1_tp = sum(
        1 for x in r17 if x["gold_has_deadline"] and run_baseline_rules(x["text"]).has_deadline_tier1_calendar
    )
    t1_fp = sum(
        1 for x in r17 if (not x["gold_has_deadline"]) and run_baseline_rules(x["text"]).has_deadline_tier1_calendar
    )
    t2_tp = sum(
        1 for x in r17 if x["gold_has_deadline"] and run_baseline_rules(x["text"]).has_deadline_tier2_duration
    )
    t2_fp = sum(
        1 for x in r17 if (not x["gold_has_deadline"]) and run_baseline_rules(x["text"]).has_deadline_tier2_duration
    )
    t3_tp = sum(
        1 for x in r17 if x["gold_has_deadline"] and run_baseline_rules(x["text"]).has_deadline_tier3_cues
    )
    t3_fp = sum(
        1 for x in r17 if (not x["gold_has_deadline"]) and run_baseline_rules(x["text"]).has_deadline_tier3_cues
    )

    assert (t1_tp, t1_fp) == (0, 0)
    assert (t2_tp, t2_fp) == (8, 5)
    assert (t3_tp, t3_fp) == (8, 2)


def test_privacy_guard_blocks_external_hosts() -> None:
    assert assert_loopback_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert assert_loopback_url("http://localhost:8080") == "http://localhost:8080"
    with pytest.raises(PrivacyViolationError):
        OllamaBackend(base_url="https://api.openai.com/v1", model_name="gpt-4o")
    with pytest.raises(PrivacyViolationError):
        assert_loopback_url("http://192.168.1.50:11434")


def test_verifier_blocks_invented_dates_k7_and_traps() -> None:
    src_rel = (
        "Se notifica a los interesados para que en un plazo de diez días subsanen la falta. "
        "Contra esta resolución puede interponer recurso de reposición en el plazo de un mes."
    )

    # 1. Invented date/number (K1)
    ext_inv = LLMExtraction(
        has_action=True,
        action_text="Entregar documentos.",
        has_deadline=True,
        deadline_type="relative_period",
        deadline_text="en un plazo de cinco días",
        source_sentence="Se notifica a los interesados para que en un plazo de diez días subsanen la falta.",
    )
    res_inv = verify_extraction(src_rel, ext_inv, rule_mode="balanced")
    assert res_inv.decision == "not_sure"
    assert any(f.startswith("invented_number_or_date") for f in res_inv.flags)

    # 2. K7 computed calendar date on relative-only letter
    ext_k7 = LLMExtraction(
        has_action=True,
        action_text="Entregar documentos.",
        has_deadline=True,
        deadline_type="hard_date",
        deadline_text="12 de diciembre de 2026",
        source_sentence="Se notifica a los interesados para que en un plazo de diez días subsanen la falta.",
    )
    res_k7 = verify_extraction(src_rel, ext_k7, rule_mode="balanced")
    assert res_k7.decision == "not_sure"
    assert "k7_computed_calendar_date" in res_k7.flags

    # 3. Appeal-only trap (picked 1 mes instead of 10 días subsanación)
    ext_appeal = LLMExtraction(
        has_action=True,
        action_text="Presentar recurso.",
        has_deadline=True,
        deadline_type="relative_period",
        deadline_text="en el plazo de un mes",
        source_sentence="Contra esta resolución puede interponer recurso de reposición en el plazo de un mes.",
    )
    res_appeal = verify_extraction(src_rel, ext_appeal, rule_mode="balanced")
    assert res_appeal.decision == "not_sure"
    assert "appeal_only_sentence" in res_appeal.flags

    # 4. Exit-letter trap (health_13 / health_14)
    src_exit = (
        "Al superar usted los 69 años en el momento en que estaría indicada la próxima prueba "
        "(dentro de dos años), le comunicamos que ha finalizado el control preventivo que se considera necesario."
    )
    ext_exit = LLMExtraction(
        has_action=False,
        action_text="No debe hacer nada.",
        has_deadline=True,
        deadline_type="relative_period",
        deadline_text="dentro de dos años",
        source_sentence=src_exit,
    )
    res_exit = verify_extraction(src_exit, ext_exit, rule_mode="balanced")
    assert res_exit.decision == "not_sure"
    assert "exit_programme_trap" in res_exit.flags

    # 5. Clean valid relative extraction passes (even with indefinite article "un plazo")
    src_el_plazo = (
        "Se notifica a los interesados para que en el plazo de quince días formulen alegaciones."
    )
    ext_ok = LLMExtraction(
        has_action=True,
        action_text="Presentar alegaciones.",
        has_deadline=True,
        deadline_type="relative_period",
        deadline_text="en un plazo de quince días",
        source_sentence=src_el_plazo,
    )
    res_ok = verify_extraction(src_el_plazo, ext_ok, rule_mode="balanced")
    assert res_ok.decision == "accepted"
    assert res_ok.verified_has_deadline is True

    # 6. Hybrid cue recovery rescues missed LLM deadline flag while skipping appeal-only letters
    ext_missed_dl = LLMExtraction(
        has_action=True,
        action_text="Presentar alegaciones en quince días.",
        plain_explanation="Tiene quince días para presentar escritos.",
        has_deadline=False,
        deadline_type="none",
        deadline_text="none",
        source_sentence=src_el_plazo,
        model_name="qwen2.5-3b",
    )
    res_rec = verify_extraction(src_el_plazo, ext_missed_dl, rule_mode="balanced")
    assert res_rec.decision == "accepted"
    assert res_rec.verified_has_deadline is True
    assert "hybrid_rule_recovered" in res_rec.flags

    src_only_appeal = (
        "Se acuerda el archivo del expediente. "
        "Contra esta resolución podrá presentar recurso de reposición en el plazo de un mes."
    )
    ext_no_dl = LLMExtraction(
        has_action=False,
        action_text="No necesita hacer nada ahora.",
        has_deadline=False,
        deadline_type="none",
        deadline_text="none",
        source_sentence=src_only_appeal,
        model_name="qwen2.5-3b",
    )
    res_no_appeal_fp = verify_extraction(src_only_appeal, ext_no_dl, rule_mode="balanced")
    assert res_no_appeal_fp.decision == "no_deadline"
    assert res_no_appeal_fp.verified_has_deadline is False


def test_offline_pipeline_es_and_ca() -> None:
    text_es = (SAMPLE_DIR / "sample_boe_subsanacion_es.txt").read_text(encoding="utf-8")
    card_es = analyze_message(text_es, language="es", backend=None)
    assert card_es.word_count <= 80
    assert "IA local" in card_es.ai_disclosure
    assert card_es.source_sentence != ""

    text_ca = (SAMPLE_DIR / "sample_catalan_notice_ca.txt").read_text(encoding="utf-8")
    card_ca = analyze_message(text_ca, language="ca", backend=None)
    assert card_ca.word_count <= 80
    assert "IA local" in card_ca.ai_disclosure
    assert card_ca.language == "ca"


def test_llm_pipeline_with_readability_loop_and_eval_scoring() -> None:
    from scripts.evaluate import _score_system_on_letters
    from src.llm_backends import LocalLLMBackend

    class MockLocalLLM(LocalLLMBackend):
        backend_name = "mock-local"

        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:11434", model_name="mock-qwen")
            self.calls = 0

        def chat(
            self,
            system_prompt: str,
            user_prompt: str,
            temperature: float = 0.1,
            json_mode: bool = True,
            json_schema: object = None,
        ):
            self.calls += 1
            # Pass 1: initial extraction has dense bureaucratic prose (INFLESZ < 65) to trigger loop
            if self.calls == 1:
                payload = {
                    "topic": "Requerimiento de documentación para su expediente.",
                    "plain_explanation": (
                        "La Subdirección General correspondiente requiere la cumplimentación "
                        "administrativa de los documentos preceptivos extraordinariamente indispensables "
                        "para evitar el desistimiento procedimental del expediente iniciado ante este organismo."
                    ),
                    "has_action": True,
                    "action_text": "Entregar los documentos que faltan.",
                    "has_deadline": True,
                    "deadline_type": "relative_period",
                    "deadline_text": "en un plazo de diez días",
                    "source_sentence": (
                        "Por el presente anuncio, en cumplimiento de lo dispuesto en el artículo 59.5 de la Ley 30/1992, "
                        "de 26 de noviembre, de Régimen Jurídico de las Administraciones Públicas y del Procedimiento "
                        "Administrativo Común, se notifica a los reclamantes que aparecen en la tabla que se recoge a "
                        "continuación, por desconocerse su domicilio actual, para que, en un plazo de diez días subsanen "
                        "la falta o acompañen los documentos preceptivos en relación con los expedientes iniciados ante "
                        "este órgano, con indicación de que, si así no lo hicieran, se les tendrá por desistidos de su "
                        "petición, previa resolución que deberá ser dictada en los términos previstos en el artículo 42 "
                        "de la Ley 30/92, de 26 de noviembre, de Régimen Jurídico de las Administraciones Públicas y del "
                        "Procedimiento Administrativo Común."
                    ),
                    "confidence": "high",
                }
                return json.dumps(payload, ensure_ascii=False), 0.12
            # Pass 2: readability refinement outputs short plain sentences (INFLESZ >= 65)
            return json.dumps(
                {
                    "plain_explanation": (
                        "Falta un papel en su trámite.\n"
                        "Tiene que entregar el documento.\n"
                        "El plazo es de diez días.\n"
                        "Si no lo entrega, cerrarán el caso."
                    )
                },
                ensure_ascii=False,
            ), 0.08

    letters = json.loads(LETTER_TEST_PATH.read_text(encoding="utf-8"))
    boe_item = next(x for x in letters if x["id"] == "admin_01_boe_2012_11817")

    mock_backend = MockLocalLLM()
    card = analyze_message(
        boe_item["text"],
        language="es",
        backend=mock_backend,
        use_verifier=True,
        rule_mode="balanced",
        enable_readability_loop=True,
    )
    assert mock_backend.calls == 2
    assert card.decision == "accepted"
    assert card.deadline_display == "en un plazo de diez días"
    assert card.word_count <= 80
    assert card.inflesz_score >= 65.0
    assert card.meets_r2_readability is True
    assert len(card.plain_explanation_lines) == 4

    # Also exercise scripts/evaluate.py scoring across permissive/balanced/strict modes
    cached = {
        boe_item["id"]: {
            "topic": card.topic,
            "plain_explanation": card.plain_explanation,
            "refined_explanation": card.plain_explanation,
            "has_action": True,
            "action_text": card.action_text,
            "has_deadline": True,
            "deadline_type": "relative_period",
            "deadline_text": "en un plazo de diez días",
            "source_sentence": boe_item["gold_source_sentence"],
            "confidence_note": "high",
            "model_name": "mock-qwen",
        }
    }
    for rmode in ("permissive", "balanced", "strict"):
        metrics, rows = _score_system_on_letters(
            [boe_item], cached, mode="verified_refined", rule_mode=rmode
        )
        assert metrics["tp"] == 1
        assert metrics["wrong_or_invented_deadlines"] == 0
        assert rows[0]["expl_inflesz"] >= 65.0
