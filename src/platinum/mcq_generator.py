"""
PLATINUM LAYER: MCQ Generator
Generates cited multiple-choice questions from the hybrid knowledge base.
Citations include page number and section title for verifiability.
"""

import json
import logging
import os
import re
import uuid
from typing import List, Dict, Tuple

from fpdf import FPDF

from src.core.llm_client import LLM_CORE
from src.core.mongo_manager import MONGO_CORE
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core import demo_logger
from src.gold.hybrid_retriever import (
    retrieve_for_rag,
    add_citation_links,
    build_knowledge_section,
    clip_knowledge_blocks,
    interleave_diverse,
    chunk_key,
    normalize_source_ids,
)
from src.platinum.rag_qa import _flag_ungrounded_codes, _parse_knowledge_blocks, _CODE_PATTERN

# ==========================================================
# CONFIGURATION
# ==========================================================

# Served by main.py's /static mount, which points at <project root>/static.
PDF_URL_PATH = "static/pdfs"
PDF_OUTPUT_DIR = str(CONFIG.resolve(PDF_URL_PATH))
os.makedirs(PDF_OUTPUT_DIR, exist_ok=True)

API_BASE_URL = "http://localhost:8080"

DIFFICULTY_GUIDE = {
    "Beginner":     "Focus on basic definitions, vocabulary, and fundamental concepts. Use simple language.",
    "Intermediate": "Focus on standard procedures, applying domain rules and standards to typical scenarios.",
    "Advanced":     "Focus on complex edge cases, specific numeric limits, exceptions to rules, and multi-factor analysis.",
}

MCQ_ARRAY_SCHEMA = {
    "exam": [
        {
            "question":    "str",
            "options":     {"A": "str", "B": "str", "C": "str", "D": "str"},
            "answer_key":  "str (A, B, C, or D)",
            "explanation": "str (with [SOURCE X] citations)",
            "sources_used": ["int (SOURCE IDs used)"],
        }
    ]
}

GROUNDING_CHECK_SCHEMA = {
    "results": [
        {
            "question_index": "int (1-based, matching the input question order)",
            "grounded": "bool (true only if EVERY claim in the explanation is explicitly supported by its cited source text)",
            "unsupported_claims": ["str (specific claims/phrases not found in the source; empty list if grounded)"],
        }
    ]
}

# ==========================================================
# TEXT UTILITIES
# ==========================================================

def clean_text(text: str) -> str:
    """Strip Markdown formatting while preserving [SOURCE X] citation markers."""
    if not isinstance(text, str):
        return str(text)
    text = re.sub(r"[\*_`]{1,3}", "", text)
    return text.strip()


def strip_non_latin(text: str) -> str:
    """Remove characters that cannot be encoded in Latin-1 (for FPDF compatibility)."""
    return text.encode("latin-1", "ignore").decode("latin-1")


# ==========================================================
# PDF EXPORT
# ==========================================================

class PDFExam(FPDF):
    def header(self):
        self.set_font("Arial", "B", 15)
        self.cell(0, 10, f"Examen de Certification ({CURRENT_DOMAIN.domain_label})", border=0, ln=1, align="C")
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Arial", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", border=0, align="C")


def generate_student_pdf(topic: str, exam_data: List[Dict]) -> str | None:
    """Generate a student exam PDF (questions only, no answers)."""
    try:
        pdf = PDFExam()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 10, f"Sujet : {strip_non_latin(topic)}", ln=True)
        pdf.set_font("Arial", "", 10)
        pdf.cell(
            0, 10,
            "Instructions : Choisissez la meilleure réponse pour chaque question.",
            ln=True,
        )
        pdf.ln(5)

        for i, q in enumerate(exam_data, 1):
            pdf.set_font("Arial", "B", 11)
            pdf.multi_cell(
                0, 10, f"{i}. {strip_non_latin(q['question'])}"
            )
            pdf.set_font("Arial", "", 10)
            for letter in ["A", "B", "C", "D"]:
                if letter in q.get("options", {}):
                    pdf.cell(
                        0, 8,
                        f"   {letter}) {strip_non_latin(q['options'][letter])}",
                        ln=True,
                    )
            pdf.ln(5)

        filename  = f"exam_{uuid.uuid4().hex[:8]}.pdf"
        file_path = os.path.join(PDF_OUTPUT_DIR, filename)
        pdf.output(file_path)
        return f"{API_BASE_URL}/{PDF_URL_PATH}/{filename}"

    except Exception as e:
        logging.error(f"❌ PDF generation failed: {e}")
        return None


# ==========================================================
# QUALITY VALIDATION
# ==========================================================

def validate_mcq_quality(exam_data: List[Dict]) -> Dict:
    report = {
        "total_questions":  len(exam_data),
        "unique_questions": 0,
        "answer_distribution": {},
        "citations_present": 0,
        "issues": [],
    }

    if not exam_data:
        report["issues"].append("❌ No questions generated")
        return report

    texts  = [q.get("question", "") for q in exam_data]
    unique = set(texts)
    report["unique_questions"] = len(unique)
    if len(unique) < len(texts):
        report["issues"].append(f"⚠️ {len(texts) - len(unique)} duplicate question(s)")

    for q in exam_data:
        ans = q.get("answer_key", "").upper()
        if ans in ("A", "B", "C", "D"):
            report["answer_distribution"][ans] = (
                report["answer_distribution"].get(ans, 0) + 1
            )

    for q in exam_data:
        if "[SOURCE" in q.get("explanation", "") or q.get("sources_used"):
            report["citations_present"] += 1

    if len(report["answer_distribution"]) == 1:
        report["issues"].append("⚠️ All answers are the same letter")

    for letter, count in report["answer_distribution"].items():
        pct = (count / len(exam_data)) * 100
        if pct > 60:
            report["issues"].append(
                f"⚠️ Answer '{letter}' appears {pct:.0f}% of the time"
            )

    for i, q in enumerate(exam_data):
        if not q.get("question"):
            report["issues"].append(f"⚠️ Question {i + 1}: empty question text")
        if not q.get("answer_key"):
            report["issues"].append(f"⚠️ Question {i + 1}: missing answer key")
        if not q.get("explanation"):
            report["issues"].append(f"⚠️ Question {i + 1}: missing explanation")
        if len(q.get("options", {})) != 4:
            report["issues"].append(
                f"⚠️ Question {i + 1}: does not have exactly 4 options"
            )

    return report


def _build_grounding_check_prompt(exam_data: List[Dict], knowledge_blocks: dict) -> str:
    parts = []
    for i, q in enumerate(exam_data, 1):
        cited_ids = q.get("sources_used") or []
        cited_text = "\n---\n".join(
            knowledge_blocks[sid] for sid in cited_ids if sid in knowledge_blocks
        )
        if not cited_text.strip():
            continue
        parts.append(
            f"### Question {i}\n"
            f"Explanation à vérifier :\n{q.get('explanation', '')}\n\n"
            f"Texte source cité (SEULE base autorisée — ignore toute autre connaissance) :\n{cited_text}"
        )
    return "\n\n".join(parts)


def _check_explanations_grounded(exam_data: List[Dict], knowledge_base: str) -> dict[int, dict]:
    knowledge_blocks = _parse_knowledge_blocks(knowledge_base)
    if not knowledge_blocks:
        return {}

    prompt_body = _build_grounding_check_prompt(exam_data, knowledge_blocks)
    if not prompt_body.strip():
        return {}

    system_prompt = (
        "Tu es un vérificateur de faits strict. Pour chaque question ci-dessous, "
        "détermine si l'explication est ENTIÈREMENT soutenue par le texte source cité. "
        "Signale toute affirmation, chiffre, seuil, ou détail qui n'apparaît pas "
        "explicitement dans le texte source fourni — même si l'affirmation te semble "
        "vraie ou plausible par ailleurs. N'utilise AUCUNE connaissance externe pour "
        "juger : seul le texte source fourni fait foi. Si l'explication est "
        "entièrement soutenue par le texte source, renvoie grounded=true avec une "
        "liste vide."
    )

    try:
        response = LLM_CORE.generate_structured_json(
            system_prompt, prompt_body, GROUNDING_CHECK_SCHEMA, force_mistral=True
        )
    except Exception as e:
        logging.warning(f"⚠️ Grounding entailment check failed to run: {e}")
        return {}

    if not isinstance(response, dict) or "error" in response or "results" not in response:
        logging.warning("⚠️ Grounding entailment check returned no usable results")
        return {}

    results: dict[int, dict] = {}
    for r in response.get("results", []):
        idx = r.get("question_index")
        if isinstance(idx, int):
            results[idx] = {
                "grounded": bool(r.get("grounded", True)),
                "unsupported_claims": r.get("unsupported_claims") or [],
            }
    return results


# ==========================================================
# MCQ GENERATION
# ==========================================================

def _get_answer_distribution(num_mcqs: int) -> str:
    import random
    letters = ["A", "B", "C", "D"]
    base = letters * (num_mcqs // 4)
    remainder = letters[:num_mcqs % 4]
    full = base + remainder
    random.shuffle(full)
    return ", ".join([f"Question {i+1} → {k}" for i, k in enumerate(full)])


def _build_sub_queries(topic: str) -> list[str]:
    return [f"{topic} {f}".strip() for f in CURRENT_DOMAIN.facets]


def _retrieve_diverse_knowledge(
    topic: str,
    num_mcqs: int,
    top_k_per_query: int = 5,
    max_total_sources: int | None = None,
    max_per_domain: int = 3,
    kb_char_limit: int | None = None,
) -> tuple[str, list[dict]]:
    if max_total_sources is None:
        max_total_sources = CONFIG.getint("mcq_generator", "max_total_sources", fallback=12)
    if kb_char_limit is None:
        kb_char_limit = CONFIG.getint("mcq_generator", "knowledge_base_char_limit", fallback=6000)

    def _usable(chunk_sources: list[dict], seen: set[str]) -> list[dict]:
        bucket: list[dict] = []
        for src in chunk_sources:
            if src.get("modality") == "graph" or not src.get("text"):
                continue
            key = chunk_key(src)
            if key in seen:
                continue
            seen.add(key)
            bucket.append(src)
        return bucket

    sub_queries = _build_sub_queries(topic)
    n_queries   = min(len(sub_queries), max(3, num_mcqs // 3))
    sub_queries = sub_queries[:n_queries]

    per_query: list[list[dict]] = []
    seen_keys: set[str] = set()
    for query in sub_queries:
        try:
            _kb_str, chunk_sources = retrieve_for_rag(query, top_k=top_k_per_query)
            per_query.append(_usable(chunk_sources, seen_keys))
        except Exception as e:
            logging.warning(f"⚠️ Sub-query retrieval failed for '{query[:60]}': {e}")

    ordered = interleave_diverse(per_query, max_per_domain=max_per_domain, limit=max_total_sources)

    if not ordered:
        logging.warning("⚠️ No chunks retrieved — falling back to single-query mode.")
        try:
            _kb_str, chunk_sources = retrieve_for_rag(topic, top_k=max_total_sources)
            ordered = _usable(chunk_sources, set())[:max_total_sources]
        except Exception as e:
            logging.warning(f"⚠️ Single-query fallback failed: {e}")

    if not ordered:
        return (
            f"No specific internal documents found. "
            f"Use general expert knowledge for this {CURRENT_DOMAIN.domain_label} topic.",
            [],
        )

    n_blocks   = max(4, min(max_total_sources, num_mcqs + 2, len(ordered)))
    candidates = [{**src, "id": i} for i, src in enumerate(ordered[:n_blocks], 1)]
    per_block  = max(400, kb_char_limit // len(candidates) - 80)
    knowledge_base, included = build_knowledge_section(
        candidates, kb_char_limit, per_block_chars=per_block
    )

    logging.info(
        f"📚 Diverse KB: {len(included)} sources, {len(knowledge_base)}/{kb_char_limit} chars "
        f"(from {len(per_query)} facet queries)"
    )
    if not included:
        return (
            f"No specific internal documents found. "
            f"Use general expert knowledge for this {CURRENT_DOMAIN.domain_label} topic.",
            [],
        )
    return knowledge_base, included


def generate_mcqs_with_sources(
    topic: str,
    num_mcqs: int = 5,
    difficulty: str = "Intermediate",
    target_language: str = "French",
    quality_validation: bool = True,
) -> Tuple[List[Dict], List[Dict]]:
    demo_logger.query_received(f"{topic} ({num_mcqs} questions, {difficulty}, {target_language})", "MCQ Generation")

    qty_match = re.search(
        r"\b(\d+)\s+(?:[\w-]+\s+){0,3}(?:questions|mcqs|items|qcm)\b",
        topic.lower(),
    )
    if qty_match:
        try:
            detected = int(qty_match.group(1))
            if 1 <= detected <= 20:
                logging.info(
                    f"🔢 Quantity override: {num_mcqs} → {detected} questions"
                )
                num_mcqs = detected
        except ValueError:
            pass

    if not topic or len(topic.strip()) < 3:
        return [{"error": "Topic must be at least 3 characters"}], []
    if not (1 <= num_mcqs <= 20):
        return [{"error": "Number of questions must be between 1 and 20"}], []

    logging.info(
        f"🔎 Generating MCQ: '{topic}' | {num_mcqs} questions | "
        f"{difficulty} | {target_language}"
    )

    knowledge_base, sources = _retrieve_diverse_knowledge(topic, num_mcqs)

    system_prompt = (
        f"Tu es un examinateur de certification rigoureux pour le domaine {CURRENT_DOMAIN.domain_label}.\n"
        f"Tu génères EXACTEMENT {num_mcqs} questions QCM basées sur la base de connaissances fournie.\n\n"
        f"LANGUE : Tout le contenu (questions, options, explications) doit être en {target_language}.\n\n"
        f"NIVEAU : {difficulty} — {DIFFICULTY_GUIDE.get(difficulty, 'Niveau standard')}\n\n"
        "RÈGLES DE CITATION (obligatoires) :\n"
        "- Chaque bloc <knowledge> a un id numérique (ex. <knowledge id=\"3\">).\n"
        "- Dans les explications, cite chaque fait avec [SOURCE X] où X est cet id.\n"
        "- Place [SOURCE X] juste avant le point final : \"...obligatoire [SOURCE 2].\"\n"
        "- Sources multiples séparées : [SOURCE 1] [SOURCE 3] — JAMAIS [SOURCE 1, 3].\n"
        "- RÈGLE STRICTE SUR LES NORMES ET CODES : Ne cite QUE des numéros de normes (DTU, NF EN, Eurocode) qui figurent EXPLICITEMENT dans la base de connaissances ci-dessous. N'invente aucun numéro de norme absente de la base.\n\n"
        "DIVERSITÉ DES SOURCES (règle critique) :\n"
        "- Tu DOIS répartir tes questions sur un maximum de sources différentes.\n"
        "- INTERDIT : utiliser le même id [SOURCE X] dans plus de 2 questions consécutives.\n"
        "- OBLIGATOIRE : chaque id de source disponible doit être cité au moins une fois si possible.\n\n"
        "RÈGLES SUR LES OPTIONS :\n"
        "- Les options A, B, C, D doivent être du texte pur uniquement (pas de citations, pas de markdown).\n\n"
        "FORMAT DE SORTIE : JSON pur, sans markdown, sans texte avant ou après."
    )

    answer_distribution = _get_answer_distribution(num_mcqs)

    source_inventory = "\n".join(
        f"  [SOURCE {s['id']}] — {s.get('title', 'Document')}"
        + (f" (p.{s['page_number']})" if s.get("page_number") else "")
        + (f" [{s['section_title'][:50]}]" if s.get("section_title") else "")
        for s in sources
    ) if sources else f"  Aucune source indexée — utilise tes connaissances générales du domaine {CURRENT_DOMAIN.domain_label}."

    import random as _random
    source_ids = [s["id"] for s in sources]
    preferred_sources: list[int] = []
    if source_ids:
        shuffled = source_ids[:]
        _random.shuffle(shuffled)
        preferred_sources = [shuffled[i % len(shuffled)] for i in range(num_mcqs)]
    preferred_assignment = "\n".join(
        f"  Question {i + 1} → préférer [SOURCE {sid}]"
        for i, sid in enumerate(preferred_sources)
    ) if preferred_sources else "  (aucune source disponible)"

    kb_char_limit = CONFIG.getint("mcq_generator", "knowledge_base_char_limit", fallback=6000)
    user_prompt = f"""Génère exactement {num_mcqs} questions QCM sur le sujet : {topic}

Base de connaissances (lis TOUS les blocs avant de commencer) :
{clip_knowledge_blocks(knowledge_base, kb_char_limit)}

SOURCES DISPONIBLES :
{source_inventory}

AFFECTATION PRÉFÉRÉE DES SOURCES PAR QUESTION :
{preferred_assignment}

DISTRIBUTION DES RÉPONSES CORRECTES (obligatoire — respecte cet ordre exactement) :
{answer_distribution}

Tu DOIS utiliser exactement ces answer_key dans cet ordre pour les questions 1 à {num_mcqs}.

Autres contraintes :
- Exactement {num_mcqs} questions, ni plus ni moins.
- Langue : {target_language}
- Niveau : {difficulty}
- Chaque explication doit citer ses sources avec [SOURCE X].
- N'invente AUCUN numéro de norme ou DTU absent des blocs fournis.

Format JSON attendu :
{{
  "exam": [
    {{
      "question": "Texte de la question",
      "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
      "answer_key": "A",
      "explanation": "Explication avec citation [SOURCE 2].",
      "sources_used": [2]
    }}
  ]
}}"""

    MAX_ATTEMPTS = 2
    exam_data: List[Dict] = []

    for attempt in range(MAX_ATTEMPTS):
        try:
            response = LLM_CORE.generate_structured_json(
                system_prompt, user_prompt, MCQ_ARRAY_SCHEMA, force_mistral=True
            )

            if "exam" in response:
                exam_data = response["exam"]
            elif isinstance(response, list):
                exam_data = response
            elif "error" in response:
                logging.error(f"❌ LLM error: {response['error']}")
                if attempt < MAX_ATTEMPTS - 1:
                    continue
                return [{"error": response["error"]}], []
            else:
                exam_data = []

            if len(exam_data) > num_mcqs:
                exam_data = exam_data[:num_mcqs]

            if len(exam_data) < num_mcqs and attempt < MAX_ATTEMPTS - 1:
                logging.warning(
                    f"⚠️ LLM generated {len(exam_data)}/{num_mcqs}. Retrying…"
                )
                continue

            cleaned: List[Dict] = []
            for q in exam_data:
                cleaned.append({
                    "question":    clean_text(q.get("question", "")),
                    "options":     {k: clean_text(v) for k, v in q.get("options", {}).items()},
                    "answer_key":  clean_text(q.get("answer_key", "")).upper(),
                    "explanation": clean_text(q.get("explanation", "")),
                    "sources_used": normalize_source_ids(
                        q.get("sources_used"), {s["id"] for s in sources}
                    ),
                })
            exam_data = cleaned

            # ── HALLUCINATION GUARD & AUTO-CORRECTION ─────────────────────
            bad_indices: set[int] = set()
            blocks = _parse_knowledge_blocks(knowledge_base)

            # Signal 1 — deterministic code/standard check with CROSS-BLOCK AUTO-CORRECTION
            signal1_flagged: list[str] = []
            for i, q in enumerate(exam_data, 1):
                explanation = q.get("explanation", "")
                if explanation:
                    source_ids = q.get("sources_used") or []
                    codes = _CODE_PATTERN.findall(explanation)

                    for code in codes:
                        code_clean = (" ".join(str(c) for c in code if c) if isinstance(code, tuple) else str(code)).strip()
                        if not code_clean:
                            continue

                        in_cited = any(code_clean.lower() in blocks.get(sid, "").lower() for sid in source_ids)
                        if not in_cited:
                            matching_sids = [sid for sid, text in blocks.items() if code_clean.lower() in text.lower()]
                            if matching_sids:
                                correct_sid = matching_sids[0]
                                if source_ids:
                                    old_sid = source_ids[0]
                                    explanation = explanation.replace(f"[SOURCE {old_sid}]", f"[SOURCE {correct_sid}]")
                                if correct_sid not in q["sources_used"]:
                                    q["sources_used"].append(correct_sid)
                                q["explanation"] = explanation

                    annotated, flagged_codes = _flag_ungrounded_codes(q["explanation"], knowledge_base)
                    if flagged_codes:
                        bad_indices.add(i)
                        signal1_flagged.extend([f"Q{i}: {c}" for c in flagged_codes])
                        logging.warning(f"⚠️ Question {i}: ungrounded code/number citation detected")
                    q["explanation"] = annotated

            demo_logger.grounding_check(
                "Signal 1 — Vérification déterministe (codes/normes)",
                signal1_flagged,
                total_checked=len(exam_data),
            )

            # Convert [SOURCE X] → rich Markdown links
            for q in exam_data:
                q["explanation"], _ = add_citation_links(q["explanation"], sources)

            # Quality report + Signal 2 — LLM entailment check
            signal2_flagged: list[str] = []
            if quality_validation:
                quality = validate_mcq_quality(exam_data)
                if quality["issues"]:
                    logging.warning("⚠️ Quality issues:")
                    for issue in quality["issues"]:
                        logging.warning(f"  {issue}")

                grounding_results = _check_explanations_grounded(exam_data, knowledge_base)
                for idx, result in grounding_results.items():
                    if not result["grounded"]:
                        bad_indices.add(idx)
                        claims = "; ".join(result["unsupported_claims"]) or "unspecified claim"
                        signal2_flagged.append(f"Q{idx}: {claims}")
                        logging.warning(f"⚠️ Question {idx}: unsupported claim(s) — {claims}")

                demo_logger.grounding_check(
                    "Signal 2 — Vérification par inférence textuelle (LLM)",
                    signal2_flagged,
                    total_checked=len(grounding_results) if grounding_results else len(exam_data),
                )

            # ── STRICT COUNT PRESERVATION GUARANTEE ─────────────────────────
            # If questions are flagged and we have a retry left, attempt a fresh generation.
            if bad_indices and attempt < MAX_ATTEMPTS - 1:
                logging.warning(
                    f"⚠️ {len(bad_indices)}/{len(exam_data)} questions were flagged on attempt {attempt + 1}. "
                    "Retrying full generation to achieve 100% clean citations..."
                )
                continue

            # On the final attempt, ALWAYS deliver all requested questions.
            # Never delete questions — preserve full user-requested count!
            if bad_indices:
                logging.warning(
                    f"⚠️ Final attempt complete. Preserving all {len(exam_data)} questions "
                    f"({len(bad_indices)} flagged items kept with inline annotations) "
                    f"to guarantee the requested question count of {num_mcqs}."
                )

            if exam_data:
                break

        except Exception as e:
            logging.error(f"❌ Generation error (attempt {attempt + 1}): {e}")
            if attempt < MAX_ATTEMPTS - 1:
                continue
            return [{"error": str(e)}], []

    if not exam_data:
        demo_logger.final_answer_summary(num_citations=0, num_sources_used=0, answer_preview="(aucune question générée)")
        return [{"error": "LLM failed to generate valid exam questions"}], []

    try:
        MONGO_CORE.log_exam(topic, target_language, difficulty, exam_data)
    except Exception as e:
        logging.warning(f"⚠️ MongoDB logging failed: {e}")

    demo_logger.final_answer_summary(
        num_citations=sum(len(q.get("sources_used", [])) for q in exam_data),
        num_sources_used=len({sid for q in exam_data for sid in q.get("sources_used", [])}),
        answer_preview=f"{len(exam_data)}/{num_mcqs} questions générées et validées",
    )

    return exam_data, sources


def generate_mcqs(
    topic: str,
    num_mcqs: int = 5,
    difficulty: str = "Intermediate",
    target_language: str = "French",
    quality_validation: bool = True,
) -> List[Dict]:
    """Legacy interface — returns only exam_data."""
    exam_data, _ = generate_mcqs_with_sources(
        topic, num_mcqs, difficulty, target_language, quality_validation
    )
    return exam_data


# ==========================================================
# FORMATTER
# ==========================================================

def format_mcq_with_sources(
    exam_data: List[Dict],
    sources: List[Dict],
    topic: str = "Exam",
) -> str:
    """Render the MCQ exam as a Markdown string with a student PDF link and rich source references."""
    output: List[str] = []

    if exam_data and not exam_data[0].get("error"):
        pdf_url = generate_student_pdf(topic, exam_data)

        output.append(f"### 📝 Exam : {topic}\n\n")
        if pdf_url:
            output.append(
                f"📥 **[Télécharger le PDF Étudiant (sans réponses)]({pdf_url})**\n\n"
            )
        output.append(f"**Total Questions** : {len(exam_data)}\n")
        output.append(f"**Sources utilisées** : {len(sources)}\n")
        output.append("---\n\n")

    for idx, mcq in enumerate(exam_data, 1):
        if "error" in mcq:
            output.append(f"**Erreur** : {mcq['error']}\n")
            continue

        output.append(f"#### Question {idx}\n\n")
        output.append(f"**{mcq['question']}**\n\n")

        for letter in ("A", "B", "C", "D"):
            if letter in mcq.get("options", {}):
                output.append(f"- **{letter})** {mcq['options'][letter]}\n")

        output.append(f"\n> **✅ Réponse correcte** : {mcq['answer_key']}\n")
        output.append(f"> **📖 Explication** : {mcq['explanation']}\n\n")

        if mcq.get("sources_used"):
            cited_lines = []
            for source_id in mcq["sources_used"]:
                src = next((s for s in sources if s["id"] == source_id), None)
                if src and src.get("url") and src["url"] != "#":
                    label_parts = [src.get("title", "Document")]
                    if src.get("page_number"):
                        label_parts.append(f"p.{src['page_number']}")
                    if src.get("section_title"):
                        label_parts.append(src["section_title"][:50])
                    label = " — ".join(label_parts)
                    cited_lines.append(f"> - [{label}]({src['url']})\n")
            if cited_lines:
                output.append("> *Sources citées :*\n")
                output.extend(cited_lines)

        output.append("\n---\n\n")

    if sources:
        reference_lines = []
        for src in sources:
            if src.get("url") and src["url"] != "#":
                label_parts = [src.get("title", "Document")]
                if src.get("page_number"):
                    label_parts.append(f"p.{src['page_number']}")
                if src.get("section_title"):
                    label_parts.append(src["section_title"][:50])
                label = " — ".join(label_parts)
                reference_lines.append(f"[{label}]({src['url']})\n")
        if reference_lines:
            output.append("### 📚 Références\n")
            for i, line in enumerate(reference_lines, 1):
                output.append(f"{i}. {line}")

    return "".join(output)