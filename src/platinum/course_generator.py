"""
PLATINUM LAYER: Enhanced Course Generator (Agent 3)

Generates a complete, pedagogically structured course from a knowledge base.
Now passes section/page citation data through to the Word and Markdown exports.
"""

import json
import logging
import re

from src.core.llm_client import LLM_CORE
from src.core.domain_profile import CURRENT_DOMAIN
from src.core import demo_logger
from src.gold.hybrid_retriever import clip_knowledge_blocks, normalize_source_ids
# Reused rather than redefined — same pattern rag_qa.py's grounding check
# and the graph-contribution evaluation already rely on, so "what counts
# as a technical code worth verifying" stays defined in exactly one
# place. No circular import risk: rag_qa.py imports from hybrid_retriever,
# llm_client, config_loader, domain_profile, and demo_logger only.
from src.platinum.rag_qa import _CODE_PATTERN

# ==========================================================
# JSON SCHEMAS
# ==========================================================

# Call 1: lightweight outline schema
OUTLINE_SCHEMA = {
    "course_title":    "str",
    "description":     "str",
    "target_audience": "str",
    "chapters": [
        {
            "chapter_number":      "int",
            "title":               "str",
            "description":         "str",
            "learning_objectives": ["str"],
        }
    ],
}

# Call 2: detailed content for ALL chapters at once
FULL_DETAIL_SCHEMA = {
    "chapters": [
        {
            "chapter_number": "int",
            "subchapters": [
                {
                    "subchapter_number":  "str",
                    "title":              "str",
                    "content_to_cover":   ["str"],
                    "practical_elements": ["str"],
                    "estimated_duration": "str",
                    "sources_used":       ["int (SOURCE IDs this subchapter actually drew from)"],
                }
            ],
        }
    ],
}

# ==========================================================
# GROUNDING CHECK
# ==========================================================
# Course generation produces no continuous cited prose the way rag_qa.py
# and mcq_generator.py do -- FULL_DETAIL_SCHEMA's subchapters are lists
# of bullet-point strings (content_to_cover, practical_elements), not
# text tagged with inline [SOURCE X] markers per claim. Rather than
# restructure generation into cited prose (a much larger change touching
# the prompt, schema, and the Word/PDF/Markdown export functions), each
# subchapter instead declares which source IDs it drew from as a whole
# (sources_used, mirroring mcq_generator.py's per-question field), and
# this check verifies a cited code against ONLY those declared sources'
# text -- narrower and more meaningful than checking against the entire
# knowledge base, though still coarser than a true per-sentence check,
# since it can't catch a real code correctly drawn from one of the
# declared sources but describing something the specific bullet doesn't
# actually say. A subchapter that declares no sources at all (a
# prompt-compliance gap, not necessarily a fabrication) falls back to
# the coarser whole-knowledge-base check rather than being auto-flagged.

def _build_source_texts_by_id(sources: list[dict]) -> dict[int, str]:
    """Maps each source's id to its citable text, so the grounding check
    can verify a code against the SPECIFIC sources a subchapter claims
    to have used, rather than the whole knowledge base."""
    # Title AND text: the title can legitimately carry a code ("DTU 21 ..."),
    # but the body is what a subchapter's bullets are actually drawn from.
    # (This used to be the title alone, so nearly every code declared against
    # a source was flagged as "absent" regardless of the source's content.)
    return {
        s["id"]: f"{s.get('title') or ''}\n{s.get('text') or ''}"
        for s in sources
        if s.get("id") is not None
    }


def _extract_course_texts(course_structure: dict) -> list[tuple[str, str, list[int]]]:
    """Returns [(location_label, text, sources_used), ...] for every
    bullet-point string in the generated course, paired with whichever
    source IDs that bullet's subchapter declared."""
    texts: list[tuple[str, str, list[int]]] = []
    for chapter in course_structure.get("chapters", []):
        chap_num = chapter.get("chapter_number", "?")
        for sub in chapter.get("subchapters", []):
            sub_num = sub.get("subchapter_number", "?")
            location = f"Chapitre {chap_num}, sous-chapitre {sub_num}"
            sources_used = sub.get("sources_used") or []
            for bullet in (sub.get("content_to_cover") or []):
                if isinstance(bullet, str):
                    texts.append((location, bullet, sources_used))
            for bullet in (sub.get("practical_elements") or []):
                if isinstance(bullet, str):
                    texts.append((location, bullet, sources_used))
    return texts


def _check_course_code_grounding(
    course_structure: dict, knowledge_base: str, sources: list[dict]
) -> tuple[list[str], int]:
    """Returns (flagged_descriptions, total_codes_checked)."""
    source_texts_by_id = _build_source_texts_by_id(sources)
    knowledge_base_lower = knowledge_base.lower()

    flagged: list[str] = []
    total = 0
    for location, text, sources_used in _extract_course_texts(course_structure):
        for code in _CODE_PATTERN.findall(text):
            total += 1
            code_clean = code.strip()

            if sources_used:
                combined = " ".join(
                    source_texts_by_id.get(sid, "") for sid in sources_used
                ).lower()
                grounded = code_clean.lower() in combined
                scope = f"sources déclarées {sources_used}"
            else:
                grounded = code_clean.lower() in knowledge_base_lower
                scope = "toute la base (aucune source déclarée)"

            if not grounded:
                flagged.append(f"{location} : \"{code_clean}\" absent de ({scope})")

    return flagged, total


# ==========================================================
# SOURCE REFERENCES (per-subchapter line + final list)
# ==========================================================
# Ids in these lines are the SAME ids the knowledge-base blocks and the
# model's declared sources_used use, so a reader can match a subchapter's
# "[3]" to entry [3] of the reference list. The reference list contains only
# sources some subchapter actually cites (falling back to everything offered
# if none declared any), not every chunk that was retrieved.

def _sources_by_id(sources: list[dict]) -> dict[int, dict]:
    return {s["id"]: s for s in (sources or []) if s.get("id") is not None}


def _source_label(src: dict, with_section: bool = True) -> str:
    parts = [src.get("title") or src.get("doc_id") or "Source inconnue"]
    if src.get("page_number"):
        parts.append(f"p.{src['page_number']}")
    if with_section and src.get("section_title"):
        parts.append(src["section_title"][:50])
    return " — ".join(parts)


def _cited_source_ids(course_structure: dict) -> set[int]:
    return {
        sid
        for ch in course_structure.get("chapters", [])
        for sub in ch.get("subchapters", [])
        for sid in (sub.get("sources_used") or [])
        if isinstance(sid, int)
    }


def _subchapter_sources_line(sub: dict, by_id: dict[int, dict]) -> str:
    entries = [
        f"[{sid}] {_source_label(by_id[sid], with_section=False)}"
        for sid in (sub.get("sources_used") or [])
        if sid in by_id
    ]
    return ("Sources : " + " ; ".join(entries)) if entries else ""


def _reference_sources(course_structure: dict, sources: list[dict]) -> list[dict]:
    by_id = _sources_by_id(sources)
    cited = [by_id[i] for i in sorted(_cited_source_ids(course_structure)) if i in by_id]
    return cited if cited else list(sources or [])


# ==========================================================
# DETAIL-RESPONSE SANITIZATION
# ==========================================================
# FULL_DETAIL_SCHEMA's *top-level* keys are checked by
# generate_structured_json (via expected_keys), but nothing validates the
# TYPES nested inside "chapters" — a chapter that is a plain string, or a
# subchapter whose content_to_cover/practical_elements came back as a bare
# string instead of a list, previously reached the merge loop below and
# crashed the whole course (surfaced as e.g. "'str' object has no
# attribute 'get'" or, downstream in the grounding check, "expected
# string or bytes-like object"). Observed specifically with a smaller
# substitute generation model (see chap. validation, gap-reasoning
# evaluation) standing in for the model this schema was designed against.
# This normalizes the response so malformed entries are DROPPED with a
# loud warning rather than crashing — a dropped chapter falls through to
# the existing "no details for this chapter" fallback further down, and a
# dropped subchapter simply isn't included, exactly as if the model had
# produced fewer of them.

def _sanitize_detail_response(details: dict) -> dict:
    clean_chapters = []
    for ch in details.get("chapters", []):
        if not isinstance(ch, dict):
            logging.warning(f"⚠️ Dropping malformed chapter entry (not an object): {ch!r:.80}")
            continue

        num = ch.get("chapter_number")
        raw_subs = ch.get("subchapters", [])
        if not isinstance(raw_subs, list):
            logging.warning(f"⚠️ Chapter {num}: 'subchapters' is not a list — treating as empty")
            raw_subs = []

        clean_subs = []
        for sub in raw_subs:
            if not isinstance(sub, dict):
                logging.warning(f"⚠️ Chapter {num}: dropping malformed subchapter entry: {sub!r:.80}")
                continue

            def _as_str_list(value, field_name):
                if isinstance(value, list):
                    return [v for v in value if isinstance(v, str)]
                if isinstance(value, str):
                    logging.warning(
                        f"⚠️ Chapter {num}, subchapter {sub.get('subchapter_number', '?')}: "
                        f"'{field_name}' was a string, not a list — wrapping it"
                    )
                    return [value]
                return []

            sub = dict(sub)
            sub["content_to_cover"] = _as_str_list(sub.get("content_to_cover"), "content_to_cover")
            sub["practical_elements"] = _as_str_list(sub.get("practical_elements"), "practical_elements")
            sub["sources_used"] = normalize_source_ids(sub.get("sources_used"))
            clean_subs.append(sub)

        clean_chapters.append({**ch, "subchapters": clean_subs})

    return {**details, "chapters": clean_chapters}


# ==========================================================
# COURSE GENERATOR
# ==========================================================

class EnhancedCourseGeneratorAgent:
    """
    Generates a complete course structure in two LLM calls:
      Call 1 — Lightweight outline (titles, descriptions, objectives) via Mistral
      Call 2 — Full subchapter detail for all chapters in one shot via Mistral
    """

    def __init__(
        self,
        min_chapters: int = 5,
        quality_validation: bool = True,
        outline_kb_chars: int = 6000,
        detail_kb_chars: int = 7000,
    ):
        self.course_structure:   dict | None = None
        self.min_chapters        = min_chapters
        self.quality_validation  = quality_validation
        # How much of the knowledge base each call sees (previously
        # hardcoded as knowledge_base[:6000] / [:7000]).
        self.outline_kb_chars    = outline_kb_chars
        self.detail_kb_chars     = detail_kb_chars

    # ------------------------------------------------------------------
    # PUBLIC
    # ------------------------------------------------------------------

    def generate_course(
        self,
        subject: str,
        knowledge_base: str,
        sources: list[dict],
    ) -> dict:
        """
        2-call approach:
          Call 1 — outline (titles, descriptions, objectives) — lightweight, fast
          Call 2 — all subchapter details in one shot — focused on depth

        Total: 2 LLM calls vs. the old 1+N approach.
        ~45-60s vs. 2-4 min. Depth comparable to individual chapter calls.
        """
        logging.info(f"📚 Generating course outline for '{subject}'…")

        # What each call actually sees: whole blocks only. The inventory
        # below lists exactly the sources whose block is inside the detail
        # window, so the model is never asked to cite text it can't read.
        outline_kb = clip_knowledge_blocks(knowledge_base, self.outline_kb_chars)
        detail_kb = clip_knowledge_blocks(knowledge_base, self.detail_kb_chars)
        visible_ids = {int(i) for i in re.findall(r'<knowledge id="(\d+)"', detail_kb)}
        usable_sources = [s for s in (sources or []) if s.get("id") in visible_ids]

        # ── CALL 1: Outline ───────────────────────────────────────────────
        outline_system = (
            f"Tu es un expert en conception pédagogique spécialisé dans le domaine "
            f"{CURRENT_DOMAIN.domain_label}.\n"
            f"Tu génères un plan de cours structuré en {CURRENT_DOMAIN.target_lang}.\n"
            f"Le cours DOIT contenir entre {self.min_chapters} et 8 chapitres.\n"
            "Chaque chapitre doit avoir un titre unique, une description de 2-3 phrases, "
            "et 3 à 5 objectifs pédagogiques commençant par des verbes d'action.\n"
            "Base-toi sur la base de connaissances fournie.\n"
            "FORMAT : un seul objet JSON valide, sans markdown, sans texte avant ou après."
        )
        outline_prompt = (
            f"Sujet : {subject}\n\n"
            f"Base de connaissances :\n{outline_kb}\n\n"
            f"Génère un plan de cours avec {self.min_chapters} à 8 chapitres.\n"
            "Retourne UNIQUEMENT l'objet JSON."
        )

        outline = None
        for attempt in range(2):
            resp = LLM_CORE.generate_structured_json(
                outline_system, outline_prompt, OUTLINE_SCHEMA, force_mistral=True
            )
            if "error" not in resp and resp.get("chapters"):
                outline = resp
                break
            logging.warning(f"⚠️ Outline attempt {attempt+1} failed: {resp.get('error', 'no chapters')}")

        if not outline:
            logging.error("❌ Outline generation failed — using fallback")
            outline = {
                "course_title": f"Cours sur {subject}",
                "description": f"Formation technique {CURRENT_DOMAIN.domain_label} sur : {subject}.",
                "target_audience": f"Professionnels du domaine {CURRENT_DOMAIN.domain_label}.",
                "chapters": [
                    {"chapter_number": i+1, "title": f"Chapitre {i+1}",
                     "description": f"Contenu {i+1}.", "learning_objectives": []}
                    for i in range(self.min_chapters)
                ],
            }

        logging.info(f"✅ Outline: {len(outline['chapters'])} chapters. Generating details…")

        # ── CALL 2: All subchapter details in one shot ────────────────────
        # Build a compact chapter list for the prompt so Mistral knows what to detail
        chapter_list = "\n".join(
            f"{ch.get('chapter_number', i+1)}. {ch.get('title', f'Chapitre {i+1}')} — {ch.get('description', '')[:80]}"
            for i, ch in enumerate(outline["chapters"])
        )

        detail_system = (
            f"Tu es un expert en conception pédagogique {CURRENT_DOMAIN.domain_label}.\n"
            "Tu génères le contenu détaillé de TOUS les sous-chapitres d'un cours en une seule réponse.\n"
            f"Tu réponds en {CURRENT_DOMAIN.target_lang}.\n\n"
            "Pour chaque chapitre, génère 3 à 5 sous-chapitres.\n"
            "Pour chaque sous-chapitre :\n"
            "- title : titre précis et descriptif (OBLIGATOIRE — jamais vide ou 'Sans titre')\n"
            "- content_to_cover : liste de 4 à 6 points de contenu détaillés et techniques\n"
            "- practical_elements : liste de 2 à 3 activités pratiques concrètes\n"
            "- estimated_duration : durée réaliste (ex: '1h30', '45 minutes')\n"
            "- sources_used : liste des identifiants [SOURCE X] de la base de connaissances "
            "que tu as réellement utilisés pour ce sous-chapitre (voir SOURCES DISPONIBLES "
            "ci-dessous). Indique TOUTES les sources dont tu t'es servi, pas une seule — "
            "liste vide uniquement si le sous-chapitre ne s'appuie sur aucune source "
            "spécifique.\n\n"
            "Le contenu doit être PRÉCIS et TECHNIQUE — pas des généralités.\n"
            "Chaque bloc <knowledge id=\"X\"> de la base de connaissances correspond à [SOURCE X] ; "
            "ne déclare dans sources_used que des identifiants de la liste SOURCES DISPONIBLES.\n"
            "Base-toi sur la base de connaissances fournie.\n"
            "FORMAT : un seul objet JSON valide, sans markdown, sans texte avant ou après."
        )
        source_inventory = "\n".join(
            f"  [SOURCE {s['id']}] — {_source_label(s)}"
            for s in usable_sources
        ) if usable_sources else "  Aucune source indexée."
        detail_prompt = (
            f"Sujet du cours : {subject}\n\n"
            f"Base de connaissances :\n{detail_kb}\n\n"
            f"SOURCES DISPONIBLES :\n{source_inventory}\n\n"
            f"Chapitres à détailler :\n{chapter_list}\n\n"
            "Génère les sous-chapitres détaillés pour TOUS ces chapitres.\n"
            "N'oublie pas de renseigner sources_used pour chaque sous-chapitre.\n"
            "Retourne UNIQUEMENT l'objet JSON avec la clé 'chapters'."
        )

        details = None
        for attempt in range(2):
            resp = LLM_CORE.generate_structured_json(
                detail_system, detail_prompt, FULL_DETAIL_SCHEMA, force_mistral=True
            )
            if "error" not in resp and resp.get("chapters"):
                details = _sanitize_detail_response(resp)
                break
            logging.warning(f"⚠️ Detail attempt {attempt+1} failed: {resp.get('error', 'no chapters')}")

        # ── Merge outline + details ───────────────────────────────────────
        # details["chapters"] is now guaranteed (by _sanitize_detail_response)
        # to contain only well-formed chapter dicts, so this loop can no
        # longer crash on a malformed response from a weaker model — a
        # malformed chapter/subchapter was dropped there and simply falls
        # through to the "no details for this chapter" fallback below,
        # same as a genuinely missing chapter always has.
        detail_map = {}
        if details:
            for ch in details.get("chapters", []):
                num = ch.get("chapter_number")
                if num:
                    detail_map[num] = ch.get("subchapters", [])

        merged_chapters = []
        for i, ch in enumerate(outline["chapters"]):
            num = ch.get("chapter_number", i+1)
            subchapters = detail_map.get(num, [])

            # Fallback subchapters if detail call failed for this chapter
            if not subchapters:
                logging.warning(f"⚠️ No details for chapter {num} — using minimal subchapter")
                subchapters = [{
                    "subchapter_number": f"{num}.1",
                    "title": f"Introduction à {ch.get('title', f'Chapitre {num}')}",
                    "content_to_cover": ["Définitions et concepts de base", "Contexte réglementaire", "Enjeux pratiques"],
                    "practical_elements": ["Étude de cas", "Exercice pratique"],
                    "estimated_duration": "1h",
                    "sources_used": [],
                }]

            # Declared sources must be ones the model could actually see;
            # coerce "3" / "[SOURCE 3]" to 3 and drop invented ids, so the
            # exports and the grounding check never point at a phantom source.
            for sub in subchapters:
                declared = sub.get("sources_used") or []
                valid = normalize_source_ids(declared, visible_ids)
                if len(valid) != len(declared):
                    logging.warning(
                        f"⚠️ Chapter {num}: dropped unknown source id(s) from "
                        f"sources_used {declared} -> {valid}"
                    )
                sub["sources_used"] = valid

            merged_chapters.append({
                **ch,
                "chapter_number": num,
                "subchapters": subchapters,
                "estimated_duration": f"{len(subchapters)}h",
            })

        result = {
            "course_title":    outline.get("course_title", f"Cours sur {subject}"),
            "description":     outline.get("description", ""),
            "target_audience": outline.get("target_audience", ""),
            "total_chapters":  len(merged_chapters),
            "chapters":        merged_chapters,
            "generation_metadata": {
                "subject":        subject,
                "total_sources":  len(usable_sources),
                "two_call":       True,
                "detail_success": details is not None,
            },
        }

        self.course_structure = result
        logging.info(
            f"✅ Course complete: {len(merged_chapters)} chapters, "
            f"detail_success={details is not None}"
        )

        flagged_codes, total_codes_checked = _check_course_code_grounding(result, detail_kb, usable_sources)
        demo_logger.grounding_check(
            "Vérification déterministe des codes/normes citées (cours)",
            flagged_codes,
            total_checked=total_codes_checked,
        )

        return result

    def export_to_markdown(self, output_path: str, sources: list[dict] | None = None):
        if not self.course_structure:
            logging.warning("No course structure to export.")
            return

        lines: list[str] = []
        cs = self.course_structure
        by_id = _sources_by_id(sources or [])

        lines.append(f"# {cs.get('course_title', f'Cours {CURRENT_DOMAIN.domain_label}')}\n")
        lines.append(f"**Description :** {cs.get('description', '')}\n")
        lines.append(f"**Public cible :** {cs.get('target_audience', '')}\n")
        lines.append(f"**Nombre de chapitres :** {cs.get('total_chapters', 0)}\n")
        lines.append("---\n")

        for ch_idx, ch in enumerate(cs.get("chapters", []), 1):
            lines.append(f"\n## Chapitre {ch_idx} : {ch.get('title', f'Chapitre {ch_idx}')}\n")
            lines.append(f"{ch.get('description', '')}\n")

            if ch.get("learning_objectives"):
                lines.append("\n**Objectifs d'apprentissage :**")
                for obj in ch.get("learning_objectives", []):
                    lines.append(f"- {obj}")
                lines.append("")

            for sub_idx, sub in enumerate(ch.get("subchapters", []), 1):
                lines.append(f"\n### {ch_idx}.{sub_idx} — {sub.get('title', 'Sans titre')}\n")
                if sub.get("content_to_cover"):
                    lines.append("**Contenu à couvrir :**")
                    for item in sub.get("content_to_cover", []):
                        lines.append(f"- {item}")
                    lines.append("")
                if sub.get("practical_elements"):
                    lines.append("**Éléments pratiques :**")
                    for item in sub.get("practical_elements", []):
                        lines.append(f"- {item}")
                    lines.append("")
                src_line = _subchapter_sources_line(sub, by_id)
                if src_line:
                    lines.append(f"*{src_line}*\n")

            lines.append("---")

        references = _reference_sources(cs, sources or [])
        if references:
            lines.append("\n## Sources et références\n")
            for src in references:
                entry = f"- **[{src.get('id')}]** {_source_label(src)}"
                url = src.get("url") or ""
                if url.startswith("http"):
                    entry += f" — <{url}>"
                lines.append(entry)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logging.info(f"   Markdown exported to: {output_path}")

    # ------------------------------------------------------------------
    # PDF EXPORT
    # ------------------------------------------------------------------

    def export_to_pdf(self, output_path: str, sources: list[dict]) -> None:
        """
        Export the course to a clean PDF using fpdf2.
        Same approach as MCQ's generate_student_pdf — pure Python, no dependencies.
        """
        from fpdf import FPDF

        def _safe(text: str) -> str:
            """Strip characters that cannot be encoded in Latin-1."""
            if not isinstance(text, str):
                text = str(text)
            return text.encode("latin-1", "ignore").decode("latin-1")

        if not self.course_structure:
            logging.warning("No course structure to export as PDF.")
            return

        cs = self.course_structure
        by_id = _sources_by_id(sources)

        class CoursePDF(FPDF):
            def header(self):
                self.set_font("Arial", "B", 10)
                self.set_text_color(2, 128, 144)  # primary color
                self.cell(0, 8, _safe(cs.get("course_title", f"Cours {CURRENT_DOMAIN.domain_label}")), ln=True, align="C")
                self.set_draw_color(2, 128, 144)
                self.line(10, self.get_y(), 200, self.get_y())
                self.ln(3)

            def footer(self):
                self.set_y(-13)
                self.set_font("Arial", "I", 8)
                self.set_text_color(128, 128, 128)
                self.cell(0, 8, f"Page {self.page_no()}", align="C")

        pdf = CoursePDF()
        pdf.set_auto_page_break(auto=True, margin=18)
        pdf.add_page()

        # ── Cover ────────────────────────────────────────────────────────
        pdf.set_font("Arial", "B", 20)
        pdf.set_text_color(2, 128, 144)
        pdf.ln(10)
        pdf.multi_cell(0, 12, _safe(cs.get("course_title", f"Cours {CURRENT_DOMAIN.domain_label}")), align="C")
        pdf.ln(4)

        pdf.set_font("Arial", "", 11)
        pdf.set_text_color(60, 60, 60)
        pdf.multi_cell(0, 7, _safe(cs.get("description", "")), align="C")
        pdf.ln(3)

        pdf.set_font("Arial", "I", 10)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 7, _safe(f"Public cible : {cs.get('target_audience', '')}"), ln=True, align="C")
        pdf.cell(0, 7, _safe(f"Nombre de chapitres : {cs.get('total_chapters', 0)}"), ln=True, align="C")
        pdf.ln(6)
        pdf.set_draw_color(2, 200, 154)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())

        # ── Table of contents ────────────────────────────────────────────
        pdf.add_page()
        pdf.set_font("Arial", "B", 14)
        pdf.set_text_color(2, 128, 144)
        pdf.cell(0, 10, "Table des matières", ln=True)
        pdf.ln(2)

        for ch_idx, ch in enumerate(cs.get("chapters", []), 1):
            pdf.set_font("Arial", "B", 10)
            pdf.set_text_color(40, 40, 40)
            ch_title = _safe(f"{ch_idx}. {ch.get('title', f'Chapitre {ch_idx}')}")
            pdf.cell(0, 7, ch_title, ln=True)
            for sub_idx, sub in enumerate(ch.get("subchapters", []), 1):
                pdf.set_font("Arial", "", 9)
                pdf.set_text_color(80, 80, 80)
                sub_title = _safe(f"   {ch_idx}.{sub_idx}  {sub.get('title', 'Sans titre')}")
                pdf.cell(0, 6, sub_title, ln=True)

        # ── Chapter content ──────────────────────────────────────────────
        for ch_idx, ch in enumerate(cs.get("chapters", []), 1):
            pdf.add_page()

            # Chapter heading
            pdf.set_fill_color(2, 128, 144)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Arial", "B", 13)
            heading = _safe(f"Chapitre {ch_idx} : {ch.get('title', f'Chapitre {ch_idx}')}")
            pdf.cell(0, 10, heading, ln=True, fill=True)
            pdf.ln(3)

            # Description
            pdf.set_font("Arial", "", 10)
            pdf.set_text_color(40, 40, 40)
            pdf.multi_cell(0, 6, _safe(ch.get("description", "")))
            pdf.ln(2)

            # Learning objectives
            if ch.get("learning_objectives"):
                pdf.set_font("Arial", "B", 10)
                pdf.set_text_color(2, 168, 150)
                pdf.cell(0, 7, "Objectifs d'apprentissage :", ln=True)
                pdf.set_font("Arial", "", 9)
                pdf.set_text_color(40, 40, 40)
                for obj in ch.get("learning_objectives", []):
                    pdf.multi_cell(0, 6, _safe(f"  • {obj}"))
                pdf.ln(2)

            # Subchapters
            for sub_idx, sub in enumerate(ch.get("subchapters", []), 1):
                pdf.set_font("Arial", "B", 10)
                pdf.set_text_color(2, 128, 144)
                sub_heading = _safe(f"{ch_idx}.{sub_idx} — {sub.get('title', 'Sans titre')}")
                pdf.cell(0, 8, sub_heading, ln=True)

                if sub.get("content_to_cover"):
                    pdf.set_font("Arial", "B", 9)
                    pdf.set_text_color(60, 60, 60)
                    pdf.cell(0, 6, "Contenu à couvrir :", ln=True)
                    pdf.set_font("Arial", "", 9)
                    for item in sub.get("content_to_cover", []):
                        pdf.multi_cell(0, 5, _safe(f"    – {item}"))

                if sub.get("practical_elements"):
                    pdf.set_font("Arial", "B", 9)
                    pdf.set_text_color(60, 60, 60)
                    pdf.cell(0, 6, "Elements pratiques :", ln=True)
                    pdf.set_font("Arial", "", 9)
                    for item in sub.get("practical_elements", []):
                        pdf.multi_cell(0, 5, _safe(f"    – {item}"))

                src_line = _subchapter_sources_line(sub, by_id)
                if src_line:
                    pdf.set_font("Arial", "I", 8)
                    pdf.set_text_color(2, 128, 144)
                    pdf.multi_cell(0, 4.5, _safe(f"  {src_line}"))

                if sub.get("estimated_duration"):
                    pdf.set_font("Arial", "I", 8)
                    pdf.set_text_color(120, 120, 120)
                    pdf.cell(0, 5, _safe(f"  Durée estimée : {sub['estimated_duration']}"), ln=True)
                pdf.ln(2)

        # ── Sources ──────────────────────────────────────────────────────
        references = _reference_sources(cs, sources)
        if references:
            pdf.add_page()
            pdf.set_font("Arial", "B", 13)
            pdf.set_text_color(2, 128, 144)
            pdf.cell(0, 10, "Sources et références", ln=True)
            pdf.ln(2)
            for src in references:
                pdf.set_font("Arial", "B", 9)
                pdf.set_text_color(40, 40, 40)
                pdf.multi_cell(0, 5, _safe(f"[{src.get('id')}] {_source_label(src)}"))
                url = src.get("url") or ""
                if url.startswith("http"):
                    pdf.set_font("Arial", "I", 8)
                    pdf.set_text_color(0, 100, 200)
                    pdf.multi_cell(0, 5, _safe(f"   {url}"))
                pdf.ln(1)

        pdf.output(output_path)
        logging.info(f"   PDF exported to: {output_path}")

    # ------------------------------------------------------------------
    # WORD EXPORT
    # ------------------------------------------------------------------

    def export_to_word(self, output_path: str, sources: list[dict]):
        """Export the course to a professionally formatted Word document."""
        from docx import Document
        from docx.shared import Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        if not self.course_structure:
            logging.warning("No course structure to export.")
            return

        logging.info("   Generating Word document…")
        cs  = self.course_structure
        by_id = _sources_by_id(sources)
        doc = Document()

        # Default font
        style      = doc.styles["Normal"]
        style.font.name = "Calibri"
        style.font.size = Pt(11)

        # Cover
        title_para = doc.add_heading(cs.get("course_title", f"Cours {CURRENT_DOMAIN.domain_label}"), level=0)
        title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph()

        for label, value in [
            ("Description",        cs.get("description", "")),
            ("Public cible",       cs.get("target_audience", "")),
            ("Nombre de chapitres", str(cs.get("total_chapters", 0))),
        ]:
            para = doc.add_paragraph()
            para.add_run(f"{label} : ").bold = True
            para.add_run(value)

        doc.add_page_break()

        # Table of contents
        doc.add_heading("Table des matières", level=1)
        for idx, ch in enumerate(cs.get("chapters", []), 1):
            toc = doc.add_paragraph(style="List Number")
            toc.add_run(ch.get("title", f"Chapitre {idx}"))
            for sub_idx, sub in enumerate(ch.get("subchapters", []), 1):
                sub_para = doc.add_paragraph(style="List Bullet 2")
                sub_para.add_run(f"{idx}.{sub_idx}  {sub.get('title', 'Sans titre')}")

        doc.add_page_break()

        # Chapter content
        for ch_idx, ch in enumerate(cs.get("chapters", []), 1):
            doc.add_heading(f"Chapitre {ch_idx} : {ch.get('title', f'Chapitre {ch_idx}')}", level=1)
            doc.add_paragraph(ch.get("description", ""))

            if ch.get("learning_objectives"):
                doc.add_heading("Objectifs d'apprentissage", level=2)
                for obj in ch.get("learning_objectives", []):
                    doc.add_paragraph(obj, style="List Bullet")

            for sub_idx, sub in enumerate(ch.get("subchapters", []), 1):
                doc.add_heading(
                    f"{ch_idx}.{sub_idx} — {sub.get('title', 'Sans titre')}", level=2
                )
                if sub.get("content_to_cover"):
                    doc.add_heading("Contenu à couvrir :", level=3)
                    for item in sub.get("content_to_cover", []):
                        doc.add_paragraph(item, style="List Bullet")
                if sub.get("practical_elements"):
                    doc.add_heading("Éléments pratiques :", level=3)
                    for item in sub.get("practical_elements", []):
                        doc.add_paragraph(item, style="List Bullet")
                src_line = _subchapter_sources_line(sub, by_id)
                if src_line:
                    src_run = doc.add_paragraph().add_run(src_line)
                    src_run.italic = True
                    src_run.font.size = Pt(9)

            doc.add_page_break()

        # Sources / references — only the sources some subchapter cites,
        # numbered with the same ids the subchapter lines use.
        references = _reference_sources(cs, sources)
        if references:
            doc.add_heading("Sources et références", level=1)
            for source in references:
                para = doc.add_paragraph()
                para.add_run(f"[{source.get('id')}] ").bold = True
                para.add_run(_source_label(source))
                url = source.get("url") or ""
                if url.startswith("http"):
                    para.add_run(f"\n   URL : {url}")

        doc.save(output_path)
        logging.info(f"   Word document saved: {output_path}")