"""
PLATINUM LAYER: Course Generation Orchestrator

Three-phase pipeline:
  Phase 1 (Agent 1) — Facet-based retrieval with per-domain diversity cap
  Phase 2 (Agent 2) — Gap-filling via explicit LLM reasoning over supplementary facet queries
  Phase 3 (Agent 3) — 2-call course generation (outline + details) via Mistral
"""

import os
import re
import json
import logging
import uuid
from datetime import datetime

from src.platinum.course_generator import EnhancedCourseGeneratorAgent
from src.gold.hybrid_retriever import (
    retrieve_for_course,
    add_citation_links,
    build_knowledge_section,
    clip_knowledge_blocks,
    interleave_diverse,
    chunk_key,
)
from src.core.llm_client import LLM_CORE
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core import demo_logger

# ==========================================================
# AGENT 1: KNOWLEDGE RETRIEVER
# ==========================================================

class EnhancedKnowledgeRetrieverAgent:
    """
    Phase 1. Runs one retrieval per domain facet and assembles the knowledge
    base from the SAME chunks it then lists as sources: block ids and source
    ids are one numbering, and only sources whose block fits the window are
    returned. (Previously the text came from a separate retrieval whose
    <knowledge id> numbering had nothing to do with the source list, so a
    subchapter's declared sources_used pointed at the wrong documents.)

    Facets are interleaved round-robin before the per-domain cap, so the
    sources that fit the budget cover every facet. Graph facts are
    uncitable (no URL), so they go in a short context section without ids
    instead of being offered as sources.
    """

    MAX_SOURCES = 15
    TARGET_SOURCES = 8            # how many blocks the per-block excerpt aims for
    GRAPH_SECTION_CHARS = 500
    MIN_BLOCK_CHARS = 350
    MAX_BLOCK_CHARS = 1200

    def __init__(self, top_k_per_query: int = 5):
        self.top_k_per_query = top_k_per_query
        self.all_sources: list[dict] = []

    @staticmethod
    def _usable_chunks(chunk_sources: list[dict], seen: set[str], graph_facts: list[str]) -> list[dict]:
        bucket: list[dict] = []
        for src in chunk_sources:
            if src.get("modality") == "graph":
                fact = (src.get("text") or "").strip()
                if fact and fact not in graph_facts:
                    graph_facts.append(fact)
                continue
            if not src.get("text"):
                continue
            key = chunk_key(src)
            if key in seen:
                continue
            seen.add(key)
            bucket.append(src)
        return bucket

    def retrieve_knowledge(self, subject: str, budget_chars: int = 6000) -> tuple[str, list[dict]]:
        """
        Returns (knowledge_base_text, sources). The text is at most
        `budget_chars` long and every source returned has its block in it.
        """
        logging.info(f"🔎 Agent 1: Retrieving knowledge for '{subject}'…")
        self.all_sources = []

        queries = self._generate_queries(subject)
        per_query: list[list[dict]] = []
        graph_facts: list[str] = []
        seen: set[str] = set()

        for idx, query in enumerate(queries, 1):
            logging.info(f"   Query {idx}/{len(queries)}: {query[:60]}…")
            try:
                _kb_str, chunk_sources = retrieve_for_course(query, top_k=self.top_k_per_query)
                per_query.append(self._usable_chunks(chunk_sources, seen, graph_facts))
            except Exception as e:
                logging.warning(f"⚠️ Sub-query failed for '{query[:40]}': {e}")

        ordered = interleave_diverse(per_query, max_per_domain=3, limit=self.MAX_SOURCES)

        if not ordered:
            logging.warning("⚠️ No chunks retrieved — falling back to single query")
            try:
                _kb_str, chunk_sources = retrieve_for_course(subject, top_k=10)
                ordered = self._usable_chunks(chunk_sources, set(), graph_facts)[: self.MAX_SOURCES]
            except Exception as e:
                logging.warning(f"⚠️ Fallback retrieval failed: {e}")
        if not ordered:
            return f"Sujet : {subject}\nAucune source trouvée.", []

        graph_section = self._render_graph_section(graph_facts)
        blocks_budget = max(500, budget_chars - (len(graph_section) + 2 if graph_section else 0))
        per_block = max(
            self.MIN_BLOCK_CHARS,
            min(self.MAX_BLOCK_CHARS, blocks_budget // min(len(ordered), self.TARGET_SOURCES)),
        )

        # Copies, so the retrieval layer's dicts aren't mutated; ids are the
        # block ids AND the source ids from here on.
        candidates = [{**src, "id": i} for i, src in enumerate(ordered, 1)]
        blocks_text, included = build_knowledge_section(candidates, blocks_budget, per_block_chars=per_block)

        kb = blocks_text + ("\n\n" + graph_section if graph_section else "")
        self.all_sources = included
        logging.info(
            f"📚 Knowledge base: {len(included)}/{len(ordered)} sources fit "
            f"({len(kb)}/{budget_chars} chars, {len(graph_facts)} graph facts offered)"
        )
        return kb, self.all_sources

    def _render_graph_section(self, graph_facts: list[str]) -> str:
        if not graph_facts:
            return ""
        header = "### Faits du graphe de connaissances (contexte, non citables)"
        lines = [header]
        used = len(header)
        for fact in graph_facts:
            line = f"- {fact}"
            if used + 1 + len(line) > self.GRAPH_SECTION_CHARS:
                break
            lines.append(line)
            used += 1 + len(line)
        return "\n".join(lines) if len(lines) > 1 else ""

    def _generate_queries(self, subject: str) -> list[str]:
        """
        Build facet sub-queries without an LLM call — same strategy as MCQ generator.
        Facets are read from the active domain profile (domains/*.yaml)
        instead of being hardcoded to BTP, so this works for any domain
        that has a facets list defined.
        """
        return [f"{subject} {f}".strip() for f in CURRENT_DOMAIN.facets]


class EnhancedKnowledgeEnhancerAgent:
    """
    Identifies gaps in the current knowledge base and fills them with
    additional targeted retrieval queries (up to max_iterations rounds).

    Gap identification is done via an explicit LLM reasoning call
    (see _find_gap), rather than a fixed list of supplementary facets.
    The model is asked to reason about what a learner would still be
    missing given the knowledge gathered so far, THEN propose a single
    targeted search query to fill that specific gap. Both the reasoning
    and the query are kept (self.gap_reasoning_log), so the chain of
    "what's missing -> what to search for" is inspectable after a run,
    rather than being an opaque decision.
    """

    # Character budget for the knowledge base handed to the course generator.
    # course_generator.py sends at most `outline_window_chars` (outline call)
    # and `detail_window_chars` (details call) characters of the knowledge
    # base to the LLM. Phase 1 fills the whole outline window; when gaps are
    # found, the base is clipped back (at a block boundary) so that
    #   base_kb_chars + max_iterations * (GAP_SECTION_CHARS + header) <= window
    # and every gap section stays visible in both calls. Gap sections are
    # themselves whole, numbered blocks that continue the base's id sequence,
    # and only the sources whose block survives are kept as citable.
    GAP_SECTION_CHARS = 1200
    GAP_HEADER_CHARS = 90          # "\n\n=== Additional: <gap[:60]> ===\n"
    OUTLINE_WINDOW_CHARS = 6000    # default for the course_generator outline-call window

    def __init__(self, max_iterations: int = 2, outline_window_chars: int | None = None):
        self.max_iterations = max_iterations
        self.outline_window_chars = outline_window_chars or self.OUTLINE_WINDOW_CHARS
        # Derived from the iteration count, so base + n gap sections always
        # fits the window (default window: 2 iterations -> 3420, 3 -> 2130).
        self.base_kb_chars = max(
            1000,
            self.outline_window_chars
            - max_iterations * (self.GAP_SECTION_CHARS + self.GAP_HEADER_CHARS),
        )
        self.new_sources: list[dict] = []
        self.gap_reasoning_log: list[dict] = []  # [{iteration, reasoning, gap_found, query}]

    def enhance_knowledge(
        self,
        subject: str,
        current_knowledge: str,
        current_sources: list[dict],
    ) -> tuple[str, list[dict]]:
        logging.info("🔬 Agent 2: Enhancing knowledge base…")
        self.new_sources = []

        all_ids = [s["id"] for s in current_sources]
        next_id = max(all_ids, default=0) + 1
        seen_keys = {chunk_key(s) for s in current_sources}

        # Until a gap is actually found, keep the whole phase-1 knowledge
        # base: shrinking it up front would waste window when nothing is added.
        base_kb = current_knowledge
        base_sources = list(current_sources)
        gap_sections: list[str] = []
        working_kb = base_kb

        for i in range(self.max_iterations):
            gap = self._find_gap(subject, working_kb, iteration=i)
            if not gap:
                logging.info("   No significant gaps found — enhancement complete.")
                break

            logging.info(f"   Filling gap ({i + 1}/{self.max_iterations}): {gap}")
            try:
                _text, sources = retrieve_for_course(gap, top_k=3)
            except Exception as e:
                logging.warning(f"⚠️ Gap retrieval failed for '{gap[:40]}': {e}")
                continue

            fresh = [
                s for s in sources
                if s.get("modality") != "graph" and s.get("text") and chunk_key(s) not in seen_keys
            ]
            if not fresh:
                logging.info("   Gap query returned nothing new — skipping.")
                continue

            if not gap_sections:
                # First gap section: clip the base back to its share of the
                # window, at a block boundary, and keep only the sources
                # whose block survived.
                base_kb = clip_knowledge_blocks(current_knowledge, self.base_kb_chars)
                visible = set(re.findall(r'<knowledge id="(\d+)"', base_kb))
                base_sources = [s for s in current_sources if str(s["id"]) in visible]

            per_block = min(900, max(250, self.GAP_SECTION_CHARS // len(fresh) - 70))
            candidates = [{**s, "id": next_id + j} for j, s in enumerate(fresh)]
            blocks_text, included = build_knowledge_section(
                candidates, self.GAP_SECTION_CHARS, per_block_chars=per_block
            )
            if not included:
                continue

            next_id += len(candidates)
            for s in included:
                seen_keys.add(chunk_key(s))
            self.new_sources.extend(included)
            gap_sections.append(f"\n\n=== Additional: {gap[:60]} ===\n{blocks_text}")
            working_kb = base_kb + "".join(gap_sections)

        if not gap_sections:
            return current_knowledge, current_sources
        return working_kb, base_sources + self.new_sources

    def _find_gap(self, subject: str, text: str, iteration: int) -> str | None:
        """
        Reasons explicitly about what a learner on `subject` would still
        be missing given `text` (the knowledge base gathered so far), and
        proposes ONE targeted search query to fill the most significant
        gap — or reports that no significant gap remains.

        The reasoning step is deliberately asked for BEFORE the query
        itself in the schema (reasoning, then gap_found, then query) so
        the model has to articulate its diagnosis before committing to an
        action — the same "think, then act" structure ReAct-style prompts
        use, applied here to a single-shot decision rather than a
        multi-turn tool loop, which is what this system's architecture
        (one retrieval action per iteration, no external tool calls)
        actually calls for.

        Falls back to returning None (no gap / stop enhancing) on any LLM
        failure — enhancement is an optimization on top of Phase 1's
        retrieval, not something the pipeline should fail on, matching
        how every other LLM call in this module is guarded.
        """
        system_prompt = (
            "Tu es un concepteur pédagogique qui évalue une base de connaissances "
            "avant la génération d'un cours. Ton rôle : identifier UNE lacune "
            "significative dans ce qui a été rassemblé jusqu'ici pour ce sujet, "
            "puis proposer UNE requête de recherche ciblée pour la combler. "
            "Explique d'abord ton raisonnement, puis indique s'il existe réellement "
            "une lacune significative (gap_found), puis la requête à effectuer "
            "si oui. Une lacune typique est un aspect pratique attendu par un "
            "apprenant mais absent (exemples concrets, erreurs fréquentes, "
            "cas limites, chiffres/seuils précis) — pas une reformulation du "
            "même contenu déjà présent."
        )
        user_prompt = (
            f"Sujet du cours : {subject}\n\n"
            f"Base de connaissances rassemblée jusqu'ici (tronquée) :\n{text[:6000]}\n\n"
            f"Itération {iteration + 1}. Raisonne sur ce qui manque encore, "
            f"puis conclus."
        )
        schema = {
            "reasoning": "str (raisonnement sur ce qui manque, 2-4 phrases)",
            "gap_found": "bool (true si une lacune significative existe encore)",
            "search_query": "str (requête ciblée pour combler la lacune ; vide si gap_found est false)",
        }

        try:
            response = LLM_CORE.generate_structured_json(
                system_prompt, user_prompt, schema, force_mistral=True
            )
        except Exception as e:
            logging.warning(f"⚠️ Gap-finding reasoning call failed: {e}")
            return None

        if not isinstance(response, dict) or "error" in response:
            logging.warning(
                f"⚠️ Gap-finding reasoning call returned no usable result: "
                f"{response.get('error') if isinstance(response, dict) else response}"
            )
            return None

        reasoning = response.get("reasoning", "")
        gap_found = bool(response.get("gap_found", False))
        query = (response.get("search_query") or "").strip()

        self.gap_reasoning_log.append({
            "iteration": iteration + 1,
            "reasoning": reasoning,
            "gap_found": gap_found,
            "query": query if gap_found else None,
        })

        demo_logger.gap_reasoning_step(
            iteration=iteration + 1,
            max_iterations=self.max_iterations,
            reasoning=reasoning,
            query=query if (gap_found and query) else None,
        )

        if not gap_found or not query:
            return None
        return query

class EnhancedCourseOrchestrator:
    """
    Three-phase orchestrator:
      Phase 1 — Retrieve raw knowledge (Agent 1)
      Phase 2 — Enhance / fill gaps   (Agent 2)
      Phase 3 — Generate course structure + export (Agent 3 / course_generator)
    """

    def __init__(self, config: dict = None):
        cfg = config or {}
        self.base_dir = str(CONFIG.resolve(
            cfg.get("output_dir")
            or CONFIG.get_path("course_generator", "output_base_dir", fallback="course_outputs")
        ))
        os.makedirs(self.base_dir, exist_ok=True)

        self.retriever  = EnhancedKnowledgeRetrieverAgent(
            top_k_per_query=cfg.get("top_k_per_query", 5)
        )
        # Prompt windows (characters of knowledge base each generator call
        # sees). Defaults match the previously hardcoded 6000 / 7000; raise
        # them via [course_generator] kb_outline_chars / kb_detail_chars
        # (passed in by main.py) if your model and rate limits allow — the
        # knowledge base is assembled to fit whatever window is configured.
        outline_chars = cfg.get("kb_outline_chars", 6000)
        detail_chars = cfg.get("kb_detail_chars", 7000)
        self.enhancer   = EnhancedKnowledgeEnhancerAgent(
            max_iterations=cfg.get("enhance_iterations", 2),
            outline_window_chars=outline_chars,
        )
        self.generator  = EnhancedCourseGeneratorAgent(
            min_chapters=cfg.get("min_chapters", 5),
            quality_validation=cfg.get("quality_validation", True),
            outline_kb_chars=outline_chars,
            detail_kb_chars=detail_chars,
        )
        self.results: dict = {}

    # ------------------------------------------------------------------

    def run(self, subject: str) -> dict:
        demo_logger.query_received(subject, "Course Generation")

        start_time  = datetime.now()
        folder_name = (
            f"course_{start_time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        )
        self.output_dir = os.path.join(self.base_dir, folder_name)
        os.makedirs(self.output_dir, exist_ok=True)

        # ── Per-run named logger (avoids corrupting the root logger) ────
        run_logger = logging.getLogger(f"course.{folder_name}")
        run_logger.setLevel(logging.INFO)
        run_logger.propagate = False  # Don't double-log to root

        log_file = os.path.join(self.output_dir, "generation.log")
        fh = logging.FileHandler(log_file, encoding="utf-8", mode="w")
        fh.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        )
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
        run_logger.addHandler(fh)
        run_logger.addHandler(ch)

        run_logger.info("=" * 60)
        run_logger.info("🚀 STARTING COURSE GENERATION")
        run_logger.info(f"📝 Subject      : {subject}")
        run_logger.info(f"📂 Output folder: {self.output_dir}")
        run_logger.info("=" * 60)

        try:
            # ── PHASE 1: RETRIEVE ────────────────────────────────────────
            run_logger.info("📡 Phase 1: Retrieving knowledge base…")
            kb, sources = self.retriever.retrieve_knowledge(
                subject, budget_chars=self.enhancer.outline_window_chars
            )
            self.results["initial_source_count"] = len(sources)
            run_logger.info(f"   Retrieved {len(sources)} source chunks.")

            # ── PHASE 2: ENHANCE ─────────────────────────────────────────
            run_logger.info("🔬 Phase 2: Enhancing knowledge base…")
            kb_enhanced, all_sources = self.enhancer.enhance_knowledge(
                subject, kb, sources
            )
            self.results["final_source_count"] = len(all_sources)
            run_logger.info(
                f"   Enhanced to {len(all_sources)} source chunks."
            )

            # Log the gap-reasoning trace explicitly, so it's visible in
            # generation.log even though it doesn't affect this summary
            # line — this is the artifact the report cites as evidence of
            # explicit reasoning-then-action, not just a design claim.
            if self.enhancer.gap_reasoning_log:
                run_logger.info("   Gap-finding reasoning trace:")
                for entry in self.enhancer.gap_reasoning_log:
                    run_logger.info(
                        f"     [{entry['iteration']}] gap_found={entry['gap_found']} "
                        f"query={entry['query']!r}"
                    )
                    run_logger.info(f"         reasoning: {entry['reasoning']}")
            self.results["gap_reasoning_log"] = self.enhancer.gap_reasoning_log

            # ── EMPTY KB GUARD ───────────────────────────────────────────
            if not kb_enhanced or len(kb_enhanced.strip()) < 200:
                run_logger.warning(
                    "⚠️ Knowledge base is empty or too short. "
                    "Falling back to general domain knowledge."
                )
                kb_enhanced = (
                    f"Sujet : {subject}\n\n"
                    "Aucune source interne trouvée pour ce sujet. "
                    f"Générer le cours à partir des connaissances générales "
                    f"du domaine {CURRENT_DOMAIN.domain_label}."
                )
                all_sources = []

            # ── PHASE 3: GENERATE ────────────────────────────────────────
            run_logger.info("📝 Phase 3: Generating course structure…")
            structure = self.generator.generate_course(
                subject, kb_enhanced, all_sources
            )
            self.results["structure"] = structure

            cited_ids = sorted({
                sid
                for ch in structure.get("chapters", [])
                for sub in ch.get("subchapters", [])
                for sid in (sub.get("sources_used") or [])
            })

            # ── PHASE 4: EXPORT ──────────────────────────────────────────
            run_logger.info("💾 Phase 4: Exporting files…")

            docx_path = os.path.join(self.output_dir, "course.docx")
            self.generator.export_to_word(docx_path, all_sources)

            md_path = os.path.join(self.output_dir, "course.md")
            self.generator.export_to_markdown(md_path, all_sources)

            pdf_path = os.path.join(self.output_dir, "course.pdf")
            self.generator.export_to_pdf(pdf_path, all_sources)

            meta = {
                "subject":      subject,
                "domain":       CURRENT_DOMAIN.domain_id,
                "folder_name":  folder_name,
                "timestamp":    start_time.isoformat(),
                "source_count": len(all_sources),
                "sources_cited": cited_ids,
                "gap_reasoning_log": self.enhancer.gap_reasoning_log,
            }
            with open(
                os.path.join(self.output_dir, "metadata.json"), "w", encoding="utf-8"
            ) as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            duration = (datetime.now() - start_time).total_seconds()
            run_logger.info(f"✨ Done in {duration:.1f}s")

            demo_logger.course_summary(
                course_title=structure.get("course_title", subject),
                num_chapters=structure.get("total_chapters", 0),
                num_sources_used=len(cited_ids) or len(all_sources),
            )

            return {
                "status":            "success",
                "output_dir":        self.output_dir,
                "docx":              docx_path,
                "md":                md_path,
                "pdf":               pdf_path,
                "structure":         structure,
                "source_count":      len(all_sources),
                "final_source_count": len(all_sources),
                "course_structure":  structure,
                "gap_reasoning_log": self.enhancer.gap_reasoning_log,
            }

        except Exception as e:
            run_logger.error(f"🔥 CRITICAL ERROR: {e}", exc_info=True)
            return {
                "status":     "error",
                "error":      str(e),
                "output_dir": self.output_dir,
            }

        finally:
            # Clean up handlers so they don't accumulate on repeated runs
            for handler in list(run_logger.handlers):
                handler.close()
                run_logger.removeHandler(handler)