"""
DEMO LOGGING: Clean, visually distinct terminal output for each stage of
the retrieval and grounding pipeline, intended as visual proof-of-operation
evidence (e.g. for screenshots) rather than as production logging.

Uses plain print() rather than the logging module deliberately -- print()
always shows up in the terminal running the FastAPI/uvicorn server
regardless of log-level configuration, which matters here since the whole
point is guaranteed visibility, not configurable verbosity.

Toggle via [demo] verbose_logging in config.ini (defaults to true, so it
works out of the box). Set to false to silence this output without
touching any calling code.
"""

from src.core.config_loader import CONFIG

_ENABLED = CONFIG.getboolean("demo", "verbose_logging", fallback=True)

_WIDTH = 100


def _enabled() -> bool:
    return _ENABLED


def section(title: str, icon: str = "="):
    if not _enabled():
        return
    print(f"\n{icon * _WIDTH}")
    print(f"{title}")
    print(f"{icon * _WIDTH}")


def subsection(title: str):
    if not _enabled():
        return
    print(f"\n--- {title} " + "-" * max(0, _WIDTH - len(title) - 5))


def query_received(query: str, endpoint: str):
    section(f"🔎 NOUVELLE REQUÊTE — {endpoint}")
    print(f"  Question : {query}")


def retrieval_stage(name: str, icon: str, results: list[dict], score_key: str = "score", text_key: str = "text", limit: int = 5):
    """
    Prints one retrieval backend's raw results before fusion -- e.g. BM25,
    Qdrant, or Neo4j -- so each of the three retrieval levels is visibly
    distinct in the terminal, not folded into a single combined block.
    """
    if not _enabled():
        return
    subsection(f"{icon} {name}")
    if not results:
        print("  (aucun résultat)")
        return
    print(f"  {len(results)} résultat(s) retourné(s)")
    for i, r in enumerate(results[:limit], 1):
        score = r.get(score_key)
        text = (r.get(text_key) or "")[:100].replace("\n", " ")
        score_str = f"{score:.3f}" if isinstance(score, (int, float)) else str(score)
        print(f"    [{i}] score={score_str}  \"{text}...\"")
    if len(results) > limit:
        print(f"    ... (+{len(results) - limit} autre(s), non affiché(s))")


def graph_facts(facts: list[str], limit: int = 5):
    """Prints raw knowledge-graph facts returned by search_graph(), the
    third retrieval level alongside BM25 and vector search."""
    if not _enabled():
        return
    subsection("🕸️  Neo4j — Graphe de connaissances")
    if not facts:
        print("  (aucun fait retourné)")
        return
    print(f"  {len(facts)} fait(s) retourné(s)")
    for f in facts[:limit]:
        print(f"    • {f}")
    if len(facts) > limit:
        print(f"    ... (+{len(facts) - limit} autre(s), non affiché(s))")


def fusion_result(final_results: list[dict], score_key: str = "hybrid_score", text_key: str = "text", limit: int = 5):
    """Prints the fused, post-diversity-cap top-k actually passed to the LLM."""
    if not _enabled():
        return
    subsection("⚡ Fusion hybride (RRF + plafond de diversité) — résultat final")
    if not final_results:
        print("  (aucun résultat après fusion)")
        return
    print(f"  {len(final_results)} fragment(s) retenu(s) pour la génération")
    for i, r in enumerate(final_results[:limit], 1):
        score = r.get(score_key)
        text = (r.get(text_key) or "")[:100].replace("\n", " ")
        source = (r.get("source") or "?")
        score_str = f"{score:.5f}" if isinstance(score, (int, float)) else str(score)
        print(f"    [{i}] source={source:<10} score={score_str}  \"{text}...\"")


def grounding_check(check_name: str, flagged: list[str] | None, total_checked: int):
    """
    Prints the outcome of a verification tier (deterministic regex check
    or LLM entailment check) -- explicitly shows PASS/FLAGGED status so
    it's unambiguous in a screenshot whether the check found a problem.
    """
    if not _enabled():
        return
    subsection(f"🛡️  Vérification factuelle — {check_name}")
    flagged = flagged or []
    if not flagged:
        print(f"  ✅ PASS — {total_checked} élément(s) vérifié(s), aucune anomalie détectée")
    else:
        print(f"  ⚠️  FLAGGED — {len(flagged)}/{total_checked} élément(s) signalé(s) :")
        for item in flagged:
            print(f"    • {item}")


def gap_reasoning_step(iteration: int, max_iterations: int, reasoning: str, query: str | None):
    """
    Prints one iteration of course_orchestrator.py's knowledge-enhancer
    gap-finding loop -- the reasoning the model produced about what's
    still missing, and, if it decided a real gap exists, the follow-up
    search query it issued to fill it. Distinct from retrieval_stage /
    fusion_result: those show a single retrieval call's raw results, this
    shows the model's own reasoning that DECIDED to trigger one -- the
    follow-up retrieval itself still separately produces the usual
    BM25/Qdrant/graph/fusion trace via retrieve_for_course.
    """
    if not _enabled():
        return
    subsection(f"🧠 Enrichissement itératif — étape {iteration}/{max_iterations}")
    print(f"  Raisonnement : {reasoning}")
    if query:
        print(f"  → Lacune détectée — nouvelle recherche : \"{query}\"")
    else:
        print("  → Aucune lacune significative détectée, base jugée suffisante.")


def course_summary(course_title: str, num_chapters: int, num_sources_used: int):
    """
    Course-generation completion summary -- separate from
    final_answer_summary (RAG/MCQ) because a generated course has no
    per-claim [SOURCE X] citations to count (see the grounding_check
    call in course_generator.py for why this differs from RAG/MCQ's
    grounding mechanism); this reports chapter/source counts instead of
    a citation count.
    """
    subsection("✅ Cours généré")
    print(f"  Titre : {course_title}")
    print(f"  Chapitres générés : {num_chapters}")
    print(f"  Sources effectivement utilisées : {num_sources_used}")
    print(f"{'=' * _WIDTH}\n")


def final_answer_summary(num_citations: int, num_sources_used: int, answer_preview: str = ""):
    subsection("✅ Réponse générée")
    print(f"  Citations dans la réponse : {num_citations}")
    print(f"  Sources effectivement utilisées : {num_sources_used}")
    if answer_preview:
        preview = answer_preview[:150].replace("\n", " ")
        print(f"  Aperçu : \"{preview}...\"")
    print(f"{'=' * _WIDTH}\n")