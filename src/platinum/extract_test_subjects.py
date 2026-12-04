"""
One-off utility: populate [evaluation] gap_reasoning_test_subjects in
config.ini from REAL past course requests, rather than invented examples.

Source of truth: every course_orchestrator.py run already writes a
metadata.json (containing "subject") somewhere under the course output
directory (default "./course_outputs", configurable via [course]
output_dir in config.ini, the same key the orchestrator itself reads via
cfg.get("output_dir", ...)). The exact nesting depth isn't assumed here —
folders may be organized by subject and/or timestamp above the actual
run folder — so this scans recursively (rglob) rather than assuming a
fixed number of levels. This script scans all of them — no new logging
needs to be added anywhere, the history was already being recorded, just
not yet used for this.
"""

import json
import logging
import random
from pathlib import Path

from src.core.config_loader import CONFIG


def _find_course_output_dir() -> Path:
    """
    Reads the SAME config key the orchestrator's own default derives from,
    so this script and the orchestrator can never disagree about where
    past runs live. Falls back to the orchestrator's hardcoded default
    ("./course_outputs") if the key was never explicitly set.
    """
    configured = CONFIG.get("course", "output_dir", fallback="./course_outputs")
    return Path(configured).resolve()


def collect_past_subjects(course_output_dir: Path) -> list[dict]:
    """
    Returns one entry per past run: {"subject", "timestamp", "source_count"}.
    Skips folders with a missing/unreadable metadata.json rather than
    failing the whole scan — a partially-written or corrupted run
    shouldn't block extracting subjects from every other run.
    """
    entries = []
    if not course_output_dir.exists():
        logging.warning(f"⚠️ Course output directory not found: {course_output_dir}")
        return entries

    for meta_path in course_output_dir.rglob("metadata.json"):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            subject = meta.get("subject")
            if subject and subject.strip():
                entries.append({
                    "subject": subject.strip(),
                    "timestamp": meta.get("timestamp", ""),
                    "source_count": meta.get("source_count", 0),
                })
        except Exception as e:
            logging.warning(f"⚠️ Skipping unreadable {meta_path}: {e}")

    return entries


def deduplicate_subjects(entries: list[dict]) -> list[dict]:
    """
    Case/whitespace-insensitive dedup (the same subject is often
    requested with slightly different capitalization/spacing across
    sessions). Keeps the entry with the highest source_count for each
    distinct subject — a run that actually found substantial source
    material is a more representative/useful test case than a run that
    barely found anything.
    """
    best_by_key: dict[str, dict] = {}
    for entry in entries:
        key = " ".join(entry["subject"].lower().split())
        current_best = best_by_key.get(key)
        if current_best is None or entry["source_count"] > current_best["source_count"]:
            best_by_key[key] = entry
    return list(best_by_key.values())


def select_sample(entries: list[dict], n: int, min_source_count: int = 1) -> list[str]:
    """
    Picks up to n subjects, restricted to runs that actually found source
    material (source_count >= min_source_count). A subject that fell back
    to the empty-KB guard (see run()'s EMPTY KB GUARD) tells this
    evaluation nothing about gap-reasoning quality, since Phase 1 gave it
    nothing to reason about in the first place. Falls back to including
    low-source-count runs only if there aren't enough qualifying ones to
    reach n.
    """
    qualifying = [e for e in entries if e["source_count"] >= min_source_count]
    pool = qualifying if len(qualifying) >= n else entries

    chosen = pool if len(pool) <= n else random.sample(pool, n)
    return [e["subject"] for e in chosen]


def write_to_config(subjects: list[str], config_path: Path = None):
    """
    Writes [evaluation] gap_reasoning_test_subjects into config.ini,
    reusing the already-loaded ConfigLoader singleton's parser and
    resolved path, so this always edits the SAME config.ini the rest of
    the pipeline actually reads — not a guessed or hardcoded path.
    """
    target_path = config_path or CONFIG.config_path
    parser = CONFIG.config  # the underlying configparser.ConfigParser

    if not parser.has_section("evaluation"):
        parser.add_section("evaluation")

    # CONFIG.getlist() (config_loader.py) splits on newlines, so the
    # multi-line value written here matches exactly what it expects to
    # read back.
    value = "\n" + "\n".join(subjects)
    parser.set("evaluation", "gap_reasoning_test_subjects", value)

    with open(target_path, "w", encoding="utf-8") as f:
        parser.write(f)

    logging.info(f"✅ Wrote {len(subjects)} test subjects to {target_path} [evaluation]")


if __name__ == "__main__":
    SAMPLE_SIZE = 10

    course_output_dir = _find_course_output_dir()
    logging.info(f"📂 Scanning past course runs in: {course_output_dir}")

    entries = collect_past_subjects(course_output_dir)
    logging.info(f"📊 Found {len(entries)} past runs with a recorded subject")

    unique_entries = deduplicate_subjects(entries)
    logging.info(f"📊 {len(unique_entries)} distinct subjects after dedup")

    if not unique_entries:
        logging.warning(
            "⚠️ No past course subjects found — nothing to write. Run the "
            "orchestrator on a few real subjects first, or curate examples "
            "into config.ini by hand as a temporary fallback."
        )
    else:
        sample = select_sample(unique_entries, n=SAMPLE_SIZE)
        print(f"Selected {len(sample)} subjects:")
        for s in sample:
            print(f"  - {s}")
        write_to_config(sample)