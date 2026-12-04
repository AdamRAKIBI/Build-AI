"""
Shared URL/domain-extraction helper used across the retrieval and
course/quiz generation pipelines for per-domain diversity capping (so a
single hub site can't monopolise a retrieved/diverse chunk set).

Consolidates three previously-independent copies of the same heuristic
that had quietly drifted apart:
  - hybrid_retriever.py's   _extract_domain()  — nested "metadata" dict,
    3-way field fallback (url/source_url/link), safer empty-netloc and
    exception handling.
  - course_orchestrator.py's _domain_of()      — flat dict, "url" field
    only, no empty-netloc fallback.
  - mcq_generator.py's       _domain_of()      — byte-identical to
    course_orchestrator.py's copy.

This version keeps the SAFER behavior from _extract_domain (the other
two silently returned "" for a malformed "http..." URL with an empty
netloc, or for a urlparse() exception — collapsing unrelated
malformed-URL chunks into the same diversity bucket) and the BROADER
field-fallback chain. It accepts either input shape so all three call
sites can switch to this without behavior regressions:
  - flat dict:   {"url": ...} or {"source_url": ...} or {"link": ...}
  - nested dict: {"metadata": {"url": ...}} (the shape produced by
    hybrid_retriever.py's search_elasticsearch()/search_qdrant() hits)
"""

from urllib.parse import urlparse

_URL_FIELD_NAMES = ("url", "source_url", "link")


def _first_url_field(d: dict) -> str:
    """First non-empty value among the known URL field names in a flat
    dict, or "" if none are present/non-empty."""
    for field in _URL_FIELD_NAMES:
        value = d.get(field)
        if value:
            return value
    return ""


def extract_domain(source: dict) -> str:
    """
    Extract a domain/slug identifier from a chunk/result dict.

    Behavior:
      - Real URLs ("http..."): returns the netloc (e.g. "www.inrs.fr").
        Falls back to the first 40 chars of the raw URL if netloc comes
        back empty (malformed URL) or if urlparse() raises.
      - Slug-style IDs (e.g. "www_inrs_fr_demarche_..."): returns the
        first 3 underscore-separated segments joined back together
        (e.g. "www_inrs_fr"), or the first 40 chars if there aren't
        enough segments to do that meaningfully.
      - No URL found anywhere: returns "" — callers' diversity caps
        naturally treat all such chunks as one "unknown" bucket, same
        as the previous behavior in all three copies for this case.
    """
    url = _first_url_field(source)
    if not url:
        meta = source.get("metadata") or {}
        url = _first_url_field(meta)

    if url.startswith("http"):
        try:
            netloc = urlparse(url).netloc
            return netloc or url[:40]
        except Exception:
            return url[:40]

    parts = url.split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else url[:40]
