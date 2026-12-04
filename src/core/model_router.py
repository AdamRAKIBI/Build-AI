import logging
from typing import Optional
from langdetect import detect, LangDetectException

class ModelRouter:
    """
    The 'Traffic Controller' for the scraping engine.

    It analyzes the incoming text and assigns a routing tag:
    - 'fr'   -> Routes to Mistral API (Native)
    - 'es'   -> Routes to Mistral API (shares the French/Spanish path)
    - 'de'   -> Routes to Hugging Face (SauerkrautLM)
    - 'en'   -> Routes to Groq (OpenAI's open-weight gpt-oss model, served via Groq)
    - 'code' -> Routes to Groq
    """

    @staticmethod
    def get_language_type(text_sample: str) -> str:
        """
        Analyzes text and returns a simple language code ('fr', 'es', 'de', 'en', 'code').
        """
        if not text_sample:
            return "en" # Safe default

        # 1. Quick Heuristic for Code/HTML
        # Only flag as code if MULTIPLE strong indicators appear — single indicators
        # like '{' or 'class=' appear in normal prose and should not trigger this.
        code_indicators = ["<div", "<html", "function(", "var ", "const ", "=>", "document.querySelector"]
        code_hits = sum(1 for ind in code_indicators if ind in text_sample[:1000])
        if code_hits >= 2:
            logging.info("📍 Router: Detected Code/HTML structure -> (code)")
            return "code"

        # 2. Language Detection
        try:
            # We only scan the first 500 chars for speed & cost efficiency
            lang = detect(text_sample[:500])
        except LangDetectException:
            # If text is too short or weird (e.g. "12345"), default to English
            logging.warning("📍 Router: Could not detect language -> Defaulting to (en)")
            return "en"

        # 3. Routing Logic (The 4-Way Split)
        if lang == "fr":
            logging.info(f"📍 Router: Detected French -> (fr)")
            return "fr"

        elif lang == "es":
            logging.info(f"📍 Router: Detected Spanish -> (es)")
            return "es"

        elif lang == "de":
            logging.info(f"📍 Router: Detected German -> (de)")
            return "de"

        else:
            # Italian, Dutch, etc. fallback to the strong English model.
            # Spanish is handled explicitly above and does NOT fall through
            # to here.
            logging.info(f"📍 Router: Detected [{lang}] -> Defaulting to (en)")
            return "en"

    @staticmethod
    def bucket_language_code(language_code: str | None) -> str:
        """
        Normalizes a raw ISO-ish language code (e.g. from langdetect or a
        chunk's stored 'original_language': 'fr', 'de', 'en', 'es', 'it'...)
        into the fr/de/en/es 4-way bucket used for per-language resources
        (spaCy model in lemmatization.py, Elasticsearch analyzer in
        indexer.py, etc.) — NOT the same thing as the LLM provider routing
        above (get_language_type), which has its own 'code' bucket and its
        own fallback behaviour.

        Fallback: a language outside {fr, de, en, es} buckets to 'fr', not
        'en'. The corpus has no such language in it today, so this is a
        deliberate, currently-untested default rather than an
        empirically-chosen one — revisit it if/when a language outside
        this set is actually ingested.
        """
        if not language_code:
            return "fr"
        code = language_code.lower()
        if code.startswith("fr"):
            return "fr"
        if code.startswith("de"):
            return "de"
        if code.startswith("en"):
            return "en"
        if code.startswith("es"):
            return "es"
        return "fr"