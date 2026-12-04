import json
import logging
import random
import threading
import time
from functools import wraps
from mistralai import Mistral
from groq import Groq
from huggingface_hub import InferenceClient
from agno.agent import Agent
from agno.models.mistral import MistralChat
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core.model_router import ModelRouter

# Simple in-memory cache
_llm_cache = {}
_cache_ttl = 86400  # 24 hours

def with_cache(func):
    """Decorator to cache LLM responses"""
    @wraps(func)
    def wrapper(self, system_prompt: str, user_prompt: str, json_schema: dict, max_retries: int = 3, force_mistral: bool = False, lang_hint: str = None):
        # Create cache key
        import hashlib
        cache_key = hashlib.sha256(
            f"{system_prompt}||{user_prompt}||{json.dumps(json_schema)}".encode()
        ).hexdigest()
        
        # Check cache
        if cache_key in _llm_cache:
            cached_data, timestamp = _llm_cache[cache_key]
            if time.time() - timestamp < _cache_ttl:
                logging.info("✅ Cache hit - skipping LLM call")
                return cached_data
        
        # Call original function
        result = func(self, system_prompt, user_prompt, json_schema, max_retries, force_mistral, lang_hint)
        
        # Cache result (only if valid)
        if result and "error" not in result:
            _llm_cache[cache_key] = (result, time.time())
        
        return result
    
    return wrapper

def _robust_json_parse(content: str, expected_keys: list[str] | None = None) -> dict:
    """
    Try multiple strategies to parse JSON from LLM output.
    Handles: markdown fences, trailing commas, unescaped colons in strings.

    expected_keys: the keys the caller's json_schema actually requires (e.g.
    ["summary", "primary_topic"]). When provided, EVERY parsing strategy's
    result is validated against this list before being accepted — a parse
    that "succeeds" but is missing one or more expected keys is treated as
    a failure (returns {"error": ...}) rather than being silently returned
    as a partial dict.

    This matters because without it, a caller like
    multilingual_processor.generate_domain_abstract() has no way to
    distinguish "the model gave me a real answer" from "the model (or the
    parser) only managed to recover half of what I asked for" — both look
    like a dict with no "error" key, so the caller's failure-handling
    (placeholder fallback, retry, etc.) never triggers, and missing fields
    end up silently written as None in the database. This was the actual
    root cause of a large batch of chunks with null topic/summary — not a
    hard failure, but the LLM/parser returning an incomplete JSON object
    that nothing ever flagged as such.

    If expected_keys is None (caller didn't specify what it needs), the
    old permissive behavior is preserved for backward compatibility with
    any other call site that doesn't pass it — but every current call
    site in this codebase now does pass it (see generate_structured_json).
    """
    import re as _re

    def _has_all_expected(d: dict) -> bool:
        if not expected_keys:
            return True
        return all(k in d and d[k] not in (None, "") for k in expected_keys)

    if not content:
        return {"error": "Empty content"}

    # 1. Strip markdown fences
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0].strip()
    elif "```" in content:
        content = content.split("```")[1].split("```")[0].strip()

    # 2. Direct parse
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict) and _has_all_expected(parsed):
            return parsed
    except json.JSONDecodeError:
        pass

    # 3. Remove trailing commas before } or ]
    cleaned = _re.sub(r",\s*([}\]])", r"\1", content)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and _has_all_expected(parsed):
            return parsed
    except json.JSONDecodeError:
        pass

    # 4. Regex field extraction as last resort — pull out known keys directly
    #    Handles cases where French text with colons breaks the JSON structure
    result = {}
    for key in ["summary", "primary_topic", "french_abstract", "primary_topic_fr",
                "document_id", "title", "language", "raw_text", "triples"]:
        # Match "key": "value" — captures string values including colons
        m = _re.search(
            r'"' + key + r'"\s*:\s*"((?:[^"\\]|\\.)*)"', content, _re.DOTALL
        )
        if m:
            result[key] = m.group(1).replace('\\"', '"')
        else:
            # Try unquoted value (number, boolean, array)
            m2 = _re.search(r'"' + key + r'"\s*:\s*([^\n,}]+)', content)
            if m2:
                val = m2.group(1).strip().rstrip(",")
                try:
                    result[key] = json.loads(val)
                except Exception:
                    result[key] = val

    if result and _has_all_expected(result):
        return result

    if result and not expected_keys:
        # No schema to validate against — preserve old permissive behavior
        return result

    missing = [k for k in (expected_keys or []) if k not in result or result.get(k) in (None, "")]
    return {"error": f"JSON parse failed or missing required keys: {missing or 'unknown'}"}


# Temporary account-side workaround: Mistral's La Plateforme has been
# confirmed (via a bare HTTP call, no SDK, on a brand-new key AND a
# brand-new account, both still rejected instantly with a server-sent
# x-ratelimit-limit-req-minute: 0 header, and other users report the same
# unresolved issue) to be rejecting every request before it reaches
# metered usage. Not fixable from this codebase. Rather than rip out
# force_mistral=True at every call site (rag_qa.py, mcq_generator.py,
# course_orchestrator.py, evaluate_gap_reasoning.py,
# evaluate_graph_contribution.py), a single config switch here reroutes
# ALL text generation to Groq instead, and disables vision captioning
# outright (Groq isn't wired up for vision in this client at all, so
# there's no text-generation-style fallback available for that path —
# image chunks simply won't get captioned while this is on, which
# image_processor.py's existing empty-caption guard already handles
# without crashing). This reroute applies to BOTH languages that share
# the Mistral path (French and Spanish) — see rerouted_from_mistral below.
#
# Flip back off (or remove) once Mistral access is restored:
#   [mistral]
#   disabled = true
MISTRAL_DISABLED = CONFIG.getboolean("mistral", "disabled", fallback=False)
if MISTRAL_DISABLED:
    logging.warning(
        "⚠️ [mistral] disabled = true — ALL text generation is being routed "
        "to Groq regardless of language, and image captioning is disabled "
        "entirely (no vision fallback exists for Groq in this client)."
    )


class _RateLimiter:
    """
    Thread-safe rate limiter, meant to be shared across every call site
    that hits the SAME provider account/quota — not one per decorated
    method.

    Why this replaced the previous @rate_limit decorator:

    1. Sharing. generate_structured_json's Mistral path and
       generate_vision_description both draw from the SAME Mistral
       account/quota, but the old decorator gave each method its own
       independent last_called timestamp (a fresh closure per decorated
       function). Each individually "respected" its own calls_per_minute,
       while TOGETHER they could push up to 2x calls_per_minute against
       the one account they actually share — e.g. 4/min text generation
       running alongside 4/min image captioning (a Silver-layer batch
       job, say) adds up to 8/min against a 5 RPM free-tier account.
       A single shared limiter instance, called from wherever a Mistral
       request is actually about to be made, closes this gap.

    2. Thread safety. FastAPI's endpoints run these blocking calls via
       loop.run_in_executor(), so under concurrent requests (two chats
       generating at once, or a client retry firing while the original
       request is still in flight) two threads could both read `elapsed`
       before either updated `last_called`, both conclude no wait is
       needed, and fire within milliseconds of each other — silently
       defeating the spacing the old decorator was meant to guarantee.
       The lock below makes the check-then-sleep-then-update sequence
       atomic, so concurrent callers queue for their turn instead of
       racing past the check together.

    Note what this does NOT fix: if calls are still hitting 429 even
    after correctly-spaced waits, that points to something other than
    in-process pacing — e.g. a genuine account-level quota lower than
    assumed, a daily/monthly cap already exhausted, or another process
    entirely (a separate script, a second server instance) hitting the
    same API key outside this one. This limiter can only pace what it
    knows about, callers within this one process/instance.
    """

    def __init__(self, calls_per_minute: float):
        self._min_interval = 60.0 / calls_per_minute
        self._last_called = 0.0
        self._lock = threading.Lock()

    def wait(self):
        with self._lock:
            elapsed = time.time() - self._last_called
            remaining = self._min_interval - elapsed
            if remaining > 0:
                time.sleep(remaining)
            self._last_called = time.time()


# One shared instance per PROVIDER ACCOUNT, not per method — every call
# site below that actually reaches Mistral calls .wait() on this same
# object, whichever method it's made from. Configurable in case your
# actual plan/tier differs from the free-tier default this project
# started on.
_MISTRAL_RATE_LIMITER = _RateLimiter(
    calls_per_minute=CONFIG.getfloat("mistral", "calls_per_minute", fallback=4)
)

# Groq's free tier is generally more generous than Mistral's, but it is
# not unlimited — added for the same defensive reason (Path C's primary
# route and Path B's fallback-on-HF-failure both hit Groq, previously
# with no shared pacing between them either). English-language calls
# (Path D below) also share this limiter — same Groq account/quota.
_GROQ_RATE_LIMITER = _RateLimiter(
    calls_per_minute=CONFIG.getfloat("groq", "calls_per_minute", fallback=25)
)


def _sleep_with_jitter(base_seconds: float):
    """
    Adds a small random jitter (±20%) on top of a fixed backoff. Without
    this, several threads that all hit a 429 at the same moment (e.g. a
    burst of concurrent requests all rejected together) would all sleep
    exactly `base_seconds` and then all retry at exactly the same instant
    again — a classic thundering-herd pattern that reproduces the same
    collision rather than spreading retries out.
    """
    jitter = base_seconds * random.uniform(-0.2, 0.2)
    time.sleep(max(0.0, base_seconds + jitter))


def rate_limit(calls_per_minute=50):
    """
    DEPRECATED for provider-account pacing — kept only in case some other
    call site still imports it directly. New code should use a shared
    _RateLimiter instance (see _MISTRAL_RATE_LIMITER / _GROQ_RATE_LIMITER
    above) instead: this decorator's per-function closure is exactly the
    "each method paces itself independently" problem described in
    _RateLimiter's docstring, and it carries the same lack of thread
    safety on top of that.
    """
    min_interval = 60.0 / calls_per_minute
    last_called = [0.0]
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            elapsed = time.time() - last_called[0]
            left_to_wait = min_interval - elapsed
            
            if left_to_wait > 0:
                time.sleep(left_to_wait)
            
            result = func(*args, **kwargs)
            last_called[0] = time.time()
            return result
        
        return wrapper
    
    return decorator

class LLMClient:
    """Enhanced LLM client with caching, rate limiting, and retries"""
    
    def __init__(self):
        # 1. Mistral (French & Spanish)
        self.mistral_key = CONFIG.get("mistral", "api_key")
        self.mistral_client = Mistral(api_key=self.mistral_key)
        
        # 2. Hugging Face (German - Sauerkraut)
        self.hf_token = CONFIG.get("huggingface", "api_key", fallback=None)
        if self.hf_token:
            self.hf_client = InferenceClient(token=self.hf_token)
        else:
            self.hf_client = None
            logging.warning("⚠️ HuggingFace API key not found - German support disabled")

        # 3. Groq (Code / English / General / Fallback) — configured in
        # this project to serve OpenAI's open-weight gpt-oss-120b for the
        # English path (see [groq] model in config.ini), not a call to
        # OpenAI's own API. Same client, same account/quota, for both the
        # code path and the English path — see Path C / Path D below.
        self.groq_key = CONFIG.get("groq", "api_key", fallback=None)
        if self.groq_key:
            self.groq_client = Groq(api_key=self.groq_key)
        else:
            self.groq_client = None
            logging.warning("⚠️ Groq API key not found - falling back to Mistral for all")

    @with_cache
    def generate_structured_json(self, system_prompt: str, user_prompt: str, json_schema: dict, max_retries: int = 3, force_mistral: bool = False, lang_hint: str = None) -> dict:
        """
        Routes traffic to the best provider with retry logic.
        Now includes AUTO-FALLBACK for German if HF fails.

        The keys of json_schema are treated as REQUIRED in the response —
        they're passed through to _robust_json_parse so a response missing
        any of them is treated as a parse failure (and retried / eventually
        returned as {"error": ...}) instead of being silently accepted with
        null-equivalent gaps. See _robust_json_parse's docstring for why
        this matters.

        Rate limiting: the @rate_limit decorator that used to wrap this
        whole function is gone — it throttled EVERY call at Mistral's
        pace even when routing to Groq/HF (providers with their own,
        separate quotas), and gave this method its own independent pacing
        state from generate_vision_description despite both hitting
        Mistral. Each branch below now calls .wait() on the shared
        limiter for whichever provider IT actually calls, right before
        that call — see _RateLimiter's docstring for why this is shared
        rather than per-method.
        """
        expected_keys = list(json_schema.keys()) if isinstance(json_schema, dict) else None

        # force_mistral=True: always use Mistral (course generator)
        # lang_hint: use known document language instead of detecting from prompt text
        #   e.g. lang_hint="fr" for French docs, "de" for German, "en" for English
        if force_mistral:
            effective_lang = "fr"
        elif lang_hint:
            effective_lang = lang_hint
        else:
            effective_lang = None

        for attempt in range(max_retries):
            try:
                # 1. Identify Language
                # Use explicit hint/override when available; fall back to prompt detection
                lang_type = effective_lang or ModelRouter.get_language_type(user_prompt)

                # Kill switch (see MISTRAL_DISABLED above): French AND
                # Spanish would otherwise route to Path A (Mistral) below,
                # and force_mistral=True hardcodes effective_lang="fr" for
                # exactly that purpose — both languages need to be
                # overridden here, in one place, rather than patched at
                # every call site that passes force_mistral=True.
                rerouted_from_mistral = MISTRAL_DISABLED and lang_type in ("fr", "es")
                if rerouted_from_mistral:
                    original_lang_type = lang_type
                    lang_type = "en"  # → Path D (Groq)

                # 2. Prepare Schema
                schema_instruction = json.dumps(json_schema, indent=2)
                full_system_prompt = (
                    f"{system_prompt}\n\n"
                    f"### STRICT RESPONSE FORMAT:\n"
                    f"You MUST output valid JSON only. Do not use markdown blocks.\n"
                    f"Follow this schema exactly:\n{schema_instruction}"
                )

                # Reinforcement specifically for the Mistral→Groq
                # reroute: every French-language system prompt in this
                # codebase (rag_qa.py, mcq_generator.py,
                # course_orchestrator.py, evaluate_gap_reasoning.py,
                # evaluate_graph_contribution.py) relies on the
                # PERSONA/INSTRUCTION TEXT ITSELF being in French to
                # produce a French response — that worked reliably when
                # these calls genuinely went to Mistral, but non-Mistral
                # models were observed drifting into English on a
                # meaningful fraction of judge/evaluation calls even with
                # an all-French prompt, especially for shorter free-text
                # fields (comments, justifications) rather than the main
                # answer field. An explicit, langue-agnostic instruction
                # closes that gap without needing to rewrite every
                # existing French system prompt in the codebase to add
                # this themselves. Scoped to genuine French reroutes only
                # (original_lang_type == "fr") — a Spanish reroute has no
                # such hardcoded-French-persona assumption to reinforce.
                if rerouted_from_mistral and original_lang_type == "fr":
                    full_system_prompt += (
                        "\n\n### LANGUE OBLIGATOIRE (IMPORTANT):\n"
                        "Tous les champs texte de ta réponse JSON — y compris les champs "
                        "courts comme 'comment', 'justification', 'summary', etc. — DOIVENT "
                        "être rédigés ENTIÈREMENT en français, sans aucun mot ni phrase en "
                        "anglais, même si le texte source fourni contient des passages en "
                        "anglais ou si la question elle-même te semble plus naturelle à "
                        "traiter en anglais."
                    )

                content = ""

                # 3. FOUR-WAY ROUTING LOGIC
                if lang_type in ("fr", "es"):
                    # --- PATH A: MISTRAL (French & Spanish) ---
                    model_id = CONFIG.get("mistral", "model", fallback="mistral-large-latest")
                    logging.info(f"🇫🇷🇪🇸 Routing to Mistral: {model_id}")

                    _MISTRAL_RATE_LIMITER.wait()
                    response = self.mistral_client.chat.complete(
                        model=model_id,
                        messages=[
                            {"role": "system", "content": full_system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        response_format={"type": "json_object"},
                        temperature=0.1
                    )
                    content = response.choices[0].message.content.strip()

                elif lang_type == "de" and self.hf_client:
                    # --- PATH B: HUGGING FACE (Sauerkraut) WITH FALLBACK ---
                    model_id = CONFIG.get("huggingface", "de_model", fallback="VAGOsolutions/SauerkrautLM-70b-v1")
                    logging.info(f"🇩🇪 Routing to Hugging Face (Sauerkraut): {model_id}")

                    try:
                        # Try Sauerkraut first — separate account/quota
                        # from Mistral/Groq, so no shared limiter needed.
                        response = self.hf_client.chat_completion(
                            model=model_id,
                            messages=[
                                {"role": "system", "content": full_system_prompt},
                                {"role": "user", "content": user_prompt}
                            ],
                            max_tokens=4000, 
                            temperature=0.1,
                            stream=False
                        )
                        content = response.choices[0].message.content.strip()
                    
                    except Exception as hf_error:
                        # 🚨 FALLBACK TRIGGERED
                        logging.warning(f"⚠️ Sauerkraut Failed ({hf_error}). Switching to Groq Llama 3.")
                        
                        if self.groq_client:
                            # Use Groq logic directly here
                            model_id = CONFIG.get("groq", "model", fallback="llama-3.3-70b-versatile")
                            _GROQ_RATE_LIMITER.wait()
                            response = self.groq_client.chat.completions.create(
                                model=model_id,
                                messages=[
                                    {"role": "system", "content": full_system_prompt},
                                    {"role": "user", "content": user_prompt}
                                ],
                                response_format={"type": "json_object"},
                                temperature=0.1,
                                max_tokens=4096
                            )
                            content = response.choices[0].message.content.strip()
                        else:
                            # If no Groq, re-raise error to outer loop (which might try Mistral next if we added that logic, or just fail)
                            raise hf_error

                else:
                    # --- PATH C: GROQ (English / Code) or Fallback ---
                    # Covers lang_type in {"en", "code"}, plus the
                    # de-without-hf_client case (German requested but no
                    # HuggingFace key configured) and any lang_type this
                    # router doesn't otherwise recognize. The English path
                    # is served by Groq too — in this project's config,
                    # [groq] model = openai/gpt-oss-120b, i.e. OpenAI's
                    # open-weight model served through Groq's API, not a
                    # call to OpenAI's own API — so there's a single Groq
                    # branch rather than a separate OpenAI one.
                    if self.groq_client:
                        model_id = CONFIG.get("groq", "model", fallback="llama-3.3-70b-versatile")
                        logging.info(f"⚡ Routing to Groq (Speed): {model_id}")

                        _GROQ_RATE_LIMITER.wait()
                        response = self.groq_client.chat.completions.create(
                            model=model_id,
                            messages=[
                                {"role": "system", "content": full_system_prompt},
                                {"role": "user", "content": user_prompt}
                            ],
                            response_format={"type": "json_object"},
                            temperature=0.1,
                            max_tokens=4096
                        )
                        content = response.choices[0].message.content.strip()
                    else:
                        # Fallback to Mistral if Groq unavailable
                        if MISTRAL_DISABLED:
                            raise RuntimeError(
                                "Groq client unavailable and Mistral is disabled "
                                "([mistral] disabled = true) — no provider left to "
                                "route this request to."
                            )
                        logging.info("⚡ Groq unavailable, falling back to Mistral")
                        model_id = CONFIG.get("mistral", "model", fallback="mistral-large-latest")

                        _MISTRAL_RATE_LIMITER.wait()
                        response = self.mistral_client.chat.complete(
                            model=model_id,
                            messages=[
                                {"role": "system", "content": full_system_prompt},
                                {"role": "user", "content": user_prompt}
                            ],
                            response_format={"type": "json_object"},
                            temperature=0.1
                        )
                        content = response.choices[0].message.content.strip()

                # 4. Robust parse — handles French colons, trailing commas, fences,
                #    AND now validates that every key the caller's schema requires
                #    actually made it into the response (see _robust_json_parse).
                parsed = _robust_json_parse(content, expected_keys=expected_keys)
                if "error" not in parsed:
                    return parsed

                logging.warning(f"⚠️ JSON decode/validation error (attempt {attempt + 1}/{max_retries}): {parsed.get('error')}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return parsed
                
            except Exception as e:
                err_str = str(e)
                logging.error(f"⚠️ Generation error (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    if "429" in err_str or "rate_limit" in err_str.lower() or "rate limit" in err_str.lower():
                        wait = 60
                        logging.warning(
                            f"⏳ Rate limited — waiting ~{wait}s before retry... "
                            f"(if this keeps happening across multiple retries, it's likely "
                            f"NOT a pacing issue — check for other processes hitting the same "
                            f"API key concurrently, or an account-level quota/limit lower than "
                            f"configured)"
                        )
                        _sleep_with_jitter(wait)
                    else:
                        time.sleep(2 ** attempt)
                    continue
                return {"error": str(e)}
        
        return {"error": "Max retries exceeded"}

    def generate_vision_description(self, image_source: str, system_prompt: str = None, max_retries: int = 2) -> str:
        """
        Describes an image using Mistral's vision-capable model.

        image_source: either a public http(s) URL, or a base64 data URI
        (e.g. "data:image/png;base64,....") for locally-extracted images
        (PDF-embedded figures) that don't have a public URL.

        Note: Mistral retired the standalone "pixtral-12b" endpoint —
        vision is now handled by the flagship chat model (mistral-large-latest
        as of this writing). The model id is configurable via
        [mistral] vision_model in config.ini in case that changes again.

        Rate limiting: shares _MISTRAL_RATE_LIMITER with
        generate_structured_json's Mistral-bound paths — same account,
        same quota, same limiter instance — see _RateLimiter's docstring.
        """
        if not image_source:
            return ""

        if MISTRAL_DISABLED:
            logging.info(
                "⏩ Skipping image captioning — [mistral] disabled = true and "
                "no vision fallback exists for Groq in this client."
            )
            return ""

        system_prompt = system_prompt or CURRENT_DOMAIN.build_image_caption_system_prompt()
        model_id = CONFIG.get("mistral", "vision_model", fallback="mistral-large-latest")

        for attempt in range(max_retries):
            try:
                _MISTRAL_RATE_LIMITER.wait()
                response = self.mistral_client.chat.complete(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Décris cette image."},
                                {"type": "image_url", "image_url": image_source},
                            ],
                        },
                    ],
                    temperature=0.1,
                )
                content = response.choices[0].message.content
                return content.strip() if content else ""
            except Exception as e:
                err_str = str(e)
                logging.error(f"⚠️ Vision generation error (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    if "429" in err_str or "rate_limit" in err_str.lower() or "rate limit" in err_str.lower():
                        wait = 60
                        logging.warning(f"⏳ Rate limited — waiting ~{wait}s before retry...")
                        _sleep_with_jitter(wait)
                    else:
                        time.sleep(2 ** attempt)
                    continue
                return ""
        return ""

    def get_agno_scraper_agent(self, instructions: list[str], tools: list = None) -> Agent:
        """
        Agents still use Mistral for maximum stability in tool use.
        """
        mistral_model_id = CONFIG.get("mistral", "model", fallback="mistral-large-latest")
        mistral_model = MistralChat(id=mistral_model_id, api_key=self.mistral_key)
        
        return Agent(
            name="Multilingual BTP Scraper",
            model=mistral_model, 
            instructions=instructions,
            tools=tools,
            markdown=True
        )
    
    def verify_answer(self, answer: str, knowledge_base: str, language: str = "fr") -> str:
        """Disabled by default. Enable with verify_answers = true in [rag] config."""
        if not CONFIG.getboolean("rag", "verify_answers", fallback=False):
            return answer
        return answer  # placeholder — enable when on paid tier

    def clear_cache(self):
        """Clear the LLM response cache"""
        global _llm_cache
        _llm_cache = {}
        logging.info("🗑️ LLM cache cleared")

# Global singleton instance
LLM_CORE = LLMClient()