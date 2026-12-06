import json
import os
import logging
import time
import re
import random
import uuid
import fitz  # PyMuPDF
from datetime import datetime
from tqdm import tqdm
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright

# --- AGNO IMPORTS ---
from agno.tools import Toolkit

# --- CORE ARCHITECTURE IMPORTS ---
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core.mongo_manager import MONGO_CORE
from src.core.file_manager import compute_sha256
from src.core.llm_client import LLM_CORE

# Temporary PDF downloads (deleted once read). Anchored on the project root
# rather than the current working directory.
TEMP_DOWNLOAD_DIR = CONFIG.get_path("paths", "temp_download_dir", fallback="data/tmp")
os.makedirs(TEMP_DOWNLOAD_DIR, exist_ok=True)

# ==========================================================
# 1. URL CONTENT SCORER
# ==========================================================

# Regex patterns that suggest a URL points to real technical content.
# These are generic institutional/document terms that apply across domains
# (not just BTP) — domain-specific extras (e.g. "/dtu", "/eurocode" for BTP)
# come from the active domain profile and are merged in below.
_GENERIC_CONTENT_SIGNALS = [
    r'/publication', r'/guide', r'/fiche', r'/brochure',
    r'/document', r'/ressource', r'/technique', r'/prevention',
    r'\.pdf$', r'/norme', r'/reglementation',
    r'/medien', r'/downloads', r'/telecharger',
    r'/etude', r'/rapport', r'/note', r'/circulaire',
]
_CONTENT_SIGNALS = _GENERIC_CONTENT_SIGNALS + CURRENT_DOMAIN.scraper_content_signals

# Regex patterns that suggest a URL is navigation / noise
_NOISE_SIGNALS = [
    r'/qui-sommes-nous', r'/gouvernance', r'/equipe', r'/histoire',
    r'/partenaire', r'/vision', r'/innovation', r'/rejoindre',
    r'/plan-du-site', r'/contact', r'/agenda', r'/video',
    r'/lettre-information', r'/affiche', r'/dans-ce-numero',
    r'/(login|signin|signup|connexion|inscription)',
    r'/(twitter|facebook|linkedin|youtube|instagram)',
    r'\.(jpg|jpeg|png|gif|svg|mp4|zip|exe|css|js)$',
    r'/tag/', r'/categorie/', r'/category/', r'/author/',
    r'/imgs/', r'/image/', r'/images/', r'/media/', r'/assets/', r'/static/',
    r'/profil', r'/compte', r'/panier', r'/cart',
    r'/actualite(?!.*technique)', r'/news(?!.*technique)',
    r'/presse', r'/communique',
]

# URL PATH patterns that indicate an authentication / session gateway
# rather than actual content — e.g. "/api/connect?redirectTo=...".
# These pages return the SAME login-wall content regardless of what
# `redirectTo` (or similar) target is encoded in the query string, so
# scraping them produces junk duplicate content, and — before the doc_id
# fix below — silently overwrote each other in Mongo since they all
# collapsed to the same path-only document_id.
#
# This is checked on the URL's PATH ONLY (never the query string), since
# the point is to catch the gateway itself regardless of what content it
# was trying to redirect to.
_AUTH_GATEWAY_PATTERNS = [
    r'/api/connect', r'/api/auth', r'/api/session',
    r'/(login|signin|log-in|sign-in)(/|$)',
    r'/(logout|signout)(/|$)',
    r'/oauth', r'/sso', r'/connexion(/|$)',
    r'/wp-login\.php',
]


def is_auth_gateway_url(url: str) -> bool:
    """
    True if this URL's path looks like an authentication/session gateway
    (login endpoints, OAuth/SSO redirectors, etc.) rather than a real
    content page. These should never be scraped directly — whatever
    content they were meant to lead to sits behind a login wall this
    pipeline has no credentials for, and scraping the gateway itself just
    captures the login page's boilerplate.
    """
    try:
        path = urlparse(url).path.lower()
    except Exception:
        return False
    return any(re.search(pattern, path) for pattern in _AUTH_GATEWAY_PATTERNS)


def score_url(url: str) -> int:
    """
    Score a URL by how likely it is to contain useful technical content
    for the active domain (generic signals + domain-specific extras).

    Positive score  → keep
    Zero            → neutral (keep, but deprioritised)
    Negative score  → discard

    Scoring rules:
      +1  per content signal matched
      -2  per noise signal matched  (penalise harder than reward)
      +3  if URL ends in .pdf
      +1  if path depth >= 3        (deep paths = specific content)
      -1  if path depth <= 1        (shallow paths = navigation)
      +1  if slug is >= 20 chars    (long slug = descriptive article URL)
    """
    if is_auth_gateway_url(url):
        return -99  # hard discard — never worth harvesting as content

    url_lower = url.lower()
    score = 0

    for pattern in _CONTENT_SIGNALS:
        if re.search(pattern, url_lower):
            score += 1

    for pattern in _NOISE_SIGNALS:
        if re.search(pattern, url_lower):
            score -= 2

    # File extension boost
    if url_lower.endswith('.pdf'):
        score += 3

    # Path depth heuristic
    try:
        path = urlparse(url).path
        depth = len([p for p in path.split('/') if p])
        if depth >= 3:
            score += 1
        elif depth <= 1:
            score -= 1

        # Long slug heuristic — descriptive article URLs tend to be long
        slug = path.rstrip('/').split('/')[-1]
        if len(slug) >= 20:
            score += 1
    except Exception:
        pass

    return score


# ==========================================================
# 2. URL CLASSIFIER
# ==========================================================

def classify_url_mode(url: str) -> str:
    """Decides if a URL is a 'HUB' (list/index page) or 'DIRECT' (single document)."""
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    path = parsed.path.lower()
    query = parsed.query.lower()

    # Always treat document viewers as DIRECT
    if "scribd.com" in domain:
        return "DIRECT"
    if "calameo.com" in domain:
        return "DIRECT"
    if "slideshare.net" in domain:
        return "DIRECT"
    if "inrs.fr" in domain and ("media.html" in path or "refinrs=" in query):
        return "DIRECT"
    if url.lower().endswith(('.pdf', '.docx', '.txt')):
        return "DIRECT"

    # Known hub domains / patterns — comes entirely from the active domain
    # profile (domains/*.yaml); empty by default for a new domain
    hub_domains = CURRENT_DOMAIN.scraper_hub_domains

    # Explicit, auditable fast-path: exact fragments we already know are
    # listing/index pages on hub sites we've scraped before.
    hub_path_fragments = [
        "/ressources", "/thematique", "/publications", "/medien",
        "/outils", "/fiches", "/guides", "/documentation",
        "/nos-ressources", "/nos-outils", "/mediensuche",
        "/centre-de-ressources", "/liste",
    ]

    # Broader fallback: catches compound/hyphenated variants we haven't
    # hardcoded yet — e.g. "centre-de-ressources" contains "ressource" but
    # not the literal "/ressources" substring the exact-fragment list
    # above expects, so a plain `in` check misses it. This regex matches
    # the keyword whether it's a standalone path segment ("/ressources")
    # or joined by a hyphen ("centre-de-ressources", "nos-guides-pratiques").
    hub_keywords = [
        "ressource", "thematique", "publication", "medien",
        "outil", "fiche", "guide", "documentation", "mediensuche",
    ]
    hub_keyword_pattern = re.compile(
        r"(^|[-/])(" + "|".join(hub_keywords) + r")"
    )

    for d in hub_domains:
        if d in domain:
            # Only treat as HUB if on a listing/index path
            if any(frag in path for frag in hub_path_fragments):
                return "HUB"
            if hub_keyword_pattern.search(path):
                return "HUB"
            if path in ("", "/"):
                return "HUB"

    return "DIRECT"

# ==========================================================
# 3. ROBUST JSON PARSER
# ==========================================================

def clean_and_parse_json(json_text: str):
    """Parses JSON safely with multiple fallback strategies."""
    if not json_text:
        return {}

    match = re.search(r'```json\s*(.*?)\s*```', json_text, re.DOTALL)
    if match:
        json_text = match.group(1)
    else:
        start = json_text.find('{')
        end = json_text.rfind('}') + 1
        if start != -1 and end > start:
            json_text = json_text[start:end]

    try:
        return json.loads(json_text, strict=False)
    except json.JSONDecodeError:
        json_text = re.sub(r'(?<!\\)\n', r'\\n', json_text)
        json_text = re.sub(r'(?<!\\)\r', r'', json_text)
        json_text = re.sub(r'(?<!\\)\t', r'\\t', json_text)
        try:
            return json.loads(json_text, strict=False)
        except Exception:
            return {}

# ==========================================================
# 4. RATE LIMIT WRAPPER
# ==========================================================

def run_agent_with_retry(agent, prompt, max_retries=3):
    """
    Wraps agent.run() with exponential backoff for 429 / rate-limit errors.

    Also enforces a minimum 5-second pause before every call so rapid
    multi-tool sequences (navigate -> click -> read_pdf) don't saturate
    the provider's per-minute request limit.
    """
    for attempt in range(max_retries):
        try:
            # Inter-agent delay with jitter — gives Mistral's per-minute window
            # time to recover between consecutive URL scrapes
            time.sleep(random.uniform(8, 15))
            return agent.run(prompt)
        except Exception as e:
            error_str = str(e)
            error_lower = error_str.lower()
            if "tool_use_failed" in error_lower or "failed to call a function" in error_lower:
                # Groq/Llama malformed tool-call — rebuild agent with Mistral and retry
                logging.warning("⚠️ Agent tool-call formatting error — rebuilding with Mistral fallback")
                try:
                    from src.core.llm_client import LLM_CORE as _llm
                    from agno.models.mistral import MistralChat as _MC
                    from src.core.config_loader import CONFIG as _CFG
                    _mid = _CFG.get("mistral", "model", fallback="mistral-large-latest")
                    _model = _MC(id=_mid, api_key=_llm.mistral_key)
                    agent.model = _model
                    logging.info(f"🔄 Agent rebuilt with Mistral: {_mid}")
                except Exception as _e:
                    logging.warning(f"Could not rebuild with Mistral: {_e}")
                time.sleep(5)

            elif "429" in error_str or "rate limit" in error_lower or "too many requests" in error_lower:
                # Try to parse exact wait time from error message
                # Groq format:  "Please try again in 13m43.392s"
                # Mistral 1300: no wait time given — use exponential backoff
                wait_time = (attempt + 1) * 90  # default: 90s, 180s, 270s
                retry_match = re.search(
                    r"try again in\s+(?:(\d+)m)?(\d+(?:\.\d+)?)s", error_str
                )
                if retry_match:
                    minutes = int(retry_match.group(1) or 0)
                    seconds = float(retry_match.group(2) or 0)
                    wait_time = int(minutes * 60 + seconds) + 15  # +15s buffer
                print(f"  Rate Limit Hit. Cooling down for {wait_time}s... "
                      f"(Attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
            elif "tool_use_failed" in error_str or (
                "400" in error_str and "failed_generation" in error_str
            ):
                # Groq/Llama malformed tool call — not a transient error, skip URL
                logging.warning("⚠️ Agent tool-call formatting error — skipping URL")
                raise e
            else:
                raise e

    raise Exception("Max retries exceeded for Agent execution.")

# ==========================================================
# 5. CRAWLER TOOLKIT
# ==========================================================

class InteractiveBrowserToolkit(Toolkit):
    def __init__(self, headless=True):
        super().__init__(name="interactive_browser")
        self.headless = headless
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self.downloaded_files = []

        self.register(self.start_browser)
        self.register(self.navigate_and_scan)
        self.register(self.click_element)
        self.register(self.read_downloaded_pdf)
        self.register(self.get_webpage_text)
        self.register(self.stop_browser)

    # ------------------------------------------------------------------
    # Browser lifecycle
    # ------------------------------------------------------------------

    def start_browser(self):
        if self.playwright:
            return "Browser already running."
        try:
            self.playwright = sync_playwright().start()
            self.browser = self.playwright.chromium.launch(headless=self.headless)
            self.context = self.browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                accept_downloads=True,
                locale="fr-FR",
            )
            self.page = self.context.new_page()
            return "Browser started successfully."
        except Exception as e:
            return f"Failed to start browser: {e}"

    # ------------------------------------------------------------------
    # Smart scraper — zero LLM calls for deterministic pages
    # ------------------------------------------------------------------

    def smart_scrape(self, url: str) -> dict | None:
        """
        Attempt to scrape a URL using pure Playwright logic, with no LLM calls.

        Strategy (in order):
          1. If URL ends in .pdf  → download and read directly
          2. Navigate to page     → if a single clear PDF link exists, download it
          3. Read page text       → if enough text content found, return it
          4. Return None          → caller falls back to the LLM agent

        Returns a dict compatible with parse_agent_payload output:
          {raw_text, page_map, section_headings, total_pages, title, language}
        or None if the page needs agent reasoning.
        """
        if not self.page:
            self.start_browser()

        try:
            # ── Step 1: Direct PDF URL ────────────────────────────────────
            if url.lower().endswith(".pdf") or ".pdf?" in url.lower():
                print(f"  ⚡ Smart scrape: direct PDF")
                try:
                    import requests as _requests
                    # Use requests for direct PDF downloads — Playwright's goto()
                    # throws "Download is starting" for PDFs on many servers
                    headers = {"User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/120.0.0.0 Safari/537.36"
                    )}
                    r = _requests.get(url, headers=headers, timeout=30, stream=True)
                    r.raise_for_status()
                    save_path = str(TEMP_DOWNLOAD_DIR / f"temp_{uuid.uuid4().hex}.pdf")
                    with open(save_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
                    self.downloaded_files.append(save_path)
                    pdf_result = self.read_downloaded_pdf()
                    if isinstance(pdf_result, str) and len(pdf_result) > 200:
                        nested = clean_and_parse_json(pdf_result) if "{" in pdf_result else {}
                        raw_text = nested.get("text", pdf_result)
                        print(f"  ⚡ Smart scrape: PDF read ({len(raw_text)} chars), processing with LLM")
                        llm_result = _process_raw_content_with_llm(raw_text, url)
                        if llm_result:
                            llm_result["page_map"] = nested.get("pages", [])
                            llm_result["section_headings"] = nested.get("headings", [])
                            llm_result["total_pages"] = nested.get("total_pages", 1)
                            llm_result["images"] = nested.get("images", [])
                            return llm_result
                except Exception as e:
                    print(f"  ⚠️ Direct PDF download failed: {e}")
                    return None

            # ── Step 2: Navigate and look for PDF links ───────────────────
            print(f"  ⚡ Smart scrape: navigating")
            self.page.goto(url, timeout=45000, wait_until="domcontentloaded")
            # Wait for any JS redirects to settle
            time.sleep(3)
            try:
                self.page.wait_for_load_state("networkidle", timeout=8000)
            except Exception:
                pass

            # Auto-dismiss cookie banners
            try:
                self.page.evaluate("""() => {
                    const terms = ['tout accepter','accepter','accept all','ok',"j'accepte",'autoriser'];
                    const btn = Array.from(document.querySelectorAll('button,a')).find(
                        el => terms.some(t => el.innerText.toLowerCase().includes(t)) && el.innerText.length < 50
                    );
                    if (btn) btn.click();
                }""")
                time.sleep(1)
            except Exception:
                pass

            # Collect all PDF href links — retry once if context was destroyed by navigation
            try:
                pdf_links = self.page.evaluate("""() => {
                    return Array.from(document.querySelectorAll('a[href$=".pdf"], a[href*=".pdf?"]'))
                        .map(a => a.href)
                        .filter(h => h && h.startsWith('http'));
                }""")
            except Exception as ctx_err:
                if "context was destroyed" in str(ctx_err).lower() or "execution context" in str(ctx_err).lower():
                    # Page navigated mid-evaluation — wait and retry once
                    time.sleep(3)
                    try:
                        self.page.wait_for_load_state("domcontentloaded", timeout=10000)
                        pdf_links = self.page.evaluate("""() => {
                            return Array.from(document.querySelectorAll('a[href$=".pdf"], a[href*=".pdf?"]'))
                                .map(a => a.href)
                                .filter(h => h && h.startsWith('http'));
                        }""")
                    except Exception:
                        pdf_links = []
                else:
                    pdf_links = []

            # If exactly one PDF link — download it unambiguously via requests
            # (Playwright's expect_download times out on servers that serve PDFs
            #  via redirect or inline Content-Disposition — use requests instead)
            if len(pdf_links) == 1:
                print(f"  ⚡ Smart scrape: single PDF found, downloading")
                try:
                    import requests as _requests
                    headers = {"User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/120.0.0.0 Safari/537.36"
                    )}
                    r = _requests.get(pdf_links[0], headers=headers, timeout=30, stream=True)
                    r.raise_for_status()
                    save_path = str(TEMP_DOWNLOAD_DIR / f"temp_{uuid.uuid4().hex}.pdf")
                    with open(save_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
                    self.downloaded_files.append(save_path)
                    pdf_result = self.read_downloaded_pdf()
                    if isinstance(pdf_result, str) and len(pdf_result) > 200:
                        nested = clean_and_parse_json(pdf_result) if "{" in pdf_result else {}
                        raw_text = nested.get("text", pdf_result)
                        print(f"  ⚡ Smart scrape: PDF read ({len(raw_text)} chars), processing with LLM")
                        llm_result = _process_raw_content_with_llm(raw_text, url)
                        if llm_result:
                            llm_result["page_map"] = nested.get("pages", [])
                            llm_result["section_headings"] = nested.get("headings", [])
                            llm_result["total_pages"] = nested.get("total_pages", 1)
                            llm_result["images"] = nested.get("images", [])
                            return llm_result
                except Exception as e:
                    print(f"  ⚠️ Single PDF download failed: {e}")

            # ── Step 3: Read page text, then process with LLM ───────────
            # Retry get_webpage_text once if execution context was destroyed
            page_data = ""
            for _attempt in range(2):
                try:
                    page_data = self.get_webpage_text()
                    break
                except Exception as _e:
                    if "context was destroyed" in str(_e) and _attempt == 0:
                        time.sleep(3)
                        try:
                            self.page.wait_for_load_state("domcontentloaded", timeout=10000)
                        except Exception:
                            pass
                    else:
                        break
            if isinstance(page_data, str) and len(page_data) > 500:
                nested = clean_and_parse_json(page_data) if "{" in page_data else {}
                text = nested.get("text", page_data)
                if len(text.strip()) > 300:
                    print(f"  ⚡ Smart scrape: page text extracted ({len(text)} chars), processing with LLM")
                    llm_result = _process_raw_content_with_llm(text, url)
                    if llm_result:
                        llm_result["page_map"] = nested.get("pages", [])
                        llm_result["section_headings"] = nested.get("headings", [])
                        llm_result["total_pages"] = 1
                        llm_result["images"] = [
                            {"source_type": "url", "url": u, "page": None}
                            for u in nested.get("image_urls", [])
                        ]
                        return llm_result

            # ── Step 4: Ambiguous — needs full agent reasoning ────────────
            print(f"  ⚡ Smart scrape: inconclusive ({len(pdf_links)} PDFs found), escalating to agent")
            return None

        except Exception as e:
            err = str(e)
            # Dead URL — don't waste an agent call on it
            if "ERR_CONNECTION_TIMED_OUT" in err or "ERR_NAME_NOT_RESOLVED" in err:
                print(f"  ⏭️  Skipping unreachable URL: {e}")
                return "UNREACHABLE"
            print(f"  ⚠️ Smart scrape error: {e}")
            return None

    def stop_browser(self):
        try:
            if self.browser:
                self.browser.close()
            if self.playwright:
                self.playwright.stop()
        except Exception:
            pass
        finally:
            self.browser = None
            self.playwright = None
            self.context = None
            self.page = None

    # ------------------------------------------------------------------
    # Hub link harvester  (now with pagination support)
    # ------------------------------------------------------------------

    def _looks_like_catalog(self, url: str) -> bool:
        """
        Returns True if a URL looks like another index/catalog page
        rather than actual content — used to decide whether to recurse.
        """
        catalog_fragments = [
            '/publications', '/documentation', '/ressources', '/resources',
            '/medien', '/mediathek', '/knowledge', '/knowledge-items',
            '/themen', '/nos-ressources', '/nos-outils', '/standards',
            '/codes', '/richtlinien', '/loesungen', '/fachwissen',
            '/publications/', '/catalog', '/catalogue', '/library',
        ]
        path = urlparse(url).path.lower().rstrip('/')
        return any(path.endswith(frag.rstrip('/')) or frag in path
                   for frag in catalog_fragments)

    def _harvest_one_page(
        self, page_url: str, base_domain: str, seen: set, limit: int
    ) -> tuple[list[tuple[int, str]], str | None]:
        """
        Scrape one page for scored links + optional next-page URL.
        Returns (scored_links, next_url).
        """
        try:
            self.page.goto(page_url, timeout=45000, wait_until="domcontentloaded")
            try:
                self.page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass
            time.sleep(2)
            self.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(1)

            hrefs = self.page.evaluate("""() => {
                return Array.from(document.querySelectorAll('a[href]'))
                       .map(a => a.href);
            }""")

            scored = []
            for link in hrefs:
                if not link or not link.strip():
                    continue
                if link.lower().startswith('javascript:'):
                    continue
                if '#' in link:
                    continue
                parsed = urlparse(link)
                if parsed.netloc and parsed.netloc != base_domain:
                    continue
                if link in seen:
                    continue
                s = score_url(link)
                if s >= 0:
                    scored.append((s, link))
            scored.sort(key=lambda x: x[0], reverse=True)

            next_url = self.page.evaluate("""() => {
                const sel = [
                    'a[rel="next"]', 'a.next', 'a.pagination-next',
                    'a[aria-label*="suivant"]', 'a[aria-label*="next"]',
                    '.pagination .active + li a', 'li.next a',
                ].join(', ');
                const el = document.querySelector(sel);
                return el ? el.href : null;
            }""")

            return scored, next_url

        except Exception as e:
            print(f"  ⚠️ Harvest page failed ({page_url}): {e}")
            return [], None

    def harvest_links(self, seed_url: str, limit: int = 30, max_depth: int = 2) -> list[str]:
        """
        Harvests content links from a hub/index page.

        - Follows pagination at each level.
        - Recurses into sub-catalog pages (depth <= max_depth) so that
          a catalog-of-catalogs is traversed down to actual content.
        - Content links (score > 0, not catalog-shaped) are collected.
        - Catalog-shaped links (score >= 0, looks like another index) are
          queued for recursion if depth allows.

        Auth-gateway links (e.g. "/api/connect?redirectTo=...") are
        excluded here too — score_url() returns -99 for them, which fails
        the `s >= 0` keep-check below, same as any other noise link.
        """
        print(f"  🔍 Harvesting links from HUB: {seed_url} (max_depth={max_depth})")

        if not self.page:
            self.start_browser()

        base_domain = urlparse(seed_url).netloc
        all_content_links: list[str] = []
        seen: set[str] = {seed_url}

        # Queue entries: (url, depth)
        catalog_queue: list[tuple[str, int]] = [(seed_url, 0)]
        visited_catalogs: set[str] = set()

        while catalog_queue and len(all_content_links) < limit:
            catalog_url, depth = catalog_queue.pop(0)
            if catalog_url in visited_catalogs:
                continue
            visited_catalogs.add(catalog_url)

            if depth > 0:
                print(f"  🔎 Recursing into sub-catalog (depth {depth}): {catalog_url}")

            # Follow pagination at this catalog level
            page_url = catalog_url
            visited_pages: set[str] = set()

            while page_url and page_url not in visited_pages and len(all_content_links) < limit:
                visited_pages.add(page_url)
                scored, next_url = self._harvest_one_page(page_url, base_domain, seen, limit)

                for s, link in scored:
                    if len(all_content_links) >= limit:
                        break
                    seen.add(link)
                    if self._looks_like_catalog(link) and depth < max_depth:
                        # Queue for recursion rather than treating as content
                        if link not in visited_catalogs:
                            catalog_queue.append((link, depth + 1))
                            logging.debug(f"    [sub-catalog depth={depth+1}] {link}")
                    else:
                        all_content_links.append(link)
                        logging.debug(f"    [score={s:+d} depth={depth}] {link}")

                page_url = next_url if (next_url and next_url not in visited_pages) else None

        print(f"  ✅ Found {len(all_content_links)} content links in Hub.")
        return all_content_links

    # ------------------------------------------------------------------
    # Agent-callable tools
    # ------------------------------------------------------------------

    def navigate_and_scan(self, url: str) -> str:
        """Navigate to a URL and return available interactive elements."""
        try:
            print(f"  🌍 AI Navigating to: {url}")
            time.sleep(random.uniform(10, 15))  # Pace intra-agent tool calls (Mistral ~5-10 RPM)

            if url.lower().endswith(".pdf"):
                try:
                    with self.page.expect_download(timeout=30000) as dl_info:
                        self.page.goto(url, wait_until="commit")
                    dl = dl_info.value
                    save_path = str(TEMP_DOWNLOAD_DIR / f"temp_{uuid.uuid4().hex}_{dl.suggested_filename}")
                    dl.save_as(save_path)
                    self.downloaded_files.append(save_path)
                    return f"SUCCESS: Direct PDF downloaded to {save_path}. Use 'read_downloaded_pdf'."
                except Exception as e:
                    return f"Error downloading PDF directly: {e}"

            self.page.goto(url, timeout=45000, wait_until="domcontentloaded")
            time.sleep(4)

            # Auto-dismiss cookie banners
            try:
                self.page.evaluate("""() => {
                    const terms = [
                        'tout accepter', 'accepter', 'accept all', 'ok',
                        "j'accepte", 'autoriser', 'agree', 'zustimmen',
                    ];
                    const buttons = Array.from(
                        document.querySelectorAll('button, a, div[role="button"]')
                    );
                    const btn = buttons.find(el => {
                        const t = el.innerText.toLowerCase();
                        return terms.some(term => t.includes(term)) && t.length < 50;
                    });
                    if (btn) btn.click();
                }""")
                time.sleep(1)
            except Exception:
                pass

            elements = self.page.evaluate("""() => {
                let items = [];

                // PDF links: use href directly if link text is empty or looks like a URL
                document.querySelectorAll('a[href$=".pdf"], a[href*=".pdf?"]').forEach(el => {
                    const text = el.innerText.trim();
                    const href = el.href || el.getAttribute('href') || '';
                    if (!href) return;
                    if (text && text.length > 3 && !text.match(/^https?:/)) {
                        items.push('DOWNLOAD_OPTION: "' + text + '"');
                    } else {
                        items.push('DIRECT_PDF_URL: ' + href);
                    }
                });

                if (items.length < 5) {
                    document.querySelectorAll('a, button, div[role="button"]').forEach(el => {
                        const text = el.innerText.toLowerCase();
                        if (
                            text.includes('télécharger') || text.includes('consulter') ||
                            text.includes('download') || text.includes('voir le pdf') ||
                            text.includes('herunterladen') || text.includes('descargar')
                        ) {
                            items.push('DOWNLOAD_OPTION: "' + el.innerText.trim() + '"');
                        }
                    });
                }
                return [...new Set(items)].slice(0, 10);
            }""")

            if not elements:
                return (
                    "Page loaded. No obvious download buttons found. "
                    "The document might be displayed directly. "
                    "YOU SHOULD USE 'get_webpage_text' NOW."
                )

            # If direct PDF URLs were found, navigate to the first one immediately
            # in Python — don't give the agent a choice, it may ignore the hint
            direct_pdfs = [e for e in elements if e.startswith("DIRECT_PDF_URL:")]
            other = [e for e in elements if not e.startswith("DIRECT_PDF_URL:")]

            if direct_pdfs:
                first_pdf = direct_pdfs[0].replace("DIRECT_PDF_URL:", "").strip()
                print(f"  📎 Auto-navigating to direct PDF: {first_pdf}")
                return self.navigate_and_scan(first_pdf)

            return "PAGE LOADED. Interactive Elements:\n" + "\n".join(other)

        except Exception as e:
            return f"Error navigating to {url}: {e}"

    def click_element(self, text_identifier: str) -> str:
        """Click a download button identified by its visible text."""
        time.sleep(random.uniform(10, 15))  # Pace intra-agent tool calls (Mistral ~5-10 RPM)
        print(f"  🖱️ AI Clicking: '{text_identifier}'")
        try:
            clean_text = (
                text_identifier
                .replace('DOWNLOAD_OPTION:', '')
                .replace('"', '')
                .replace('(Direct PDF)', '')
                .strip()
            )

            with self.page.expect_download(timeout=15000) as dl_info:
                try:
                    self.page.locator(f"text={clean_text}").first.click(timeout=3000)
                except Exception:
                    try:
                        self.page.locator(f"text={clean_text}").first.click(
                            force=True, timeout=3000
                        )
                    except Exception:
                        self.page.evaluate(f"""() => {{
                            const el = Array.from(
                                document.querySelectorAll('a, button')
                            ).find(e => e.innerText.includes('{clean_text}'));
                            if (el) el.click();
                        }}""")

            dl = dl_info.value
            save_path = str(TEMP_DOWNLOAD_DIR / f"temp_{uuid.uuid4().hex}_{dl.suggested_filename}")
            dl.save_as(save_path)
            self.downloaded_files.append(save_path)
            return f"SUCCESS: Downloaded file to {save_path}."

        except Exception as e:
            print(f"  ⚠️ Click failed: {e}")
            # If browser context died, signal the agent to use get_webpage_text instead
            if self.page is None or "NoneType" in str(e):
                return "ACTION FAILED: Browser context lost. Use 'get_webpage_text' to extract text from the current page instead."
            return (
                f"ACTION FAILED: Could not download. "
                f"HERE IS PAGE TEXT:\n\n{self.get_webpage_text()}"
            )

    def get_webpage_text(self) -> str:
        """
        Extract clean text from the current page.

        Strategy:
        1. Remove all non-content DOM nodes (nav, footer, ads, scripts, etc.)
        2. Prefer <main> / <article> / [role=main]; fall back to <body>
        3. Extract visible section headings for structural context
        4. Return JSON with 'text', 'headings', and 'char_count'
        """
        # Wait for page to fully settle before evaluating — prevents
        # "Execution context was destroyed" errors on JS-routed pages
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=5000)
            self.page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass
        time.sleep(1)

        try:
            # Strip non-content elements
            self.page.evaluate("""() => {
                const selectors = [
                    'script', 'style', 'nav', 'footer', 'header',
                    'iframe', 'noscript', '.cookie-banner', '.cookie-notice',
                    '.popup', '.modal', '#sidebar', '.sidebar',
                    '[aria-hidden="true"]', '.advertisement', '.ads',
                    '.breadcrumb', '.social-share', '.newsletter',
                    '.related-articles', '.comments', '#comments',
                ];
                selectors.forEach(sel =>
                    document.querySelectorAll(sel).forEach(el => el.remove())
                );
            }""")

            # Prefer semantic content container
            text = self.page.evaluate("""() => {
                const containers = [
                    'main', 'article', '[role="main"]',
                    '.main-content', '#main-content', '.content',
                    '.page-content', '#content',
                ];
                for (const sel of containers) {
                    const el = document.querySelector(sel);
                    if (el && el.innerText && el.innerText.trim().length > 200) {
                        return el.innerText;
                    }
                }
                return document.body ? document.body.innerText : '';
            }""")

            # Extract headings for section-level context
            headings = self.page.evaluate("""() => {
                return Array.from(document.querySelectorAll('h1, h2, h3, h4'))
                    .map(h => ({ level: h.tagName, text: h.innerText.trim() }))
                    .filter(h => h.text.length > 2 && h.text.length < 200);
            }""")

            # Extract prominent content images (diagrams, photos, charts) —
            # skip small/decorative ones (logos, icons, avatars, tracking
            # pixels) via size attributes and common filename patterns.
            # Uses the same [vlm] min_image_dimension threshold as the PDF
            # extraction path in read_downloaded_pdf(), so a single config
            # value controls "is this image worth a VLM call" everywhere —
            # previously this JS filter hardcoded 200 independently, which
            # meant tuning the config key silently only affected PDFs.
            min_dim = CONFIG.getint("vlm", "min_image_dimension", fallback=200)
            try:
                image_urls = self.page.evaluate("""(minDim) => {
                    const skip = /logo|icon|avatar|pixel|sprite|banner-ad|badge/i;
                    return Array.from(document.querySelectorAll('main img, article img, [role="main"] img, .content img, #content img'))
                        .filter(img => {
                            const w = img.naturalWidth || parseInt(img.getAttribute('width')) || 0;
                            const h = img.naturalHeight || parseInt(img.getAttribute('height')) || 0;
                            if (w && h && (w < minDim || h < minDim)) return false;
                            if (skip.test(img.src)) return false;
                            return img.src && img.src.startsWith('http');
                        })
                        .map(img => img.src)
                        .slice(0, 15);
                }""", min_dim)
            except Exception:
                image_urls = []

            if not text or len(text.strip()) < 100:
                # Last resort: raw page content
                text = self.page.content()

            return json.dumps({
                "text": text[:50000],
                "headings": headings[:40],
                "char_count": len(text),
                "image_urls": image_urls,
            })

        except Exception as e:
            return json.dumps({"text": "", "headings": [], "image_urls": [], "error": str(e)})

    def read_downloaded_pdf(self) -> str:
        """
        Read the last downloaded PDF file.

        Extracts text page-by-page, detects section headings via font-size
        heuristic, and returns structured JSON with per-page data so the
        pipeline can store page numbers alongside each chunk.

        Also extracts embedded images (diagrams, plans, photos) to disk so
        the silver layer can caption them with a VLM. Pages with little/no
        text but at least one extracted image are flagged via
        "image_only_pages" instead of being silently dropped.
        """
        if not self.downloaded_files:
            return json.dumps({"text": "", "pages": [], "total_pages": 0, "images": []})

        last_file = self.downloaded_files[-1]
        # Where extracted PDF images are saved — silver/image_processor.py
        # reads from here. Configurable so deployments can point it at a
        # persistent volume.
        images_dir = CONFIG.get_path("paths", "raw_images_dir", fallback="data/raw/images")
        doc_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", os.path.basename(last_file))[:60]

        MIN_IMG_DIM = CONFIG.getint("vlm", "min_image_dimension", fallback=200)

        try:
            pages_data = []
            full_text_parts = []
            extracted_images = []
            image_only_pages = []

            with fitz.open(last_file) as doc:
                for page_num, page in enumerate(doc, start=1):
                    page_text = page.get_text("text")

                    # ── Extract embedded images on this page (regardless of
                    # whether the page also has text) ────────────────────────
                    page_images_saved = []
                    try:
                        for img_idx, img_info in enumerate(page.get_images(full=True)):
                            xref = img_info[0]
                            base_image = doc.extract_image(xref)
                            width = base_image.get("width", 0)
                            height = base_image.get("height", 0)
                            # Skip tiny images — almost always icons/logos/bullets
                            if width < MIN_IMG_DIM or height < MIN_IMG_DIM:
                                continue
                            ext = base_image.get("ext", "png")
                            image_bytes = base_image["image"]
                            out_dir = images_dir / doc_slug
                            out_dir.mkdir(parents=True, exist_ok=True)
                            out_path = out_dir / f"page{page_num}_img{img_idx}.{ext}"
                            with open(out_path, "wb") as img_f:
                                img_f.write(image_bytes)
                            entry = {
                                "source_type": "file",
                                "path": str(out_path),
                                "page": page_num,
                            }
                            page_images_saved.append(entry)
                            extracted_images.append(entry)
                    except Exception as img_err:
                        logging.warning(f"⚠️ Image extraction failed on page {page_num}: {img_err}")

                    if not page_text.strip():
                        if page_images_saved:
                            # Image-only page (e.g. a full-page technical
                            # drawing) — don't drop it, flag it so the VLM
                            # caption becomes this page's only content.
                            image_only_pages.append(page_num)
                            continue
                        continue  # Truly blank page — nothing to extract

                    # Detect headings via font-size heuristic
                    try:
                        blocks = page.get_text("dict")["blocks"]
                        headings_on_page = []
                        for b in blocks:
                            for line in b.get("lines", []):
                                for span in line.get("spans", []):
                                    if (
                                        span.get("size", 0) >= 13
                                        and span.get("text", "").strip()
                                        and len(span["text"].strip()) > 3
                                    ):
                                        headings_on_page.append(
                                            span["text"].strip()
                                        )
                    except Exception:
                        headings_on_page = []

                    pages_data.append({
                        "page": page_num,
                        "text": page_text,
                        "headings": headings_on_page[:8],
                    })

                    # Embed page marker directly into the flat text so the
                    # chunker can reconstruct which page each passage is on.
                    full_text_parts.append(
                        f"\n\n[PAGE {page_num}]\n{page_text}"
                    )

            os.remove(last_file)
            self.downloaded_files.pop()

            full_text = "".join(full_text_parts)

            if not full_text.strip() and not extracted_images:
                return json.dumps({
                    "text": "",
                    "pages": [],
                    "total_pages": 0,
                    "images": [],
                    "error": "PDF appears to be empty (no text, no images).",
                })

            return json.dumps({
                "text": full_text[:150000],
                "pages": pages_data,
                "total_pages": len(pages_data),
                "images": extracted_images,
                "image_only_pages": image_only_pages,
            })

        except Exception as e:
            return json.dumps({"text": "", "pages": [], "images": [], "error": str(e)})

# ==========================================================
# 6. PAYLOAD PARSER
# ==========================================================
# ==========================================================

def parse_agent_payload(raw_payload: str) -> dict:
    """
    The agent now returns either:
      - Old format: a JSON with 'raw_text' as a plain string
      - New format: a JSON with 'raw_text' that is itself a JSON string
                    containing 'text', 'pages', 'headings', 'total_pages'

    This function normalises both into a unified dict that always has:
      raw_text         str
      page_map         list[dict]   (may be empty)
      section_headings list[dict]   (may be empty)
      total_pages      int
      images           list[dict]   (may be empty)
    """
    parsed = clean_and_parse_json(raw_payload) if isinstance(raw_payload, str) else raw_payload

    raw_text_field = parsed.get("raw_text", "")

    # Try to parse raw_text as a nested JSON (new scraper format)
    nested = {}
    if isinstance(raw_text_field, str):
        try:
            nested = json.loads(raw_text_field)
        except (json.JSONDecodeError, TypeError):
            nested = {}

    if nested and "text" in nested:
        parsed["raw_text"] = nested.get("text", "")
        parsed["page_map"] = nested.get("pages", [])
        parsed["section_headings"] = nested.get("headings", [])
        parsed["total_pages"] = nested.get("total_pages", 1)
        images = nested.get("images") or [
            {"source_type": "url", "url": u, "page": None}
            for u in nested.get("image_urls", [])
        ]
        parsed["images"] = images
    else:
        # Legacy / plain string format
        parsed.setdefault("page_map", [])
        parsed.setdefault("section_headings", [])
        parsed.setdefault("total_pages", 1)
        parsed.setdefault("images", [])

    return parsed


def build_doc_id(url: str) -> str:
    """
    Builds a stable, URL-derived document_id used as the Mongo upsert key
    in save_raw_doc(). MUST be unique per distinct URL.

    Previously this was netloc + path ONLY, dropping the query string
    entirely. That collapsed any URLs that share a path but differ only
    in query params — most importantly authentication/redirect gateways
    like "/api/connect?redirectTo=A" vs "...?redirectTo=B", which are
    genuinely different target documents but were silently colliding into
    a single document_id and overwriting each other on every save.

    Fix: when a query string is present, append a short hash of the FULL
    url (path + query) so distinct query strings always produce distinct
    ids, while keeping the human-readable netloc+path prefix for
    debuggability. URLs with no query string are unaffected — same id as
    before.
    """
    parsed = urlparse(url)
    base = re.sub(r"[^a-zA-Z0-9_-]", "_", (parsed.netloc + parsed.path).rstrip("/"))[:80]
    if parsed.query:
        url_hash = compute_sha256(url.encode("utf-8"))[:10]
        return f"{base}_{url_hash}"
    return base

# ==========================================================
# 7. MAIN SCRAPE LOOP
# ==========================================================

def _process_raw_content_with_llm(raw_text: str, url: str) -> dict | None:
    """
    Pass raw text (from Playwright) to the LLM for structured extraction.

    This is the correct separation of concerns:
      - Playwright handles navigation, clicking, downloading  (mechanical)
      - LLM handles content understanding, language detection, structuring

    Returns a dict with {document_id, title, language, raw_text}
    or None if the LLM call fails or the page is an error page.
    """
    # Guard: skip error pages before burning an LLM call.
    # Only trigger on SHORT texts — real error pages are thin.
    # Long texts (800+ chars) are valid pages even if nav contains "erreur".
    if len(raw_text) < 800:
        _junk_signals = [
            "erreur-page-non-trouvee", "page not found", "404 not found",
            "403 forbidden", "access denied", "access not allowed",
            "page introuvable", "cette page n'existe pas", "http 404", "http 403"
        ]
        if any(s in raw_text.lower() for s in _junk_signals):
            logging.warning(f"⚠️ Skipping error page before LLM call: {url}")
            return None
    schema = {
        "document_id": "str — a short slug derived from the document title, lowercase, hyphens only",
        "title": "str — the document title",
        "language": "str — ISO 639-1 language code (fr, en, de, es...)",
        "raw_text": "str — the full cleaned content to store",
    }
    system_prompt = (
        f"You are a document processing assistant for a {CURRENT_DOMAIN.domain_label} knowledge base. "
        "Given raw text extracted from a webpage or PDF, extract structured metadata. "
        "Preserve the full text content in raw_text — do not summarize or truncate it. "
        "Detect the language accurately. Generate a concise document_id slug."
    )
    user_prompt = (
        f"Source URL: {url}\n\n"
        f"Raw content (first 8000 chars):\n{raw_text[:8000]}"
    )
    try:
        result = LLM_CORE.generate_structured_json(system_prompt, user_prompt, schema)
        # Ensure raw_text is the full content, not just the truncated prompt version
        result["raw_text"] = raw_text
        return result
    except Exception as e:
        logging.warning(f"⚠️ LLM content processing failed for {url}: {e}")
        return None


def scrape_multilingual_sources():
    print("--- BRONZE LAYER: AI Scraper with Rate Limit Protection ---")
    print(f"🌐 Domain: {CURRENT_DOMAIN.domain_label}")

    # Seed URLs come from the active domain profile (domains/*.yaml) — this
    # is what makes switching [domain] active in config.ini also switch
    # which sites get scraped, with no code change. [paths] source_urls in
    # config.ini is kept only as a global fallback if a domain defines none.
    seed_urls = CURRENT_DOMAIN.source_urls or CONFIG.getlist("paths", "source_urls")
    if not seed_urls:
        print("⚠️ No source_urls defined in the active domain profile or config.ini — nothing to scrape.")
        return

    browser_kit = InteractiveBrowserToolkit(headless=True)

    instructions = [
        "You are an intelligent multilingual technical document scraper.",
        "Step 1: Call 'navigate_and_scan' with the given URL.",
        "Step 2: If a PDF link or download button is listed, call 'click_element' to download it.",
        "Step 3: If a PDF was downloaded (SUCCESS message), call 'read_downloaded_pdf'.",
        "Step 4: If no PDF is available, call 'get_webpage_text' to extract article content.",
        "Step 5: Output a single valid JSON object with these keys: "
        "{'title': str, 'language': str (ISO 639-1), 'document_id': str, 'raw_text': str}.",
        "The 'raw_text' value must be the raw string returned by 'read_downloaded_pdf' "
        "or 'get_webpage_text' — do NOT summarise or truncate it.",
        "Detect language automatically from the content.",
    ]

    try:
        browser_kit.start_browser()

        for seed in seed_urls:
            if not seed or seed.startswith("#"):
                continue

            mode = classify_url_mode(seed)
            print(f"\n🌱 Processing Seed: {seed} [MODE: {mode}]")

            if mode == "HUB":
                target_links = browser_kit.harvest_links(seed, limit=25)
                if not target_links:
                    target_links = [seed]
            else:
                target_links = [seed]

            for i, url in enumerate(target_links):
                print(f"\nProcessing {i + 1}/{len(target_links)}: {url}")

                # Skip authentication/session gateway URLs outright — these
                # never contain real content (see is_auth_gateway_url), and
                # scraping them wastes an LLM call plus produces junk that
                # (before build_doc_id's fix) could even collide with and
                # overwrite unrelated documents in Mongo.
                if is_auth_gateway_url(url):
                    print(f"  ⏭️  Skipped (authentication/session gateway URL)")
                    continue

                # Politeness delay
                time.sleep(random.uniform(3, 7))

                if MONGO_CORE.raw_collection.find_one({"source_url": url}):
                    print(f"  ⏭️  Skipped (Already Indexed)")
                    continue

                if url.lower().startswith("javascript:"):
                    print(f"  ⏭️  Skipped (javascript: pseudo-URL)")
                    continue

                # Ensure browser is alive
                if not browser_kit.browser or not browser_kit.context:
                    print("  🔄 Restarting browser session...")
                    browser_kit.stop_browser()
                    browser_kit.start_browser()

                try:
                    # ── Fast path: try Playwright-native scrape (zero LLM calls) ──
                    smart_result = browser_kit.smart_scrape(url)

                    if smart_result == "UNREACHABLE":
                        print(f"  ⏭️  Skipped (unreachable)")
                        continue

                    if smart_result is not None:
                        # Smart scrape succeeded — skip the agent entirely
                        data = smart_result
                        title    = data.get("title", url)
                        language = data.get("language", "fr")
                        raw_text = data.get("raw_text", "")
                        page_map = data.get("page_map", [])
                        section_headings = data.get("section_headings", [])

                        if not raw_text or len(raw_text.strip()) < 50:
                            print(f"  ⚠️ Empty content for {url}")
                            continue

                        content_hash = compute_sha256(raw_text.encode("utf-8"))
                        # Build unique ID from the FULL url (path + query),
                        # not just netloc+path — see build_doc_id() docstring.
                        doc_id = build_doc_id(url)
                        MONGO_CORE.save_raw_doc({
                            "document_id": doc_id,
                            "source_url": url,
                            "content": raw_text,
                            "raw_text": raw_text,
                            "title": title,
                            "language": language,
                            "page_map": page_map,
                            "section_headings": section_headings,
                            "content_hash": content_hash,
                            "ingested_at": datetime.now(),
                            "total_pages": data.get("total_pages", 1),
                            "images": data.get("images", []),
                        })
                        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", doc_id)
                        print(f"  ✅ Saved to MongoDB (smart scrape): {safe_id}")
                        continue

                    # ── Slow path: page already loaded, try Playwright text + 1 LLM call ───
                    # Smart scrape navigated but found no PDFs and text < threshold.
                    # Before burning Groq tokens on navigate_and_scan, try reading
                    # whatever text is on the page right now — Playwright already loaded it.
                    print(f"  🤖 Falling back to LLM processing for: {url}")
                    _used_llm_fallback = False
                    try:
                        _fallback_text = browser_kit.get_webpage_text()
                        _nested = clean_and_parse_json(_fallback_text) if "{" in _fallback_text else {}
                        _text = _nested.get("text", _fallback_text)
                        if _text and len(_text.strip()) > 100:
                            _result = _process_raw_content_with_llm(_text, url)
                            if _result and _result.get("raw_text"):
                                if not _result.get("document_id"):
                                    _result["document_id"] = build_doc_id(url)
                                _hash = compute_sha256(_result["raw_text"].encode("utf-8"))
                                MONGO_CORE.save_raw_doc({
                                    **_result,
                                    "source_url": url,
                                    "content_hash": _hash,
                                    "ingested_at": datetime.now(),
                                    "total_pages": _result.get("total_pages", 1),
                                    "images": [
                                        {"source_type": "url", "url": u, "page": None}
                                        for u in _nested.get("image_urls", [])
                                    ],
                                })
                                safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", _result["document_id"])
                                print(f"  ✅ Saved to MongoDB (LLM fallback): {safe_id}")
                                _used_llm_fallback = True
                    except Exception as _fe:
                        logging.warning(f"LLM fallback failed: {_fe}")

                    if _used_llm_fallback:
                        continue

                    # ── Last resort: full agent with browser tools ────────────
                    print(f"  🤖 Last resort: full agent for: {url}")
                    agent = LLM_CORE.get_agno_scraper_agent(
                        instructions=instructions, tools=[browser_kit]
                    )
                    short_prompt = (
                        "Scrape the following URL and extract its content.\n"
                        "URL: " + url
                    )
                    response = run_agent_with_retry(agent, short_prompt)

                    raw_content = response.content if hasattr(response, "content") else str(response)
                    data = parse_agent_payload(raw_content)

                    if not data.get("raw_text") or len(data["raw_text"]) < 50:
                        print(f"  ⚠️ Empty content for {url}")
                        continue

                    # Enrich metadata
                    content_hash = compute_sha256(data["raw_text"].encode("utf-8"))
                    data["content_hash"] = content_hash
                    data["source_url"] = url
                    data["ingested_at"] = datetime.now()
                    # Fallback document_id if agent returned None or empty
                    if not data.get("document_id"):
                        data["document_id"] = build_doc_id(url)

                    # Persist everything to MongoDB (raw_text, page_map, section_headings)
                    MONGO_CORE.save_raw_doc(data)

                    safe_id = re.sub(
                        r'[^a-zA-Z0-9_-]', '_', data.get("document_id", "unknown")
                    )
                    print(
                        f"  ✅ Saved to MongoDB: {safe_id} "
                        f"({data.get('total_pages', 1)} pages, "
                        f"{len(data.get('page_map', []))} page entries)"
                    )

                except Exception as e:
                    print(f"  ❌ Error scraping {url}: {e}")
                    if not browser_kit.browser:
                        browser_kit.start_browser()

    finally:
        browser_kit.stop_browser()


if __name__ == "__main__":
    scrape_multilingual_sources()