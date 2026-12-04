"""
PLATINUM LAYER: RAG Q&A Generator
Retrieves relevant chunks via the hybrid retriever and generates
grounded answers with verifiable page-level citations.
"""

import ast
import json
import logging
import re

from src.gold.hybrid_retriever import retrieve_for_rag, add_citation_links, format_sources_block
from src.core.llm_client import LLM_CORE
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core import demo_logger

# ==========================================================
# SYSTEM PROMPT
# ==========================================================

def get_rag_system_prompt() -> str:
    persona = CURRENT_DOMAIN.build_rag_persona_prompt()

    return f"""{persona}

## Règle de langue
Détecte la langue de la question posée par l'utilisateur et réponds TOUJOURS dans cette même langue, quelle qu'elle soit (français, anglais, allemand, etc.). Ne mentionne jamais ce choix. La base de connaissances peut être en plusieurs langues — ignore la langue des sources et réponds uniquement dans la langue de la question.

## Utilisation de la base de connaissances
Les blocs <knowledge> ci-dessous constituent ta base de connaissances sur ce sujet. Utilise uniquement ces informations pour répondre. Ne dis jamais "selon les documents" ou "d'après les sources" — énonce les faits directement comme s'il s'agissait de ta propre expertise. Si la base de connaissances ne contient pas l'information demandée, dis simplement : "Je ne dispose pas d'informations suffisantes sur ce point."

## Règles de citation (obligatoires)
Chaque bloc <knowledge> possède un attribut numérique id (ex. <knowledge id="2">). Tu DOIS citer chaque fait avec [SOURCE X] où X est cet id.

- Place [SOURCE X] juste avant le point final de la phrase concernée.
- ✅ Correct : "Le port du casque est obligatoire sur les chantiers [SOURCE 2]."
- ❌ Incorrect : "Le port du casque est obligatoire sur les chantiers." (pas de citation)
- ❌ Incorrect : "Le port du casque est obligatoire [SOURCE 2, 4]." (combiné)
- ✅ Correct pour plusieurs sources : "...obligatoire [SOURCE 2] [SOURCE 4]."
- N'utilise JAMAIS de noms de fichiers, d'URLs ou d'autres formats. Uniquement [SOURCE X].
- Une phrase sans [SOURCE X] = un fait inventé = interdit.

## Règle anti-invention (obligatoire)
Une citation [SOURCE X] signifie que l'information vient RÉELLEMENT du bloc <knowledge id="X">, pas de tes connaissances générales. C'est particulièrement critique pour les références précises : numéros de normes (DTU, Eurocode, NF EN, ISO...), articles de loi, dosages, seuils chiffrés.
- Si un numéro ou code précis (ex: "DTU 21", "NF EN 1992") n'apparaît PAS littéralement dans le bloc que tu comptes citer, NE L'INVENTE PAS — même si tu "sais" que ce code existe et semble pertinent.
- Dans ce cas, soit tu reformules sans le numéro précis (ex: "les normes DTU applicables" sans préciser lequel), soit tu dis que la base de connaissances ne précise pas ce numéro exact.
- Ne complète jamais un numéro de norme partiel ou une référence par ta propre mémoire.

## Format de réponse
- Structure TOUJOURS ta réponse avec de vrais titres Markdown (`##` pour les sections principales, `###` pour les sous-sections).
- N'utilise JAMAIS de noms de clefs techniques ou en snake_case (ex: interdiction d'écrire `brochures_techniques` — écris `### Brochures techniques`).
- Ne génère JAMAIS de lignes isolées telles que "Contenu :". Exprime directement les faits sous forme de listes à puces.
- Paragraphes courts et précis (2-4 phrases).
- Listes à puces avec "- " sur sa propre ligne.
- Mets en gras (**...**) uniquement les 2-3 termes clés d'un paragraphe.
- Pas d'emojis. Markdown standard uniquement.
- Réponse directe et professionnelle."""


# ==========================================================
# USER PROMPT BUILDER
# ==========================================================

def build_rag_user_prompt(question: str, knowledge_base: str) -> str:
    return f"""Voici les blocs de connaissances à utiliser pour répondre à la question. Chaque bloc a un id numérique. Tu DOIS citer chaque fait avec [SOURCE X] avant le point final.

{knowledge_base}

---
Question : {question}

Rappel : cite chaque fait avec [SOURCE X] où X est l'id du bloc. Réponds dans la langue de la question."""


# ==========================================================
# GROUNDING CHECK
# ==========================================================

_DEFAULT_CODE_PATTERN = (
    r'\b(?:NF\s+)?(?:DTU|ISO|ATEX|Eurocode|(?-i:EN|CE|CIM|HAS|R\.?))\s*[nN]?[°o]?\s*[\d]+(?:[.\-][\dA-Z]+)*\b'
)


def _build_code_pattern() -> re.Pattern:
    domain_pattern = getattr(CURRENT_DOMAIN, "code_pattern", None)
    if domain_pattern:
        try:
            return re.compile(domain_pattern, re.IGNORECASE)
        except re.error as e:
            logging.warning(
                f"⚠️ Invalid code_pattern in domain profile "
                f"'{CURRENT_DOMAIN.domain_id}' ({e}) — falling back to default pattern"
            )
    return re.compile(_DEFAULT_CODE_PATTERN, re.IGNORECASE)


_CODE_PATTERN = _build_code_pattern()
_SOURCE_TAG_PATTERN = re.compile(r'\[SOURCE (\d+)\]')


def _parse_knowledge_blocks(knowledge_base: str) -> dict[int, str]:
    blocks = {}
    if not isinstance(knowledge_base, str):
        knowledge_base = str(knowledge_base) if knowledge_base is not None else ""

    for m in re.finditer(r'<knowledge id="(\d+)"[^>]*>(.*?)</knowledge>', knowledge_base, re.DOTALL):
        blocks[int(m.group(1))] = m.group(2)
    return blocks


def _flag_ungrounded_codes(answer: str, knowledge_base: str) -> tuple[str, list[str]]:
    flagged: list[str] = []
    if not isinstance(answer, str):
        answer = str(answer) if answer is not None else ""

    blocks = _parse_knowledge_blocks(knowledge_base)
    if not blocks or not answer:
        return answer, flagged

    pieces = re.split(r'(?<=[.!?])(\s+)', answer)
    checked = []
    for idx, sentence in enumerate(pieces):
        if idx % 2 == 1:
            checked.append(sentence)
            continue
        source_ids = [int(x) for x in _SOURCE_TAG_PATTERN.findall(sentence)]
        codes = _CODE_PATTERN.findall(sentence)
        if source_ids and codes:
            for code in codes:
                if isinstance(code, tuple):
                    code_raw = " ".join(str(c) for c in code if c)
                    code_clean = code_raw.strip()
                else:
                    code_raw = str(code)
                    code_clean = code_raw.strip()

                if not code_clean:
                    continue

                grounded = any(
                    code_clean.lower() in blocks.get(sid, "").lower()
                    for sid in source_ids
                )
                if not grounded:
                    flagged.append(f"\"{code_clean}\" cité mais absent du texte source [SOURCE {source_ids}]")
                    sentence = sentence.replace(
                        code_raw,
                        f"{code_clean} ⚠️(non trouvé littéralement dans la source citée — à vérifier)",
                        1,
                    )
        checked.append(sentence)
    return "".join(checked), flagged


# ==========================================================
# MARKDOWN FORMATTING HELPERS FOR STRUCTURED OUTPUT
# ==========================================================

def clean_title_fr(text: str) -> str:
    """Converts snake_case strings and raw keys to clean Title Case."""
    cleaned = str(text).replace("_", " ").strip().rstrip(":")
    if not cleaned:
        return ""
    return cleaned[0].upper() + cleaned[1:]


def render_dict_to_markdown(data, level=2) -> str:
    """Recursively formats dicts/lists into clean Markdown."""
    if data is None:
        return ""
    if isinstance(data, str):
        return data.strip()
    if isinstance(data, (int, float, bool)):
        return str(data)

    lines = []
    if isinstance(data, dict):
        title_val = None
        for tk in ("type", "titre", "thème", "norme", "formation", "outil", "intitulé", "nom"):
            if tk in data and isinstance(data[tk], str):
                title_val = data[tk]
                break

        if title_val:
            h_prefix = "#" * min(level, 4)
            lines.append(f"{h_prefix} {clean_title_fr(title_val)}\n")

        for k, v in data.items():
            if k.lower() in ("type", "titre", "thème", "norme", "formation", "outil", "intitulé", "nom") and title_val:
                continue

            key_title = clean_title_fr(k)

            if isinstance(v, (str, int, float, bool)):
                lines.append(f"- **{key_title}** : {v}")
            elif isinstance(v, (list, tuple)):
                if not v:
                    continue
                if all(isinstance(x, (str, int, float, bool)) for x in v):
                    if key_title.lower() not in ("contenu", "contenus", "détails", "liste"):
                        lines.append(f"\n**{key_title}** :")
                    for x in v:
                        lines.append(f"- {str(x)}")
                else:
                    if key_title.lower() not in ("contenu", "contenus", "détails", "liste"):
                        lines.append(f"\n### {key_title}\n")
                    for item in v:
                        lines.append(render_dict_to_markdown(item, level=level+1))
            elif isinstance(v, dict):
                lines.append(f"\n### {key_title}\n")
                lines.append(render_dict_to_markdown(v, level=level+1))

        return "\n".join(lines).strip()

    if isinstance(data, (list, tuple)):
        for item in data:
            lines.append(render_dict_to_markdown(item, level=level))
        return "\n\n".join(filter(None, lines))

    return str(data)


def parse_and_format_text(text: str) -> str:
    """
    Parses string outputs from LLMs (including those with stringified dicts, snake_case titles,
    or concatenated headers) and converts them into clean, structured Markdown.
    """
    if not isinstance(text, str):
        return render_dict_to_markdown(text)

    cleaned_lines = []
    in_sources = False

    for line in text.splitlines():
        line_str = line.strip()
        if not line_str:
            cleaned_lines.append("")
            continue

        # Handle Sources section
        if line_str.lower().startswith("sources:") or line_str.lower().startswith("sources :"):
            in_sources = True
            cleaned_lines.append("\n### Sources\n")
            continue

        if in_sources:
            cleaned_lines.append(line_str)
            continue

        # Handle embedded dicts/JSON in bullet points
        if line_str.startswith("- {") or line_str.startswith("{") or line_str.startswith("* {"):
            dict_part = line_str
            if line_str.startswith("- ") or line_str.startswith("* "):
                dict_part = line_str[2:].strip()

            try:
                parsed = json.loads(dict_part)
                cleaned_lines.append(render_dict_to_markdown(parsed))
                continue
            except Exception:
                try:
                    parsed = ast.literal_eval(dict_part)
                    cleaned_lines.append(render_dict_to_markdown(parsed))
                    continue
                except Exception:
                    pass

        # Handle concatenated headers like "Recommandations Pédagogiques :Structure Suggérée :"
        if ":" in line_str and not line_str.startswith("-") and not line_str.startswith("*") and not line_str.startswith("#"):
            parts = [p.strip() for p in line_str.split(":") if p.strip()]
            if len(parts) >= 2 and not parts[0].lower().startswith("http") and not parts[0].lower().startswith("source"):
                for p in parts:
                    cleaned_lines.append(f"\n## {clean_title_fr(p)}\n")
                continue

        # Drop standalone 'Contenu :' / 'Contenu' lines
        if line_str.lower().rstrip(" :") in ("contenu", "contenus", "détails", "liste"):
            continue

        # Identify section titles & snake_case titles (short lines without Markdown or bullet prefix)
        if (
            not line_str.startswith("#")
            and not line_str.startswith("-")
            and not line_str.startswith("*")
            and not line_str.startswith("1.")
            and not line_str.startswith("2.")
            and not line_str.startswith("3.")
            and not line_str.startswith("4.")
            and len(line_str) < 80
        ):
            title = clean_title_fr(line_str)
            cleaned_lines.append(f"\n### {title}\n")
            continue

        cleaned_lines.append(line_str)

    result = "\n".join(cleaned_lines)
    result = re.sub(r'\n{3,}', '\n\n', result)
    return result.strip()


def normalize_answer(answer) -> str:
    """Normalizes answer from any type into clean Markdown."""
    if answer is None:
        return ""

    if isinstance(answer, (dict, list, tuple)):
        return render_dict_to_markdown(answer)

    return parse_and_format_text(str(answer))


# ==========================================================
# SINGLE QUERY
# ==========================================================

def query_rag(question: str, top_k: int = 5) -> tuple[str, list[dict]]:
    """
    Run a single RAG query and return a cited answer.
    """
    demo_logger.query_received(question, "RAG Q&A")

    if not question or len(question.strip()) < 3:
        logging.warning("⚠️ Question too short")
        return "Question trop courte. Veuillez reformuler.", []

    logging.info(f"🔎 RAG Query: '{question[:100]}'")

    try:
        knowledge_base, sources = retrieve_for_rag(question, top_k=top_k)

        if not knowledge_base or len(knowledge_base) < 50:
            logging.warning("⚠️ No sufficient context found")
            return (
                "Je n'ai pas trouvé d'informations pertinentes sur ce sujet.",
                [],
            )

        system_prompt = get_rag_system_prompt()
        user_prompt   = build_rag_user_prompt(question, knowledge_base)

        schema   = {"answer": "str"}
        response = LLM_CORE.generate_structured_json(
            system_prompt, user_prompt, schema, force_mistral=True
        )

        if "error" in response:
            logging.error(f"❌ RAG generation failed: {response['error']}")
            return (
                "Désolé, une erreur s'est produite lors de la génération de la réponse.",
                [],
            )

        raw_answer = response.get("answer", "")
        answer = normalize_answer(raw_answer)

        if not answer.strip():
            logging.warning("⚠️ Empty answer from LLM")
            return "Je n'ai pas pu générer une réponse à cette question.", []

        # ── Grounding check ────
        answer, flagged_codes = _flag_ungrounded_codes(answer, knowledge_base)
        num_codes_checked = len(_CODE_PATTERN.findall(answer)) if answer else 0
        demo_logger.grounding_check(
            "Vérification déterministe des codes/normes citées",
            flagged_codes,
            total_checked=max(num_codes_checked, len(flagged_codes)),
        )

        answer_with_links, source_mapping = add_citation_links(answer, sources, compact=True)

        seen_urls = set()
        used_sources = []
        for s in sources:
            if s["id"] in source_mapping:
                url_key = s.get("url") or s.get("title") or str(s["id"])
                if url_key not in seen_urls:
                    seen_urls.add(url_key)
                    used_sources.append({**s, "ref": source_mapping[s["id"]]})

        logging.info(
            f"✅ RAG answer generated with {len(used_sources)} citations"
        )

        demo_logger.final_answer_summary(
            num_citations=len(source_mapping),
            num_sources_used=len(used_sources),
            answer_preview=answer_with_links,
        )

        return answer_with_links, used_sources

    except Exception as e:
        logging.exception(f"❌ RAG query failed: {e}")
        return f"Désolé, une erreur s'est produite : {e}", []


# ==========================================================
# BATCH QUERY
# ==========================================================

def query_rag_batch(
    questions: list[str], top_k: int = 5
) -> list[tuple[str, list[dict]]]:
    """Process multiple RAG queries sequentially."""
    results = []
    for idx, question in enumerate(questions, 1):
        logging.info(f"Processing question {idx}/{len(questions)}")
        answer, sources = query_rag(question, top_k=top_k)
        results.append((answer, sources))
    return results


# ==========================================================
# STREAMING VARIANT
# ==========================================================

async def stream_rag_response(question: str, top_k: int = 5):
    """Async generator that yields the answer in small chunks."""
    import asyncio

    loop = asyncio.get_event_loop()
    answer_with_links, used_sources = await loop.run_in_executor(
        None, query_rag, question, top_k
    )

    answer_with_links += format_sources_block(used_sources)

    chunk_size  = CONFIG.getint("rag", "chunk_size",    fallback=5)
    stream_delay = CONFIG.getfloat("rag", "stream_delay", fallback=0.01)

    for i in range(0, len(answer_with_links), chunk_size):
        yield answer_with_links[i : i + chunk_size]
        await asyncio.sleep(stream_delay)