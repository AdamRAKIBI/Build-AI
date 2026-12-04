import logging

from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core.llm_client import LLM_CORE
from src.core.ontology import get_ontology


def extract_graph_from_text(text_chunk: str, lang: str = None, ontology=None):
    """
    Extrait les triples TYPÉS du graphe de connaissances à partir d'un chunk :
    {"triples": [{"head", "head_type", "relation", "tail", "tail_type"}, ...]}.

    Quand l'ontologie stricte est active ([ontology] mode = enforce | audit),
    le system prompt liste exactement ses classes et ses relations (avec leur
    domaine et leur portée), de sorte que le LLM produit des types et des
    relations que la porte de validation (graph_indexer.py) sait reconnaître.
    Avec [ontology] mode = off, on retombe sur les prompts génériques du profil
    de domaine (triples non typés, comportement historique).

    `ontology` : ontologie explicite (comparaison de prompts, voir src/gold/compare_prompts.py) ;
    par défaut, l'ontologie configurée ([ontology] dans config.ini).

    Route l'appel LLM selon `lang` (langue connue du document). Si `lang`
    n'est pas fourni, le router détecte la langue à partir du texte.
    """
    # Deliberately OUTSIDE the try below: a missing ontology file or a failed
    # integrity pin must stop the run loudly. Caught here, it would come back
    # as an "LLM error" and every chunk would be retried forever.
    if ontology is None:
        ontology = get_ontology()

    if ontology:
        system_prompt = ontology.build_extraction_system_prompt(CURRENT_DOMAIN)
        graph_schema = ontology.build_graph_schema()
        instructions = ontology.build_extraction_user_instructions(CURRENT_DOMAIN)
    else:
        system_prompt = CURRENT_DOMAIN.build_extraction_system_prompt()
        graph_schema = CURRENT_DOMAIN.build_graph_schema()
        instructions = CURRENT_DOMAIN.build_extraction_user_instructions()

    # Chunks can reach ~2000 tokens, so 2000 CHARACTERS covers only about the
    # first quarter of the biggest ones. Kept as the default (raising it costs
    # proportionally more LLM tokens per chunk); tune with [graph] max_input_chars.
    max_chars = CONFIG.getint("graph", "max_input_chars", fallback=2000)

    user_prompt = f"""
    Analyse ce texte et extrait les triples de connaissances (Sujet-Relation-Objet) :
    ---
    {text_chunk[:max_chars]}
    ---
    {instructions}
    """

    try:
        response = LLM_CORE.generate_structured_json(
            system_prompt,
            user_prompt,
            json_schema=graph_schema,
            lang_hint=lang
        )

        # generate_structured_json() does NOT raise on failure: once its
        # retries are exhausted it returns {"error": ...}. Propagate that, so
        # graph_indexer.py can tell "the LLM call failed -> retry next run"
        # apart from "no triples found".
        if isinstance(response, dict) and "error" in response:
            return {"error": str(response["error"]), "triples": []}

        # Validation : on s'assure de bien recevoir un dict avec une liste
        # "triples" ; les éléments qui ne sont pas des objets sont écartés.
        if isinstance(response, dict) and isinstance(response.get("triples"), list):
            return {"triples": [t for t in response["triples"] if isinstance(t, dict)]}
        else:
            # Fallback si le LLM renvoie une liste directement ou un dict malformé.
            # Marqué "malformed" pour qu'on puisse le distinguer d'une vraie liste vide
            # (compare_prompts.py le compte ; graph_indexer.py l'ignore comme avant).
            logging.warning("⚠️ Graph extraction: malformed LLM response (no 'triples' list)")
            return {"triples": [], "malformed": True}

    except Exception as e:
        print(f"Error extracting graph: {e}")
        # Renvoie une clé "error" pour que graph_indexer.py sache qu'il
        # s'agit d'un échec LLM, pas juste "aucun triple trouvé"
        return {"error": str(e), "triples": []}
