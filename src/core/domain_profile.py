# src/core/domain_profile.py
"""
Charge le profil de domaine actif (BTP, médical, juridique...) depuis un
fichier YAML sous domains/. C'est ce module qui rend le reste du pipeline
générique : graph_extractor, course_orchestrator et rag_qa lisent
CURRENT_DOMAIN au lieu de contenir des connaissances métier en dur.

Changer de domaine = changer une seule valeur de config, pas le code.
"""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from src.core.config_loader import CONFIG


@dataclass
class EntityType:
    name: str
    examples: list[str] = field(default_factory=list)


@dataclass
class RelationType:
    name: str
    domain: Optional[str] = None  # type d'entité attendu en tête de triple
    range: Optional[str] = None   # type d'entité attendu en queue de triple


class DomainProfile:
    """Ontologie + configuration de prompts pour un domaine métier donné."""

    def __init__(self, domain_id: Optional[str] = None):
        current_file = Path(__file__).resolve()
        project_root = current_file.parent.parent.parent
        self.domains_dir = project_root / "domains"

        # Résolution du domaine actif : argument explicite > config.ini
        # [domain] active > variable d'env BTP_DOMAIN_ACTIVE (gérée par
        # ConfigLoader.get) > fallback "btp" pour compat avec ce projet
        resolved_id = domain_id or CONFIG.get("domain", "active", fallback="btp")
        filename = resolved_id if resolved_id.endswith(".yaml") else f"{resolved_id}.yaml"

        self.domain_path = self.domains_dir / filename
        if not self.domain_path.exists():
            available = (
                [p.name for p in self.domains_dir.glob("*.yaml")]
                if self.domains_dir.exists()
                else []
            )
            raise FileNotFoundError(
                f"❌ Profil de domaine introuvable : {self.domain_path}\n"
                f"   Domaines disponibles : {available or 'aucun'}"
            )

        with open(self.domain_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        self.domain_id: str = raw.get("domain_id", filename.replace(".yaml", ""))
        self.domain_label: str = raw.get("domain_label", self.domain_id)
        self.target_lang: str = raw.get("target_lang", "fr")
        self.expert_persona: str = raw.get(
            "expert_persona", f"un assistant expert du domaine {self.domain_label}"
        )
        self.extraction_focus: str = raw.get(
            "extraction_focus", "les entités et relations pertinentes du texte"
        )
        self.facets: list[str] = raw.get("facets") or [""]

        # Domaines à exclure des résultats de retrieval (ex: sites officiels
        # concurrents dont on ne veut pas dépendre) — remplace le
        # BLOCKED_DOMAINS codé en dur dans hybrid_retriever.py
        self.blocked_domains: list[str] = raw.get("blocked_domains", [])

        # Signaux additionnels (regex) pour le scoring d'URL du scraper —
        # viennent s'ajouter aux signaux génériques dans ai_scraper.py.
        # Ex pour le BTP : "/dtu", "/eurocode". Vide par défaut.
        self.scraper_content_signals: list[str] = raw.get("scraper_content_signals", [])

        # Sites connus comme des "hubs" de contenu pour ce domaine —
        # vient s'ajouter à la liste générique dans ai_scraper.py
        self.scraper_hub_domains: list[str] = raw.get("scraper_hub_domains", [])

        self.source_urls: list[str] = raw.get("source_urls", [])

        # Regex (compiled case-insensitive by the consumers) that spots
        # technical codes / standards in generated text — used by the
        # grounding checks in rag_qa.py, hybrid_retriever.py (graph keyword
        # extraction) and, through rag_qa, course_generator.py. Optional:
        # None means "use the built-in BTP-era default".
        self.code_pattern: Optional[str] = raw.get("code_pattern")

        self.entity_types: list[EntityType] = [
            EntityType(name=e["name"], examples=e.get("examples", []))
            for e in raw.get("entity_types", [])
        ]
        self.relation_types: list[RelationType] = [
            RelationType(name=r["name"], domain=r.get("domain"), range=r.get("range"))
            for r in raw.get("relation_types", [])
        ]

        print(f"🌐 Domain profile chargé : {self.domain_label} ({filename})")

    # ------------------------------------------------------------------
    # Accesseurs simples
    # ------------------------------------------------------------------

    def entity_type_names(self) -> list[str]:
        return [e.name for e in self.entity_types]

    def relation_type_names(self) -> list[str]:
        return [r.name for r in self.relation_types]

    def is_valid_relation(
        self, relation_name: str, head_type: str = None, tail_type: str = None
    ) -> bool:
        """
        Valide un triple (head_type)-[relation]->(tail_type) par rapport à
        l'ontologie. Mode permissif : si la relation n'a pas de domain/range
        défini, ou si les types ne sont pas fournis, la validation passe.
        Utile dans graph_indexer.py pour filtrer les triples aberrants
        avant l'écriture dans Neo4j.
        """
        rel = next((r for r in self.relation_types if r.name == relation_name), None)
        if rel is None:
            return True  # relation inconnue de l'ontologie : on ne bloque pas par défaut
        if rel.domain and head_type and rel.domain != head_type:
            return False
        if rel.range and tail_type and rel.range != tail_type:
            return False
        return True

    # ------------------------------------------------------------------
    # Génération de prompts / schémas — consommés par les modules métier
    # ------------------------------------------------------------------

    def build_graph_schema(self) -> dict:
        """
        Schéma JSON pour l'extraction de triples, généré depuis les
        entités/relations de CE domaine — remplace le GRAPH_SCHEMA codé
        en dur pour le BTP dans graph_extractor.py.
        """
        entity_hint = ", ".join(self.entity_type_names()) or "toute entité pertinente"
        relation_hint = ", ".join(self.relation_type_names()) or "toute relation pertinente"
        return {
            "triples": [
                {
                    "head": f"str (Entité, ex: types {entity_hint})",
                    "relation": f"str (Relation, ex: {relation_hint})",
                    "tail": "str (Entité liée)",
                }
            ]
        }

    def build_extraction_system_prompt(self) -> str:
        return (
            f"Tu es un expert en extraction de connaissances pour le domaine "
            f"{self.domain_label}. Extrait les relations structurées du texte. "
            f"Concentre-toi sur : {self.extraction_focus}. "
            f"Retourne UNIQUEMENT un objet JSON avec une liste de triples."
        )

    def build_extraction_user_instructions(self) -> str:
        relation_hint = ", ".join(self.relation_type_names()) or "des verbes ou prépositions"
        return (
            f"Assure-toi que les entités sont des termes techniques concis "
            f"(langue : {self.target_lang}). "
            f"Les relations doivent être parmi : {relation_hint}."
        )

    def build_rag_persona_prompt(self) -> str:
        return f"Tu es {self.expert_persona}."

    def build_image_caption_system_prompt(self) -> str:
        """
        System prompt for VLM image captioning. Domain-driven so a BTP
        diagram and a medical scan get analyzed with the right expertise
        and vocabulary, without any code change between domains.
        """
        entity_hint = ", ".join(self.entity_type_names()) or "les éléments pertinents"
        return (
            f"Tu es {self.expert_persona}. "
            f"Analyse cette image (photo, schéma technique, diagramme ou tableau) "
            f"dans le contexte du domaine {self.domain_label}. "
            f"Décris précisément ce qu'elle montre, en identifiant si possible : {entity_hint}. "
            f"Si l'image contient du texte visible (légendes, cotes, labels), retranscris-le fidèlement. "
            f"Réponds en {self.target_lang}, en 3 à 6 phrases denses en information — "
            f"pas de généralités, uniquement ce qui est visible et exploitable."
        )


# Instance globale (singleton) — remplace le besoin de recréer un
# DomainProfile à chaque import dans les modules consommateurs
try:
    CURRENT_DOMAIN = DomainProfile()
except FileNotFoundError as e:
    print(e)
    sys.exit(1)
except Exception as e:
    print(f"❌ Erreur de chargement du profil de domaine : {e}")
    sys.exit(1)