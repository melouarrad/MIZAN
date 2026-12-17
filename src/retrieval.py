import glob
import json
import os
import re
import unicodedata
from typing import Dict, List

import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer


def normalize_text(text: str) -> str:
    """Normalise la casse, les accents et la ponctuation pour l'alignement lexical."""
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_explicit_refs(text: str) -> List[str]:
    """Extrait les références explicites éventuelles (ex. « sourate 5 verset 32 » ou « 5:32 »)."""
    refs = set()
    for s, a in re.findall(
        r"sourate\s+(\d{1,3})\D{0,25}(?:verset|v\.?)\s*(\d{1,3})",
        text,
        flags=re.IGNORECASE,
    ):
        refs.add(f"{int(s)}:{int(a)}")
    for s, a in re.findall(r"\b(\d{1,3})\s*:\s*(\d{1,3})\b", text):
        refs.add(f"{int(s)}:{int(a)}")
    return sorted(refs)


class QuranRetriever:
    """
    Étape 2a de MIZAN : identification déterministe (sans LLM) du verset coranique
    par recherche hybride (sémantique multilingue + appariement approximatif sur
    l'ensemble des traductions + vérification de référence explicite éventuelle).
    """

    def __init__(
        self,
        quran_dir: str = "data/quran_fr",
        cache_dir: str = "data/cache",
        model_name: str = "intfloat/multilingual-e5-small",
    ):
        self.quran_dir = quran_dir
        self.cache_dir = cache_dir
        self.model_name = model_name

        self.editions: Dict[str, Dict] = {}
        self.verse_keys: List[str] = []
        self.ref_to_idx: Dict[str, int] = {}
        self.normalized_by_edition: Dict[str, Dict[str, str]] = {}

        self._load_editions()
        self.embedder = SentenceTransformer(self.model_name)
        self.verse_embeddings = self._load_or_build_embeddings()

    def _load_editions(self) -> None:
        paths = sorted(glob.glob(os.path.join(self.quran_dir, "*.json")))
        if not paths:
            raise FileNotFoundError(
                f"Aucune traduction trouvée dans {self.quran_dir}/. "
                "Exécutez d'abord scripts/download_quran_fr.py."
            )

        for path in paths:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                ed_id = data["edition_id"]
                self.editions[ed_id] = data
                self.normalized_by_edition[ed_id] = {
                    ref: normalize_text(txt) for ref, txt in data["verses"].items()
                }

        first_ed = next(iter(self.editions.values()))
        self.verse_keys = sorted(
            first_ed["verses"].keys(),
            key=lambda ref: tuple(map(int, ref.split(":"))),
        )
        self.ref_to_idx = {ref: i for i, ref in enumerate(self.verse_keys)}

    def _get_primary_edition_id(self) -> str:
        for ed_id in self.editions:
            if "hamidullah" in ed_id.lower() or "hamidul" in ed_id.lower():
                return ed_id
        return next(iter(self.editions))

    def _load_or_build_embeddings(self) -> np.ndarray:
        os.makedirs(self.cache_dir, exist_ok=True)
        primary_ed = self._get_primary_edition_id()
        safe_model = self.model_name.replace("/", "_")
        cache_path = os.path.join(self.cache_dir, f"{primary_ed}_{safe_model}.npy")

        if os.path.exists(cache_path):
            return np.load(cache_path)

        print(f"[Retrieval] Encodage sémantique des {len(self.verse_keys)} versets ({primary_ed})...")
        verses_dict = self.editions[primary_ed]["verses"]
        passages = [f"passage: {verses_dict[ref]}" for ref in self.verse_keys]
        embeddings = self.embedder.encode(
            passages,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        np.save(cache_path, embeddings)
        return embeddings

    def _fuzzy_score_verse(self, norm_quote: str, ref: str) -> tuple[float, str]:
        """Retourne le meilleur score lexical approximatif [0, 1] et l'édition associée."""
        best_score = 0.0
        best_edition = self._get_primary_edition_id()

        for ed_id, norm_verses in self.normalized_by_edition.items():
            norm_verse = norm_verses.get(ref, "")
            if not norm_verse:
                continue
            p_score = fuzz.partial_ratio(norm_quote, norm_verse) / 100.0
            t_score = fuzz.token_set_ratio(norm_quote, norm_verse) / 100.0
            score = 0.7 * p_score + 0.3 * t_score
            if score > best_score:
                best_score = score
                best_edition = ed_id

        return best_score, best_edition

    def identify(
        self,
        quote_fr: str,
        top_k: int = 3,
        confidence_threshold: float = 0.78,
    ) -> Dict:
        """
        Identifie le verset correspondant à quote_fr sans LLM.
        Si aucun candidat ne dépasse confidence_threshold, renvoie found=False.
        """
        if not quote_fr or not quote_fr.strip():
            return {
                "found": False,
                "surah_ayah": None,
                "confidence": 0.0,
                "matched_via": "none",
                "candidates": [],
            }

        query_vec = self.embedder.encode(
            [f"query: {quote_fr.strip()}"],
            normalize_embeddings=True,
        )[0]
        sem_scores = np.dot(self.verse_embeddings, query_vec)
        norm_quote = normalize_text(quote_fr)

        # Union des candidats : top-30 sémantique + top-25 lexical sur TOUS les versets + refs explicites
        candidate_refs = {
            self.verse_keys[idx] for idx in np.argsort(sem_scores)[::-1][:30]
        }

        for norm_verses in self.normalized_by_edition.values():
            scored = [
                (fuzz.partial_ratio(norm_quote, txt), ref)
                for ref, txt in norm_verses.items()
                if txt
            ]
            scored.sort(key=lambda x: x[0], reverse=True)
            for _, ref in scored[:25]:
                candidate_refs.add(ref)

        explicit_refs = {
            ref for ref in extract_explicit_refs(quote_fr) if ref in self.ref_to_idx
        }
        candidate_refs.update(explicit_refs)

        candidates = []
        for ref in candidate_refs:
            idx = self.ref_to_idx[ref]
            sem_score = float(sem_scores[idx])
            lex_score, matched_edition = self._fuzzy_score_verse(norm_quote, ref)

            base_hybrid = max(
                0.55 * lex_score + 0.45 * sem_score,
                lex_score * 0.95 if lex_score >= 0.85 else 0.0,
            )
            matched_via = "hybrid"
            hybrid_score = base_hybrid

            # Si le texte cite explicitement une référence existante ET reste thématiquement cohérent
            if ref in explicit_refs and sem_score >= 0.78:
                hybrid_score = max(base_hybrid, min(0.99, sem_score))
                matched_via = "explicit_ref"

            candidates.append({
                "surah_ayah": ref,
                "hybrid_score": round(hybrid_score, 4),
                "lexical_score": round(lex_score, 4),
                "semantic_score": round(sem_score, 4),
                "matched_edition": matched_edition,
                "matched_via": matched_via,
                "canonical_text": self.editions[matched_edition]["verses"][ref],
            })

        candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
        best = candidates[0]

        if best["hybrid_score"] < confidence_threshold:
            return {
                "found": False,
                "surah_ayah": None,
                "confidence": best["hybrid_score"],
                "matched_via": "rejected",
                "reason": "Aucun verset ne dépasse le seuil de confiance (citation probablement inventée ou hors corpus).",
                "candidates": candidates[:top_k],
            }

        return {
            "found": True,
            "surah_ayah": best["surah_ayah"],
            "confidence": best["hybrid_score"],
            "matched_edition": best["matched_edition"],
            "matched_via": best["matched_via"],
            "canonical_text": best["canonical_text"],
            "candidates": candidates[:top_k],
        }