import re
from difflib import SequenceMatcher
from typing import Dict, List

from src.retrieval import normalize_text


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", normalize_text(text))


class TruncationDetector:
    """
    Étape 2b de MIZAN : détection déterministe (sans LLM) des troncatures
    par alignement séquentiel classique et extraction des versets voisins.
    """

    def __init__(self, editions: Dict[str, Dict], coverage_threshold: float = 0.85):
        self.editions = editions
        self.coverage_threshold = coverage_threshold

    def get_surrounding_verses(
        self, surah_ayah: str, edition_id: str, window: int = 2
    ) -> Dict[str, List[Dict[str, str]]]:
        """Récupère les versets précédents et suivants dans la même sourate."""
        verses_dict = self.editions[edition_id]["verses"]
        surah, ayah = map(int, surah_ayah.split(":"))

        prev_verses = []
        for a in range(max(1, ayah - window), ayah):
            ref = f"{surah}:{a}"
            if ref in verses_dict:
                prev_verses.append({"surah_ayah": ref, "text": verses_dict[ref]})

        next_verses = []
        for a in range(ayah + 1, ayah + window + 1):
            ref = f"{surah}:{a}"
            if ref in verses_dict:
                next_verses.append({"surah_ayah": ref, "text": verses_dict[ref]})

        return {"previous_verses": prev_verses, "next_verses": next_verses}

    def analyze(
        self, quote_fr: str, surah_ayah: str, matched_edition: str
    ) -> Dict:
        """
        Aligne quote_fr sur le verset complet pour détecter toute omission
        de début, de milieu ou de fin de verset.
        """
        canonical_text = self.editions[matched_edition]["verses"][surah_ayah]
        quote_tokens = tokenize(quote_fr)
        canon_tokens = tokenize(canonical_text)

        if not canon_tokens:
            return {"is_truncated": False, "coverage_ratio": 0.0}

        matcher = SequenceMatcher(None, quote_tokens, canon_tokens, autojunk=False)
        matching_blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]

        matched_canon_tokens = sum(b.size for b in matching_blocks)
        coverage_ratio = matched_canon_tokens / len(canon_tokens)

        if matching_blocks:
            first_canon_idx = matching_blocks[0].b
            last_canon_idx = matching_blocks[-1].b + matching_blocks[-1].size
        else:
            first_canon_idx = 0
            last_canon_idx = 0

        # Détection des zones omises (tolérance de 2 mots pour les variantes mineures)
        prefix_omitted = first_canon_idx >= 3
        suffix_omitted = (len(canon_tokens) - last_canon_idx) >= 3

        # Détection d'une coupure interne (trou de >= 4 mots entre deux blocs alignés)
        internal_omission = False
        for i in range(len(matching_blocks) - 1):
            gap = matching_blocks[i + 1].b - (
                matching_blocks[i].b + matching_blocks[i].size
            )
            if gap >= 4:
                internal_omission = True
                break

        is_truncated = (
            coverage_ratio < self.coverage_threshold
            or prefix_omitted
            or suffix_omitted
            or internal_omission
        )

        omission_details = []
        if prefix_omitted:
            omitted_start = " ".join(canon_tokens[:first_canon_idx])
            omission_details.append(f"Début du verset omis (« {omitted_start}... »)")
        if internal_omission:
            omission_details.append("Passage interne omis au milieu du verset")
        if suffix_omitted:
            omitted_end = " ".join(canon_tokens[last_canon_idx:])
            omission_details.append(f"Fin du verset omise (« ...{omitted_end} »)")

        surrounding = self.get_surrounding_verses(surah_ayah, matched_edition, window=2)

        return {
            "surah_ayah": surah_ayah,
            "matched_edition": matched_edition,
            "is_truncated": is_truncated,
            "coverage_ratio": round(coverage_ratio, 4),
            "prefix_omitted": prefix_omitted,
            "suffix_omitted": suffix_omitted,
            "internal_omission": internal_omission,
            "omission_summary": "; ".join(omission_details) if omission_details else "Citation complète.",
            "canonical_verse": canonical_text,
            "surrounding_context": surrounding,
        }