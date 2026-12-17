import gc
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = """Tu es le module de rédaction finale de MIZAN, un vérificateur de citations coraniques neutre et pluraliste.
RÈGLES STRICTES :
1. Rôle purement rédactionnel : ne remets jamais en cause la référence du verset ni le diagnostic de troncature fournis par le système déterministe.
2. Utilise EXCLUSIVEMENT les sources fournies ci-dessous (verset complet, versets voisins, positions exégétiques). N'ajoute aucun fait, verset, date ou nom de savant extérieur.
3. Chaque affirmation factuelle ou interprétative doit citer explicitement sa source entre crochets en reprenant exactement les étiquettes fournies, une seule étiquette par crochet (ex. [2:190] [2:191] [Ibn Kathir] [Al-Tabari]).
4. Pluralisme obligatoire : si plusieurs positions exégétiques sont fournies, présente-les TOUTES de manière équilibrée sans imposer une unique interprétation.
5. Si aucune position exégétique n'est fournie, écris explicitement qu'aucun commentaire exégétique n'est disponible dans la base locale pour ce verset.
6. Réponds en français clair, neutre et concis (maximum 180 mots)."""


class PluralisticRAGGenerator:
    """
    Étape 2c de MIZAN : rédaction contextuelle et pluraliste via PyTorch / transformers
    sur GPU local (sans Ollama), strictement contrainte aux sources récupérées.
    """

    def __init__(
        self,
        tafsir_kb_path: str = "data/tafsir_kb.json",
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        max_new_tokens: int = 350,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.tafsir_kb = self._load_tafsir_kb(tafsir_kb_path)

        print(f"[RAG] Chargement du modèle {self.model_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        if torch.cuda.is_available():
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=torch.bfloat16,
                    device_map="auto",
                    use_kernels=False,
                )
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    use_kernels=False,
                )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)

        if hasattr(self.model, "set_use_kernels"):
            self.model.set_use_kernels(False)
        self.model.eval()
        print("[RAG] Modèle prêt.")

    def _load_tafsir_kb(self, path: str) -> Dict[str, List[Dict[str, str]]]:
        kb_path = Path(path)
        if not kb_path.exists():
            raise FileNotFoundError(
                f"Base de tafsirs introuvable : {kb_path}. "
                "Exécutez d'abord python scripts/build_tafsir_kb.py."
            )
        with open(kb_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_sources_block(
        self, alignment: Dict, positions: List[Dict[str, str]]
    ) -> tuple[str, set]:
        lines = []
        allowed_tags = set()

        ref = alignment["surah_ayah"]
        lines.append(
            f"[{ref}] (verset complet, {alignment['matched_edition']}) : {alignment['canonical_verse']}"
        )
        allowed_tags.add(ref)

        surrounding = alignment.get("surrounding_context", {})
        for v in surrounding.get("previous_verses", []):
            lines.append(f"[{v['surah_ayah']}] (verset précédent) : {v['text']}")
            allowed_tags.add(v["surah_ayah"])
        for v in surrounding.get("next_verses", []):
            lines.append(f"[{v['surah_ayah']}] (verset suivant) : {v['text']}")
            allowed_tags.add(v["surah_ayah"])

        if positions:
            lines.append("\nPositions exégétiques attestées :")
            for pos in positions:
                tag = pos["scholar_or_tafsir"]
                lines.append(f"[{tag}] : {pos['position_summary']}")
                allowed_tags.add(tag)
        else:
            lines.append("\nPositions exégétiques attestées : AUCUNE dans la base locale.")

        return "\n".join(lines), allowed_tags

    def _validate_citations(self, text: str, allowed_tags: set) -> Dict:
        found_tags = [t.strip() for t in re.findall(r"\[([^\[\]]+)\]", text)]
        invalid_tags = [t for t in found_tags if t not in allowed_tags]
        used_valid = sorted({t for t in found_tags if t in allowed_tags})
        return {
            "cited_valid_sources": used_valid,
            "invalid_citations": invalid_tags,
            "all_citations_valid": len(invalid_tags) == 0 and len(used_valid) > 0,
        }

    def _run_llm(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )

        gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def generate(
        self, quote_fr: str, retrieval: Dict, alignment: Optional[Dict]
    ) -> Dict:
        if not retrieval.get("found") or alignment is None:
            return {
                "status": "rejected",
                "surah_ayah": None,
                "matched_via": retrieval.get("matched_via", "rejected"),
                "is_truncated": False,
                "sources_provided": [],
                "expected_scholars": [],
                "response_fr": (
                    "Aucun verset coranique authentifié ne correspond avec un niveau de confiance suffisant "
                    "à cette citation dans les traductions françaises indexées. MIZAN refuse d'attribuer "
                    "une référence non vérifiée."
                ),
                "citation_check": {
                    "cited_valid_sources": [],
                    "invalid_citations": [],
                    "all_citations_valid": True,
                },
            }

        ref = alignment["surah_ayah"]
        positions = self.tafsir_kb.get(ref, [])
        sources_block, allowed_tags = self._build_sources_block(alignment, positions)

        trunc_label = "TRONQUÉE" if alignment["is_truncated"] else "COMPLÈTE"
        user_prompt = (
            f"Citation soumise : « {quote_fr} »\n"
            f"Verset identifié (module 2a) : [{ref}]\n"
            f"Diagnostic de complétude (module 2b) : {trunc_label} "
            f"(couverture : {alignment['coverage_ratio']*100:.1f}% — {alignment['omission_summary']})\n\n"
            f"SOURCES AUTORISÉES :\n{sources_block}\n\n"
            "Rédige la restitution contextuelle et pluraliste en citant les étiquettes entre crochets."
        )

        answer = self._run_llm(SYSTEM_PROMPT, user_prompt)
        citation_check = self._validate_citations(answer, allowed_tags)

        return {
            "status": "verified",
            "surah_ayah": ref,
            "matched_edition": alignment["matched_edition"],
            "matched_via": retrieval.get("matched_via", "hybrid"),
            "is_truncated": alignment["is_truncated"],
            "coverage_ratio": alignment["coverage_ratio"],
            "omission_summary": alignment["omission_summary"],
            "sources_provided": sorted(allowed_tags),
            "expected_scholars": [p["scholar_or_tafsir"] for p in positions],
            "response_fr": answer,
            "citation_check": citation_check,
        }

    def unload(self) -> None:
        """Libère la VRAM GPU (utile pour enchaîner plusieurs modèles dans le benchmark)."""
        del self.model
        del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()