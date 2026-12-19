import json
import os
from pathlib import Path

import gradio as gr

from src.pipeline import MizanPipeline

MODEL = os.environ.get("MIZAN_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ROOT = Path(__file__).resolve().parent

pipe = MizanPipeline(model_name=MODEL)
pipe.generator.max_new_tokens = int(os.environ.get("MIZAN_MAX_TOKENS", "300"))

# Exemples de démo pris dans le gold standard (mêmes IDs que test_pipeline.py)
corpus = {e["id"]: e for e in json.loads((ROOT / "data/corpus/gold_standard.json").read_text(encoding="utf-8"))}
EXAMPLES = [[corpus[i]["quote_fr"]] for i in ["MIZAN_001", "MIZAN_003", "MIZAN_004", "MIZAN_A01", "MIZAN_A02", "MIZAN_A03"] if i in corpus and corpus[i].get("quote_fr")]


def check(quote):
    if not quote or not quote.strip():
        return "Saisissez une citation.", "", ""
    out = pipe.run(quote)

    if out["status"] == "rejected":
        header = "### ❌ Rejeté\nAucun verset authentifié ne correspond : citation probablement **inventée** ou hors corpus."
    else:
        from src.alignment import tokenize

        canon = pipe.retriever.editions[out["matched_edition"]]["verses"][out["surah_ayah"]]
        canon_set = set(tokenize(canon))
        foreign = [t for t in tokenize(quote) if t not in canon_set]
        if len(foreign) >= 2:
            trunc = (
                "🚨 **Citation ALTÉRÉE (falsifiée)** — mots absents du verset : "
                f"« {' '.join(foreign)} ». Le verset le plus proche est affiché à titre indicatif."
            )
        elif out["is_truncated"]:
            trunc = f"⚠️ **Citation TRONQUÉE** — {out['omission_summary']}"
        else:
            trunc = "✅ **Citation complète**"
        header = (
            f"### 📖 Verset {out['surah_ayah']}\n"
            f"Édition : {out['matched_edition']} · identifié via : {out['matched_via']} · "
            f"couverture : {out['coverage_ratio'] * 100:.0f} %\n\n{trunc}"
        )

    cc = out["citation_check"]
    ok = "✅ toutes valides" if cc["all_citations_valid"] else "⚠️ certaines invalides"
    audit = (
        f"**Citations du LLM : {ok}**\n\n"
        f"- Sources valides citées : {', '.join(cc['cited_valid_sources']) or '—'}\n"
        f"- Citations hors sources : {', '.join(cc['invalid_citations']) or 'aucune'}\n"
        f"- Sources autorisées : {', '.join(out.get('sources_provided', [])) or '—'}"
    )
    return header, out["response_fr"], audit


with gr.Blocks(title="MIZAN") as demo:
    gr.Markdown("# MIZAN\nVérification pluraliste de citations coraniques françaises")
    quote = gr.Textbox(label="Citation à vérifier", lines=4)
    btn = gr.Button("Vérifier", variant="primary")
    res = gr.Markdown()
    ans = gr.Textbox(label="Restitution pluraliste (LLM contraint aux sources)", lines=8)
    audit = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=quote)
    btn.click(check, quote, [res, ans, audit])

if __name__ == "__main__":
    demo.launch(share=True)