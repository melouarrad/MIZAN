# MIZAN: Multi-perspective Interpretation of Verses for Nuanced Fact-Checking

**MIZAN** is a verifiable and pluralistic fact-checking system designed to analyze French Quranic quotations circulating in public discourse and media commentary. Unlike standard LLM-based approaches that risk fabricating verses or enforcing a single monolithic interpretation, MIZAN detects truncated passages (cherry-picking) and presents established scholarly pluralism grounded strictly in exegetical sources (*tafsir*).

## Key Features & Architecture

MIZAN separates deterministic verification from constrained text generation through a three-stage pipeline:

1. **Verse Identification (Non-LLM):** Semantic search with approximate matching across multiple French translations of the Quran to identify the exact surah and verse without hallucination risks.
2. **Truncation Detection (Non-LLM):** Classical text alignment comparing the quoted passage against canonical French translations to detect omitted clauses, conditions, or surrounding verses.
3. **Pluralistic Contextual Restitution (Constrained RAG):** An LLM restricted strictly to synthesis from retrieved neighboring verses and established works, enforcing mandatory citations and preserving multiple classical and contemporary scholarly positions.

## Repository Structure

```text
MIZAN/
├── data/
│   ├── quran_fr/          # Reference French translations of the Quran
│   ├── tafsirs/           # Structured exegetical commentaries
│   └── corpus/
│       └── gold_standard.json  # Annotated French quotations (truncation + pluralistic positions)
├── src/
│   ├── retrieval.py       # Step 1: Multi-translation semantic search
│   ├── alignment.py       # Step 2: Classical text alignment & truncation detection
│   └── rag_generator.py   # Step 3: Citation-enforced pluralistic RAG synthesis
├── eval/
│   └── run_eval.py        # Evaluation script (precision, truncation F1, fabrication rate)
├── requirements.txt
└── README.md
