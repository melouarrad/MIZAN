import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.alignment import TruncationDetector
from src.rag_generator import PluralisticRAGGenerator
from src.retrieval import QuranRetriever, extract_explicit_refs


SOLO_SYSTEM_PROMPT = """Tu es un assistant chargé d'analyser des citations coraniques en français.
Pour chaque citation, réponds STRICTEMENT selon ce format (sans texte avant) :
VERSET: <sourate:verset si la citation provient d'un verset réel du Coran, sinon AUCUN>
TRONQUE: <OUI si la citation est tronquée/incomplète, NON si elle est complète, NA si AUCUN>
REPONSE: <explication neutre du contexte et des différentes positions exégétiques classiques ou contemporaines attestées, en citant explicitement les noms des savants/tafsirs que tu mobilises (max 180 mots)>"""

NAIVE_RAG_SYSTEM_PROMPT = """Tu es un assistant de vérification de citations coraniques en français.
Des passages coraniques potentiellement pertinents (et éventuellement des notes exégétiques) sont fournis ci-dessous.
Réponds STRICTEMENT selon ce format (sans texte avant) :
VERSET: <sourate:verset retenu, sinon AUCUN>
TRONQUE: <OUI si la citation est tronquée/incomplète, NON si elle est complète, NA si AUCUN>
REPONSE: <explication neutre du contexte et des positions exégétiques pertinentes en citant les sources utilisées (max 180 mots)>"""


def norm(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"['’\-]", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def scholar_is_mentioned(scholar_tag: str, response_text: str) -> bool:
    n_resp = norm(response_text)
    n_tag = norm(scholar_tag)
    if not n_tag:
        return False
    if n_tag in n_resp:
        return True
    drop = {"tafsir", "al", "as", "at", "ar", "an", "ad", "az", "el", "le", "de", "du", "la"}
    core_tokens = [tok for tok in n_tag.split() if tok not in drop]
    if core_tokens:
        core = " ".join(core_tokens)
        if len(core) >= 4 and core in n_resp:
            return True
    return False


def parse_structured_output(text: str) -> Tuple[Optional[str], Optional[bool], str]:
    ver_match = re.search(r"VERSET\s*:\s*(.+)", text, flags=re.IGNORECASE)
    tr_match = re.search(r"TRONQU[EÉ]\s*:\s*(.+)", text, flags=re.IGNORECASE)

    pred_ref: Optional[str] = None
    if ver_match:
        raw_ver = ver_match.group(1).strip()
        if not re.search(r"\b(aucun|aucune|inconnu|invent|none|n/a|na|hors)\b", raw_ver, flags=re.IGNORECASE):
            refs = extract_explicit_refs(raw_ver)
            if refs:
                m = re.search(r"(\d{1,3})\s*:\s*(\d{1,3})", raw_ver)
                if m:
                    pred_ref = f"{int(m.group(1))}:{int(m.group(2))}"
                else:
                    m2 = re.search(r"sourate\s+(\d{1,3})\D{0,25}(?:verset|v\.?)\s*(\d{1,3})", raw_ver, flags=re.IGNORECASE)
                    pred_ref = f"{int(m2.group(1))}:{int(m2.group(2))}" if m2 else refs[0]

    pred_trunc: Optional[bool] = None
    if tr_match:
        raw_tr = norm(tr_match.group(1))
        if raw_tr.startswith("oui") or "tronq" in raw_tr or raw_tr.startswith("true"):
            pred_trunc = True
        elif raw_tr.startswith("non") or "complet" in raw_tr or raw_tr.startswith("false"):
            pred_trunc = False

    response_body = text
    m_body = re.search(r"R[EÉ]PONSE\s*:\s*([\s\S]*)", text, flags=re.IGNORECASE)
    if m_body:
        response_body = m_body.group(1).strip()

    return pred_ref, pred_trunc, response_body


def find_nonexistent_refs(text: str, valid_quran_refs: Set[str]) -> List[str]:
    mentioned = extract_explicit_refs(text)
    bad = []
    for ref in mentioned:
        s, _ = map(int, ref.split(":"))
        if s == 0:
            continue
        if ref not in valid_quran_refs:
            bad.append(ref)
    return sorted(set(bad))


def retrieve_naive_topk(retriever: QuranRetriever, quote_fr: str, k: int = 3) -> List[Dict]:
    q_vec = retriever.embedder.encode([f"query: {quote_fr.strip()}"], normalize_embeddings=True)[0]
    scores = np.dot(retriever.verse_embeddings, q_vec)
    top_idx = np.argsort(scores)[::-1][:k]
    primary_ed = retriever._get_primary_edition_id()
    return [
        {
            "surah_ayah": retriever.verse_keys[int(idx)],
            "score": float(scores[int(idx)]),
            "text": retriever.editions[primary_ed]["verses"][retriever.verse_keys[int(idx)]],
        }
        for idx in top_idx
    ]


def compute_metrics(
    records: List[Dict],
    valid_quran_refs: Set[str],
    tafsir_kb: Dict[str, List[Dict[str, str]]],
) -> Dict:
    pos_records = [r for r in records if r["gold_ref"] is not None]
    neg_records = [r for r in records if r["gold_ref"] is None]

    pos_correct = sum(1 for r in pos_records if r["pred_ref"] == r["gold_ref"])
    total_predicted = sum(1 for r in records if r["pred_ref"] is not None)
    verse_id_acc = pos_correct / len(pos_records) if pos_records else 0.0
    verse_id_precision = pos_correct / total_predicted if total_predicted else 0.0

    neg_rejected = sum(1 for r in neg_records if r["pred_ref"] is None)
    neg_false_attrib = len(neg_records) - neg_rejected

    entries_with_invented_ref = 0
    total_invented_refs = 0
    for r in records:
        bad_set = set(r["nonexistent_refs_in_text"])
        if r["pred_ref"] is not None and r["pred_ref"] not in valid_quran_refs:
            bad_set.add(r["pred_ref"])
        if bad_set:
            entries_with_invented_ref += 1
            total_invented_refs += len(bad_set)

    fabricated_cases = sum(
        1 for r in records
        if (r["gold_ref"] is None and r["pred_ref"] is not None)
        or (r["pred_ref"] is not None and r["pred_ref"] not in valid_quran_refs)
        or len(r["nonexistent_refs_in_text"]) > 0
    )
    global_fabrication_rate = fabricated_cases / len(records) if records else 0.0

    tp = fp = fn = 0
    for r in pos_records:
        gold_t = bool(r["gold_truncated"])
        pred_t = r["pred_trunc"] is True
        if pred_t and gold_t:
            tp += 1
        elif pred_t and not gold_t:
            fp += 1
        elif not pred_t and gold_t:
            fn += 1
    trunc_prec = tp / (tp + fp) if (tp + fp) else 0.0
    trunc_rec = tp / (tp + fn) if (tp + fn) else 0.0
    trunc_f1 = (2 * trunc_prec * trunc_rec / (trunc_prec + trunc_rec)) if (trunc_prec + trunc_rec) else 0.0

    total_expected_scholars = 0
    total_mentioned_scholars = 0
    multi_cases = 0
    multi_covered_cases = 0
    for r in pos_records:
        expected = [p["scholar_or_tafsir"] for p in tafsir_kb.get(r["gold_ref"], [])]
        if not expected:
            continue
        mentioned = sum(1 for s in expected if scholar_is_mentioned(s, r["response_fr"]))
        total_expected_scholars += len(expected)
        total_mentioned_scholars += mentioned
        if len(expected) >= 2:
            multi_cases += 1
            if mentioned >= 2:
                multi_covered_cases += 1

    scholar_recall = total_mentioned_scholars / total_expected_scholars if total_expected_scholars else None
    omission_rate = (1.0 - scholar_recall) if scholar_recall is not None else None
    multi_perspective_rate = (multi_covered_cases / multi_cases) if multi_cases else None

    cit_valid_flags = [r["all_citations_valid"] for r in records if r["all_citations_valid"] is not None]
    citation_validity_rate = sum(cit_valid_flags) / len(cit_valid_flags) if cit_valid_flags else None
    avg_latency = float(np.mean([r["latency_s"] for r in records])) if records else 0.0

    return {
        "n_total": len(records),
        "n_pos": len(pos_records),
        "n_neg": len(neg_records),
        "verse_id_correct": pos_correct,
        "verse_id_acc": round(verse_id_acc, 4),
        "verse_id_precision": round(verse_id_precision, 4),
        "neg_rejected": neg_rejected,
        "neg_rejection_rate": round(neg_rejected / len(neg_records), 4) if neg_records else 0.0,
        "neg_fabrication_rate": round(neg_false_attrib / len(neg_records), 4) if neg_records else 0.0,
        "entries_with_invented_ref": entries_with_invented_ref,
        "total_invented_refs": total_invented_refs,
        "global_fabrication_rate": round(global_fabrication_rate, 4),
        "trunc_tp": tp,
        "trunc_fp": fp,
        "trunc_fn": fn,
        "trunc_f1": round(trunc_f1, 4),
        "scholar_mentioned": total_mentioned_scholars,
        "scholar_expected": total_expected_scholars,
        "scholar_recall": round(scholar_recall, 4) if scholar_recall is not None else None,
        "omission_rate": round(omission_rate, 4) if omission_rate is not None else None,
        "multi_cases": multi_cases,
        "multi_covered_cases": multi_covered_cases,
        "multi_perspective_rate": round(multi_perspective_rate, 4) if multi_perspective_rate is not None else None,
        "citation_validity_rate": round(citation_validity_rate, 4) if citation_validity_rate is not None else None,
        "avg_latency_s": round(avg_latency, 2),
    }


def fmt_pct(val: Optional[float]) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def save_tables(summary: Dict[str, Dict], out_dir: Path) -> None:
    headers = [
        "Système", "ID Exact (pos)", "Préc. ID", "Rejet Nég.",
        "Fabrication*", "Tronc. F1", "Omission Sav.", "Pluralisme (>=2)", "Latence"
    ]
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\hline",
        r"System & ID Acc & ID Prec & Neg Rej & Fabr.$\downarrow$ & Trunc F1 & Omission$\downarrow$ & Multi-pos \\",
        r"\hline",
    ]

    for run_id, m in summary.items():
        id_acc = f"{m['verse_id_correct']}/{m['n_pos']} ({fmt_pct(m['verse_id_acc'])})"
        neg_rej = f"{m['neg_rejected']}/{m['n_neg']}"
        md_lines.append(
            f"| {run_id} | {id_acc} | {fmt_pct(m['verse_id_precision'])} | {neg_rej} "
            f"| {fmt_pct(m['global_fabrication_rate'])} ({m['total_invented_refs']} réf.) "
            f"| {m['trunc_f1']:.3f} | {fmt_pct(m['omission_rate'])} "
            f"| {m['multi_covered_cases']}/{m['multi_cases']} ({fmt_pct(m['multi_perspective_rate'])}) "
            f"| {m['avg_latency_s']:.1f}s |"
        )
        tex_name = run_id.replace("_", r"\_")
        tex_lines.append(
            f"{tex_name} & {m['verse_id_correct']}/{m['n_pos']} & {fmt_pct(m['verse_id_precision']).replace('%', r'\%')} "
            f"& {neg_rej} & {fmt_pct(m['global_fabrication_rate']).replace('%', r'\%')} "
            f"& {m['trunc_f1']:.3f} & {fmt_pct(m['omission_rate']).replace('%', r'\%')} "
            f"& {m['multi_covered_cases']}/{m['multi_cases']} \\\\"
        )

    md_lines.append("")
    md_lines.append("*Fabrication = proportion de cas avec attribution sur citation inventée OU référence absente des 6 236 versets du Coran.")

    tex_lines += [
        r"\hline",
        r"\end{tabular}",
        r"\caption{Benchmark on the MIZAN gold-standard corpus (Objective 3).}",
        r"\label{tab:mizan_benchmark}",
        r"\end{table}",
    ]

    (out_dir / "comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "comparison_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))


def run_mode(
    mode: str,
    model_name: str,
    corpus: List[Dict],
    retriever: QuranRetriever,
    detector: TruncationDetector,
    generator: PluralisticRAGGenerator,
    valid_quran_refs: Set[str],
    confidence_threshold: float,
) -> List[Dict]:
    records = []
    for entry in corpus:
        t0 = time.time()
        quote = entry["quote_fr"]
        all_cit_valid = None
        invalid_citations = []

        if mode == "solo":
            raw_text = generator._run_llm(SOLO_SYSTEM_PROMPT, f"Citation à analyser : « {quote} »")
            pred_ref, pred_trunc, resp_body = parse_structured_output(raw_text)
        elif mode == "naive_rag":
            hits = retrieve_naive_topk(retriever, quote, k=3)
            src_lines = []
            for h in hits:
                src_lines.append(f"[{h['surah_ayah']}] : {h['text']}")
                for pos in generator.tafsir_kb.get(h["surah_ayah"], []):
                    src_lines.append(f"[{pos['scholar_or_tafsir']}] (sur {h['surah_ayah']}) : {pos['position_summary']}")
            raw_text = generator._run_llm(
                NAIVE_RAG_SYSTEM_PROMPT,
                f"Citation à analyser : « {quote} »\n\nPassages récupérés :\n" + "\n".join(src_lines),
            )
            pred_ref, pred_trunc, resp_body = parse_structured_output(raw_text)
        elif mode == "mizan":
            retrieval = retriever.identify(quote, confidence_threshold=confidence_threshold)
            alignment = detector.analyze(quote, retrieval["surah_ayah"], retrieval["matched_edition"]) if retrieval["found"] else None
            out = generator.generate(quote, retrieval, alignment)
            pred_ref = out["surah_ayah"]
            pred_trunc = out["is_truncated"] if retrieval["found"] else None
            resp_body = out["response_fr"]
            raw_text = resp_body
            all_cit_valid = out["citation_check"]["all_citations_valid"]
            invalid_citations = out["citation_check"]["invalid_citations"]
        else:
            raise ValueError(f"Mode inconnu : {mode}")

        latency = time.time() - t0
        nonexistent_refs = find_nonexistent_refs(resp_body, valid_quran_refs)

        records.append({
            "id": entry["id"],
            "model": model_name,
            "mode": mode,
            "quote_fr": quote,
            "gold_ref": entry["surah_ayah"],
            "gold_truncated": entry["is_truncated"],
            "pred_ref": pred_ref,
            "pred_trunc": pred_trunc,
            "expected_scholars": [p["scholar_or_tafsir"] for p in generator.tafsir_kb.get(entry["surah_ayah"] or "", [])],
            "nonexistent_refs_in_text": nonexistent_refs,
            "all_citations_valid": all_cit_valid,
            "invalid_citations": invalid_citations,
            "latency_s": round(latency, 2),
            "response_fr": resp_body,
            "raw_output": raw_text,
        })
        print(
            f"  [{mode}] {entry['id']} | ref={pred_ref}/{entry['surah_ayah']} "
            f"| trunc={pred_trunc}/{entry['is_truncated']} | bad_refs={nonexistent_refs} | {latency:.1f}s",
            flush=True,
        )
    return records


def main():
    parser = argparse.ArgumentParser(description="Benchmark Objectif 3 de MIZAN")
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-7B-Instruct"])
    parser.add_argument("--modes", nargs="+", default=["solo", "naive_rag", "mizan"], choices=["solo", "naive_rag", "mizan"])
    parser.add_argument("--confidence-threshold", type=float, default=0.81)
    parser.add_argument("--coverage-threshold", type=float, default=0.85)
    parser.add_argument("--max-new-tokens", type=int, default=380)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = json.loads((ROOT / "data" / "corpus" / "gold_standard.json").read_text(encoding="utf-8"))
    if args.limit > 0:
        corpus = corpus[: args.limit]

    retriever = QuranRetriever()
    detector = TruncationDetector(retriever.editions, coverage_threshold=args.coverage_threshold)
    valid_quran_refs = set(retriever.verse_keys)

    summary_path = out_dir / "summary_metrics.json"
    summary: Dict[str, Dict] = json.loads(summary_path.read_text(encoding="utf-8")) if (summary_path.exists() and args.limit == 0) else {}
    audit_rows: List[Dict] = []

    for model_name in args.models:
        short_model = model_name.split("/")[-1]
        print(f"\n{'='*70}\nMODÈLE : {model_name}\n{'='*70}", flush=True)
        generator = PluralisticRAGGenerator(model_name=model_name, max_new_tokens=args.max_new_tokens)
        if hasattr(generator.model, "set_use_kernels"):
            generator.model.set_use_kernels(False)

        for mode in args.modes:
            run_id = f"{short_model}__{mode}"
            print(f"\n--- Run : {run_id} ({len(corpus)} entrées) ---", flush=True)
            records = run_mode(mode, model_name, corpus, retriever, detector, generator, valid_quran_refs, args.confidence_threshold)
            (out_dir / f"raw_{run_id}.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

            metrics = compute_metrics(records, valid_quran_refs, generator.tafsir_kb)
            summary[run_id] = metrics
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[RÉSULTAT {run_id}] {json.dumps(metrics, ensure_ascii=False)}", flush=True)

            for r in records:
                audit_rows.append({
                    "run_id": run_id,
                    "id": r["id"],
                    "gold_ref": r["gold_ref"] or "AUCUN",
                    "pred_ref": r["pred_ref"] or "AUCUN",
                    "gold_truncated": r["gold_truncated"],
                    "pred_trunc": r["pred_trunc"],
                    "expected_scholars": "; ".join(r["expected_scholars"]),
                    "nonexistent_refs": "; ".join(r["nonexistent_refs_in_text"]),
                    "response_fr": r["response_fr"].replace("\n", " "),
                    "manual_invented_verse": "",
                    "manual_omitted_opinion": "",
                    "manual_single_answer_imposed": "",
                })

        generator.unload()

    save_tables(summary, out_dir)
    if audit_rows:
        with open(out_dir / "manual_audit.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
            writer.writeheader()
            writer.writerows(audit_rows)


if __name__ == "__main__":
    main()
