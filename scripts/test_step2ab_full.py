import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.retrieval import QuranRetriever
from src.alignment import TruncationDetector


def main():
    retriever = QuranRetriever()
    detector = TruncationDetector(retriever.editions)

    with open(ROOT / "data" / "corpus" / "gold_standard.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)

    pos_total = pos_correct = 0
    neg_total = neg_rejected = 0
    tp = fp = fn = 0

    for entry in corpus:
        eid = entry["id"]
        quote = entry.get("quote_fr")
        expected_ref = entry["surah_ayah"]
        expected_trunc = entry["is_truncated"]

        if not quote:
            print(f"[{eid}] SKIP (quote_fr vide/null)")
            continue

        res = retriever.identify(quote)

        if expected_ref is None:
            neg_total += 1
            if not res["found"]:
                neg_rejected += 1
                print(f"[{eid}] OK (rejeté, conf_max={res['confidence']})")
            else:
                print(f"[{eid}] FAUX POSITIF -> prédit {res['surah_ayah']} (conf={res['confidence']})")
            continue

        pos_total += 1
        if not res["found"]:
            top = res["candidates"][0] if res["candidates"] else {}
            print(
                f"[{eid}] MANQUÉ (attendu {expected_ref}) -> conf_max={res['confidence']} "
                f"(top1={top.get('surah_ayah')}, lex={top.get('lexical_score')}, sem={top.get('semantic_score')})"
            )
            if expected_trunc:
                fn += 1
            continue

        pred_ref = res["surah_ayah"]
        ref_ok = pred_ref == expected_ref
        if ref_ok:
            pos_correct += 1

        align = detector.analyze(quote, pred_ref, res["matched_edition"])
        pred_trunc = align["is_truncated"]

        if pred_trunc and expected_trunc:
            tp += 1
        elif pred_trunc and not expected_trunc:
            fp += 1
        elif not pred_trunc and expected_trunc:
            fn += 1

        status = "OK" if (ref_ok and pred_trunc == expected_trunc) else "ECART"
        print(
            f"[{eid}] {status} | ref: {pred_ref}/{expected_ref} (conf={res['confidence']}) | "
            f"trunc: {pred_trunc}/{expected_trunc} (cov={align['coverage_ratio']*100:.0f}%)"
        )

    precision_t = tp / (tp + fp) if (tp + fp) else 0.0
    recall_t = tp / (tp + fn) if (tp + fn) else 0.0
    f1_t = 2 * precision_t * recall_t / (precision_t + recall_t) if (precision_t + recall_t) else 0.0

    print("\n=== RÉSUMÉ ÉTAPES 2a + 2b ===")
    print(f"Identification verset : {pos_correct}/{pos_total} ({(pos_correct/pos_total*100 if pos_total else 0):.1f}%)")
    print(f"Rejet cas inventés    : {neg_rejected}/{neg_total}")
    print(f"Troncature F1         : {f1_t:.3f} (TP={tp}, FP={fp}, FN={fn})")


if __name__ == "__main__":
    main()