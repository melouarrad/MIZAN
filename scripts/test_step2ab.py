import json
from src.retrieval import QuranRetriever
from src.alignment import TruncationDetector


def main():
    retriever = QuranRetriever()
    detector = TruncationDetector(retriever.editions)

    with open("data/corpus/gold_standard.json", "r", encoding="utf-8") as f:
        corpus = {entry["id"]: entry for entry in json.load(f)}

    for test_id in ["MIZAN_001", "MIZAN_003", "MIZAN_A01", "MIZAN_A02"]:
        entry = corpus[test_id]
        print(f"\n=== {test_id} (Attendu: ref={entry['surah_ayah']}, tronqué={entry['is_truncated']}) ===")
        res = retriever.identify(entry["quote_fr"])

        if not res["found"]:
            print(f" -> Résultat MIZAN : Aucun verset trouvé (confiance max = {res['confidence']})")
            continue

        align = detector.analyze(entry["quote_fr"], res["surah_ayah"], res["matched_edition"])
        print(f" -> Verset identifié : {res['surah_ayah']} (confiance = {res['confidence']}, édition = {res['matched_edition']})")
        print(f" -> Troncature détectée : {align['is_truncated']} (couverture = {align['coverage_ratio']*100:.1f}%)")
        print(f" -> Diagnostic : {align['omission_summary']}")


if __name__ == "__main__":
    main()