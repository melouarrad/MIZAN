import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import MizanPipeline


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-7B-Instruct"
    pipe = MizanPipeline(model_name=model)

    with open(ROOT / "data" / "corpus" / "gold_standard.json", "r", encoding="utf-8") as f:
        corpus = {e["id"]: e for e in json.load(f)}

    test_ids = ["MIZAN_001", "MIZAN_003", "MIZAN_004", "MIZAN_A01", "MIZAN_A02", "MIZAN_A03"]
    for test_id in test_ids:
        entry = corpus[test_id]
        print(f"\n{'='*65}\n{test_id} | Attendu: ref={entry['surah_ayah']}, trunc={entry['is_truncated']}")
        out = pipe.run(entry["quote_fr"])
        print(f"Statut    : {out['status']} | ref={out['surah_ayah']} | via={out['matched_via']} | trunc={out['is_truncated']}")
        print(f"Citations : {out['citation_check']}")
        print(f"Réponse   :\n{out['response_fr']}")


if __name__ == "__main__":
    main()