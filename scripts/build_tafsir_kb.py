import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = ROOT / "data" / "corpus" / "gold_standard.json"
OUT_PATH = ROOT / "data" / "tafsir_kb.json"


def main():
    with open(GOLD_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    kb = {}
    warnings = []

    for entry in corpus:
        eid = entry.get("id")
        ref = entry.get("surah_ayah")
        if not entry.get("quote_fr"):
            warnings.append(f"{eid}: quote_fr manquant ou null")
        if ref is None:
            continue
        positions = entry.get("exegetical_positions") or []
        if entry.get("is_pluralistic") and not positions:
            warnings.append(f"{eid} ({ref}): is_pluralistic=True mais exegetical_positions vide")
        if positions:
            existing = kb.setdefault(ref, [])
            seen = {p["scholar_or_tafsir"] for p in existing}
            for pos in positions:
                if pos["scholar_or_tafsir"] not in seen:
                    existing.append({
                        "scholar_or_tafsir": pos["scholar_or_tafsir"],
                        "position_summary": pos["position_summary"],
                    })
                    seen.add(pos["scholar_or_tafsir"])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(kb, f, ensure_ascii=False, indent=2)

    print(f"[OK] {len(kb)} versets indexés dans {OUT_PATH}")
    if warnings:
        print("\n[ATTENTION] Anomalies dans gold_standard.json :")
        for w in warnings:
            print(f" - {w}")


if __name__ == "__main__":
    main()