import json
import os
import urllib.error
import urllib.request

BASE_URL = "https://cdn.jsdelivr.net/gh/fawazahmed0/quran-api@1"
OUTPUT_DIR = "data/quran_fr"

def fetch_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    editions = fetch_json(f"{BASE_URL}/editions.json")

    fr_editions = {}
    for key, meta in editions.items():
        name = meta.get("name", key.replace("_", "-"))
        if (
            meta.get("language", "").lower() == "french"
            and not name.endswith(("-la", "-lad"))
            and not key.endswith(("_la", "_lad"))
        ):
            fr_editions[name] = meta

    print(f"{len(fr_editions)} traductions françaises trouvées :")
    for name, meta in fr_editions.items():
        author = meta.get("author", name)
        url = meta.get("link", f"{BASE_URL}/editions/{name}.json")
        print(f" - {name} ({author})...", end=" ")
        try:
            data = fetch_json(url)
        except urllib.error.HTTPError as e:
            print(f"ignoré (erreur HTTP {e.code})")
            continue

        indexed_verses = {
            f"{item['chapter']}:{item['verse']}": item["text"].strip()
            for item in data.get("quran", [])
        }

        out_path = os.path.join(OUTPUT_DIR, f"{name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "edition_id": name,
                "author": author,
                "total_verses": len(indexed_verses),
                "verses": indexed_verses
            }, f, ensure_ascii=False, indent=2)
        print(f"OK ({len(indexed_verses)} versets)")

    print(f"\nFichiers enregistrés dans {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()