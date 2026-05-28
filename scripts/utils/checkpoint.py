import json
import os
from typing import Dict, Any

class Checkpoint:
    def __init__(self, path: str):
        self.path = path
        self.data: Dict[str, Any] = {
            "last_article_id": 0,
            "processed_hashes": set(),
        }
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
                raw["processed_hashes"] = set(raw.get("processed_hashes", []))
                self.data = raw

    def seen(self, abstract_hash: str) -> bool:
        return abstract_hash in self.data["processed_hashes"]

    def mark(self, article_id: int, abstract_hash: str):
        self.data["last_article_id"] = max(
            self.data["last_article_id"], article_id
        )
        self.data["processed_hashes"].add(abstract_hash)

    def flush(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            out = dict(self.data)
            out["processed_hashes"] = list(out["processed_hashes"])
            json.dump(out, f, ensure_ascii=False, indent=2)
