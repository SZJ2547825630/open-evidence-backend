from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class RerankerPromptProfile:
    """
    Prompt/profile for reranking.

    Notes:
    - We keep it generic (string templates). Even if downstream reranker doesn't support
      "instruction" params, we can still apply templates by string formatting.
    """

    name: str
    query_template: str = "{query}"
    passage_template: str = "{passage}"
    cutoff_layers: Optional[List[int]] = None  # only for layerwise reranker

    def format_query(self, query: str) -> str:
        return self.query_template.format(query=query)

    def format_passage(self, passage: str) -> str:
        return self.passage_template.format(passage=passage)


def load_reranker_prompt_profile(
    json_path: str | Path,
    profile_name: str,
) -> RerankerPromptProfile:
    """
    Load reranker prompt profile from json.

    Expected format:
    {
      "profiles": {
        "default": {
          "query_template": "...{query}...",
          "passage_template": "...{passage}...",
          "cutoff_layers": [28]
        }
      }
    }
    """
    p = Path(json_path)
    data: Dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    profiles = data.get("profiles") or {}
    if profile_name not in profiles:
        raise KeyError(f"Prompt profile {profile_name!r} not found in {str(p)!r}")
    raw = profiles[profile_name] or {}
    return RerankerPromptProfile(
        name=profile_name,
        query_template=raw.get("query_template", "{query}"),
        passage_template=raw.get("passage_template", "{passage}"),
        cutoff_layers=raw.get("cutoff_layers"),
    )


