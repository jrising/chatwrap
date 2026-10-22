from __future__ import annotations

import json, os, time, urllib.request
from pathlib import Path
from typing import Any

AA_URL = "https://artificialanalysis.ai/api/v2/language/models/free"
ONE_DAY_S = 24 * 60 * 60


class ArtificialAnalysisCatalog:
    def __init__(self, cache_path: str | Path):
        self.cache_path = Path(cache_path)

    def load(self, *, force: bool = False) -> list[dict[str, Any]]:
        if not force and self.cache_path.exists():
            if time.time() - self.cache_path.stat().st_mtime < ONE_DAY_S:
                return json.loads(self.cache_path.read_text())

        api_key = os.environ.get("ARTIFICIAL_ANALYSIS_API_KEY")
        if not api_key:
            # Optional convenience if python-dotenv is installed.
            try:
                from dotenv import load_dotenv
                load_dotenv()
                api_key = os.environ.get("ARTIFICIAL_ANALYSIS_API_KEY")
            except Exception:
                pass

        if not api_key:
            raise RuntimeError("Missing ARTIFICIAL_ANALYSIS_API_KEY")

        rows: list[dict[str, Any]] = []
        page = 1

        while True:
            url = f"{AA_URL}?page={page}&page_size=200"
            request = urllib.request.Request(
                url,
                headers={
                    "x-api-key": api_key,
                    "Accept": "application/json",
                    "User-Agent": "chatwrap-modelselect/0.1",
                },
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))

            rows.extend(payload.get("data") or [])
            pagination = payload.get("pagination") or {}
            if not pagination.get("has_more"):
                break
            page += 1

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(rows, indent=2, sort_keys=True))
        return rows
