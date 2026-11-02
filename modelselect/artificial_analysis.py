from __future__ import annotations

import json, logging, os, tempfile, threading, time, urllib.request
from pathlib import Path
from typing import Any

AA_URL = "https://artificialanalysis.ai/api/v2/language/models/free"
ONE_DAY_S = 24 * 60 * 60


class ArtificialAnalysisCatalog:
    def __init__(self, cache_path: str | Path):
        self.cache_path = Path(cache_path)
        self._state_lock = threading.Lock()
        self._refreshing = False

    def load(self, *, force: bool = False) -> list[dict[str, Any]]:
        rows, stale = self._read_cache()

        if force:
            self._refresh()
            return self._read_cache()[0]

        # Return immediately, including stale data.  A missing cache returns [].
        if stale:
            self._start_background_refresh()

        return rows

    def _read_cache(self) -> tuple[list[dict[str, Any]], bool]:
        try:
            age = time.time() - self.cache_path.stat().st_mtime
            rows = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return rows, age >= ONE_DAY_S
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return [], True

    def _start_background_refresh(self) -> None:
        with self._state_lock:
            if self._refreshing:
                return
            self._refreshing = True

        def run() -> None:
            try:
                # Another caller may already have refreshed while queued.
                _, stale = self._read_cache()
                if stale:
                    self._refresh()
            except Exception:
                logging.exception("Artificial Analysis cache refresh failed")
            finally:
                with self._state_lock:
                    self._refreshing = False

        threading.Thread(
            target=run,
            name="artificial-analysis-cache-refresh",
            daemon=True,
        ).start()

    def _refresh(self) -> None:
        api_key = os.environ.get("ARTIFICIAL_ANALYSIS_API_KEY")
        if not api_key:
            try:
                from dotenv import load_dotenv
                load_dotenv()
                api_key = os.environ.get("ARTIFICIAL_ANALYSIS_API_KEY")
            except ImportError:
                pass
        if not api_key:
            raise RuntimeError("Missing ARTIFICIAL_ANALYSIS_API_KEY")

        rows: list[dict[str, Any]] = []
        page = 1
        while True:
            request = urllib.request.Request(
                f"{AA_URL}?page={page}&page_size=200",
                headers={"x-api-key": api_key, "Accept": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))

            rows.extend(payload.get("data") or [])
            if not (payload.get("pagination") or {}).get("has_more"):
                break
            page += 1

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8",
            dir=self.cache_path.parent, delete=False
        ) as f:
            json.dump(rows, f, indent=2, sort_keys=True)
            temp_path = Path(f.name)

        os.replace(temp_path, self.cache_path)  # atomic replacement
