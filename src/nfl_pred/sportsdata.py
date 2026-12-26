"""Optional SportsData.io v3 NFL API client (reads SPORTSDATA_API_KEY from local .env)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from nfl_pred.config import DATA_RAW_DIR, ensure_dirs

BASE_URL = "https://api.sportsdata.io/v3/nfl"


class SportsDataClient:
    """Rate-limited client for SportsData.io NFL API."""

    def __init__(self, api_key: str | None = None, min_delay_sec: float = 1.2) -> None:
        load_dotenv()
        self.api_key = (api_key or os.getenv("SPORTSDATA_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError(
                "Missing SPORTSDATA_API_KEY. Copy .env.example to .env and set SPORTSDATA_API_KEY locally."
            )
        self.min_delay_sec = min_delay_sec
        self._last_call = 0.0
        self.session = requests.Session()
        self.session.headers.update({"Ocp-Apim-Subscription-Key": self.api_key})

    def _get(self, path: str) -> list | dict:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_delay_sec:
            time.sleep(self.min_delay_sec - elapsed)
        url = f"{BASE_URL}/{path.lstrip('/')}"
        resp = self.session.get(url, timeout=30)
        self._last_call = time.monotonic()
        resp.raise_for_status()
        return resp.json()

    def fetch_and_save(self, endpoint: str, name: str) -> Path:
        ensure_dirs()
        out_dir = DATA_RAW_DIR / "sportsdata"
        out_dir.mkdir(parents=True, exist_ok=True)
        data = self._get(endpoint)
        json_path = out_dir / f"{name}.json"
        json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if isinstance(data, list) and data:
            pd.DataFrame(data).to_parquet(out_dir / f"{name}.parquet", index=False)
        return json_path

    def sync_week_context(self, season: str, week: int) -> dict[str, Path]:
        """Fetch live weekly games, injuries, depth charts, and pregame odds (e.g., season='2026REG')."""
        return {
            "games": self.fetch_and_save(f"scores/json/ScoresByWeek/{season}/{week}", f"games_{season}_w{week}"),
            "injuries": self.fetch_and_save(f"stats/json/Injuries/{season}/{week}", f"injuries_{season}_w{week}"),
            "depth_charts": self.fetch_and_save("scores/json/DepthCharts", f"depth_charts_{season}_w{week}"),
            "pregame_odds": self.fetch_and_save(
                f"odds/json/GameOddsByWeek/{season}/{week}", f"odds_{season}_w{week}"
            ),
        }
