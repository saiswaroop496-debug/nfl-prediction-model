"""Programmatically generate a verified data manifest from disk files directly."""

import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data")
OUT_PATH = DATA_DIR / "manifest_verified_inventory.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def audit_table(path: Path) -> dict:
    df = pd.read_parquet(path)
    info = {
        "path": str(path.as_posix()),
        "file_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
    }
    
    # Seasons
    if "season" in df.columns:
        s_vals = sorted(df["season"].dropna().unique().tolist())
        info["seasons"] = [int(s) for s in s_vals]
        info["min_season"] = int(min(s_vals)) if s_vals else None
        info["max_season"] = int(max(s_vals)) if s_vals else None
    
    # Weeks
    if "week" in df.columns:
        w_vals = sorted(df["week"].dropna().unique().tolist())
        info["min_week"] = float(min(w_vals)) if w_vals else None
        info["max_week"] = float(max(w_vals)) if w_vals else None

    # Date
    date_cols = [c for c in df.columns if "date" in c.lower() or "day" in c.lower() or "time" in c.lower()]
    for dc in date_cols:
        try:
            s_date = pd.to_datetime(df[dc].dropna())
            if len(s_date) > 0:
                info["date_column"] = dc
                info["min_date"] = str(s_date.min())
                info["max_date"] = str(s_date.max())
                break
        except Exception:
            pass

    # Grain estimate
    candidate_keys = [
        ["season", "week", "game_id"],
        ["season", "week", "team"],
        ["season", "week", "player_id"],
        ["season", "week", "club_code", "gsis_id"],
        ["game_id"],
    ]
    for ck in candidate_keys:
        if all(k in df.columns for k in ck):
            n_unique = len(df.drop_duplicates(subset=ck))
            info["key_checked"] = ck
            info["key_unique_ratio"] = round(n_unique / max(1, len(df)), 4)
            info["is_unique_grain"] = bool(n_unique == len(df))
            break

    return info


def main():
    tables = sorted(DATA_DIR.glob("**/*.parquet"))
    inventory = {}
    print(f"Scanning {len(tables)} parquet files...")
    for t in tables:
        try:
            name = str(t.relative_to(DATA_DIR).as_posix())
            inventory[name] = audit_table(t)
            print(f"  [OK] {name}: {inventory[name]['rows']} rows, seasons {inventory[name].get('seasons', 'N/A')}")
        except Exception as e:
            print(f"  [ERROR] {t}: {e}")

    with open(OUT_PATH, "w") as f:
        json.dump(inventory, f, indent=2)
    print(f"\nSaved verified inventory with {len(inventory)} tables to {OUT_PATH}")


if __name__ == "__main__":
    main()
