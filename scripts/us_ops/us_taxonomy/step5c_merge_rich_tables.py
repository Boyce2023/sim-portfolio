#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 5C: Merge all 15 V2.2 research-grade 5-col rich shards (us B01-B03 + pick B04-B07) into us_l3_core_pools_latest.json."""
from __future__ import annotations

import glob
import json
import os
import sys

OUT_DIR = "sim-portfolio/data/us_mainline_master"
RICH_DIR = os.path.join(OUT_DIR, "v22_rich_out")
MASTER_JSON = os.path.join(OUT_DIR, "us_l3_core_pools_latest.json")
MANIFEST_JSON = os.path.join(OUT_DIR, "v22_rich_manifest.json")


def main() -> None:
    master = json.load(open(MASTER_JSON, encoding="utf-8"))
    man = json.load(open(MANIFEST_JSON, encoding="utf-8"))
    expected_shards = [s["shard_id"] for s in man["us_shards"] + man["pick_shards"]]
    found = {os.path.basename(p).replace(".json", ""): p for p in sorted(glob.glob(os.path.join(RICH_DIR, "*.json")))}
    missing_shards = [s for s in expected_shards if s not in found]

    rich_map: dict[str, dict] = {}
    for sid, path in sorted(found.items()):
        obj = json.load(open(path, encoding="utf-8"))
        for row in obj.get("rows") or []:
            tk = str(row.get("ticker") or "").strip().upper()
            if tk:
                rich_map[tk] = {
                    "col2_pos": str(row.get("col2_pos") or "").strip(),
                    "col3_biz": str(row.get("col3_biz") or "").strip(),
                    "col4_qual": str(row.get("col4_qual") or "").strip(),
                    "col5_fin": str(row.get("col5_fin") or "").strip(),
                }

    stocks = master["stocks"]
    attached, missing_tks = 0, []
    for tk, s in stocks.items():
        if tk in rich_map and all(rich_map[tk].values()):
            s["rich_5col"] = rich_map[tk]
            attached += 1
        else:
            missing_tks.append(tk)

    master["schema_version"] = "2.2.0_research_5col_1600px"
    master["summary"]["rich_5col_attached"] = attached
    with open(MASTER_JSON, "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "ok": (not missing_shards) and (not missing_tks),
        "shards_found": len(found),
        "shards_expected": len(expected_shards),
        "missing_shards": missing_shards,
        "stocks_attached": attached,
        "stocks_total": len(stocks),
        "missing_tickers_sample": missing_tks[:15],
    }, ensure_ascii=False))
    allow_partial = "--allow-partial" in sys.argv
    if (missing_shards or missing_tks) and not allow_partial:
        sys.exit(1)


if __name__ == "__main__":
    main()
