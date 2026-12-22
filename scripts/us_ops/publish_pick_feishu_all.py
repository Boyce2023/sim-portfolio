#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publish all 8 live US pick strategy docs to Feishu Wiki under 选股总览.

Strictly never touches 赛道分类 (G22mwLW8wi0TfnkfolEcLvZ9nXb / Hlqrdo6pLosKsixOb2TcN7unnue).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, SCRIPT_DIR)

from feishu_pick_common import load_all_inputs
from feishu_pick_docs_part1 import build_multi_picks, build_overview
from feishu_pick_docs_part1b import build_antifraud_hub, build_v4_doc
from feishu_pick_docs_part2 import build_f01_peg, build_s05a, build_sector_sweet
from feishu_pick_docs_part2b import build_new_and_pv_radar

UNTOUCHED_OBJ = "Hlqrdo6pLosKsixOb2TcN7unnue"
OUT_DIR = "/tmp/pick_feishu_html_20261221"
UPLOADER = os.path.join(REPO_ROOT, "scripts", "feishu_human_uploader.py")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    master, yf_spot, tmap = load_all_inputs()
    docs_map = tmap["docs"]

    plan = [
        ("选股总览", "00_overview.html", build_overview),
        ("多策精选股", "01_multi_picks.html", build_multi_picks),
        ("V4 双层选股（主榜与发现雷达）", "02_v4_dual_layer.html", build_v4_doc),
        ("高增高利+回购", "03_s05a_rule45.html", build_s05a),
        ("芯片/电网/支付", "04_sector_sweet.html", build_sector_sweet),
        ("低PEG+高ROIC", "05_f01_peg_roic.html", build_f01_peg),
        ("困境反转与量价龙头雷达", "06_new_and_pv_radar.html", build_new_and_pv_radar),
        ("排雷与参考", "07_antifraud_hub.html", build_antifraud_hub),
    ]

    results = []
    for title, fname, builder in plan:
        obj_token = docs_map[title]["obj_token"]
        assert obj_token != UNTOUCHED_OBJ, f"SAFETY STOP: attempted write to 赛道分类!"
        html_str = builder(master, yf_spot)
        hpath = os.path.join(OUT_DIR, fname)
        with open(hpath, "w", encoding="utf-8") as f:
            f.write(html_str)
        cmd = ["/opt/homebrew/bin/python3.13", UPLOADER, obj_token, hpath]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        ok = r.returncode == 0
        tail = (r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "") or r.stderr.strip()[-180:]
        print(f"[{'OK' if ok else 'FAIL'}] {title} ({obj_token}) | chars={len(html_str)} | {tail}")
        results.append({"title": title, "obj_token": obj_token, "ok": ok, "tail": tail})
        if not ok:
            print("  STDERR:", r.stderr[-400:])

    with open("/tmp/pick_feishu_publish_results_20261221.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    n_ok = sum(1 for x in results if x["ok"])
    print(f"\nSUMMARY: {n_ok}/{len(results)} uploaded cleanly.")
    if n_ok != len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
