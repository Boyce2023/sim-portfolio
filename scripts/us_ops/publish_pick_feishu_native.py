#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publish all 8 US pick strategy docs under 选股总览 in A-share native 1600px Feishu Docx layout."""
from __future__ import annotations

import json
import os
import sys
import time

US_OPS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, US_OPS_DIR)
from feishu_pick_common import load_all_inputs
from pick_feishu_native_core import PROTECTED_TRACK_OBJS, count_blue_blocks, load_live_ssot_and_tax
from pick_feishu_native_pages1 import pub_antifraud, pub_multi_picks, pub_overview, pub_v4_doc
from pick_feishu_native_pages2 import pub_f01_peg, pub_new_and_pv, pub_s05a, pub_sector_sweet


def main() -> None:
    master, yf_spot, tmap = load_all_inputs()
    ssot, tax = load_live_ssot_and_tax()
    docs_map = tmap["docs"]

    plan = [
        ("选股总览", pub_overview),
        ("多策精选股", pub_multi_picks),
        ("V4 双层选股（主榜与发现雷达）", pub_v4_doc),
        ("高增高利+回购", pub_s05a),
        ("芯片/电网/支付", pub_sector_sweet),
        ("低PEG+高ROIC", pub_f01_peg),
        ("困境反转与量价龙头雷达", pub_new_and_pv),
        ("排雷与参考", pub_antifraud),
    ]

    only = set()
    if "--docs" in sys.argv:
        only = {x.strip() for x in sys.argv[sys.argv.index("--docs") + 1].split(",") if x.strip()}

    for title, fn in plan:
        if only and title not in only:
            continue
        obj = docs_map[title]["obj_token"]
        assert obj not in PROTECTED_TRACK_OBJS, f"SAFETY STOP: attempted write to 赛道分类 ({obj})"
        blue, cmts = count_blue_blocks(obj)
        if blue > 0 or cmts > 0:
            print(f"[DUAL_GUARD_SKIP] {title} ({obj}) blue={blue} cmts={cmts}")
            continue
        t0 = time.time()
        n_tbl = fn(obj, master, yf_spot, ssot, tax)
        print(f"[OK] {title} ({obj}) | tables={n_tbl} | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
