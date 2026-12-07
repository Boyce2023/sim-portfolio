#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step7a_build_upgraded_plate_jsonl.py — Build strict-PIT upgraded plate timeline:
  < 2025-02-14: 100% identical to original kpl_plates_2018_2026_merged.jsonl
  >= 2025-02-14: ZSXQ merged-family weighted main concept (with 20d dynamic burst switching) + KPL preservation for pure youzi stocks.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
from _three_way_theme_lib import ThreeWayThemeEngine, KPL_JL  # noqa: E402

OUT_DIR = DIR / "_cache"
OUT_DIR.mkdir(exist_ok=True)
OUT_JL = OUT_DIR / "kpl_plates_2018_2026_zsxq_upgraded_pit.jsonl"

# Map merged ZSXQ families to canonical pre-existing KPL Chinese names (zero cold-start Elo discontinuity)
FAM_TO_CANON_CN: dict[str, str] = {
    "FAM_OPTICAL_CONN": "光通信",
    "FAM_PCB_CCL": "PCB概念",
    "FAM_DC_POWER_COOL": "数据中心",
    "FAM_AI_COMPUTE": "算力",
    "FAM_SEMI_CHAIN": "芯片",
    "FAM_AI_APP": "人工智能",
    "FAM_HUAWEI_ECO": "华为概念",
    "FAM_XINCHUANG_DATA": "数字经济",
    "FAM_ROBOT": "机器人概念",
    "FAM_CONSUMER_ELEC": "消费电子",
    "FAM_BATTERY": "锂电池",
    "FAM_NEW_ENERGY": "光伏",
    "FAM_NUCLEAR_HYDRO": "核电",
    "FAM_AERO_SPACE": "军工",
    "FAM_BIOPHARMA": "医药",
    "FAM_TCM_PHARMA": "中药",
    "FAM_AUTO_SMART": "新能源汽车",
    "FAM_METALS": "有色金属",
    "FAM_CHEM_MAT": "化工",
    "FAM_TRAD_ENERGY": "石油石化",
    "FAM_CONSUME": "食品饮料",
    "FAM_FINANCE": "证券",
    "FAM_INFRA_RE": "基础建设",
    "FAM_LOGISTICS_EXP": "物流",
    "FAM_MACHINERY": "工业母机",
    "FAM_AGRI": "农业",
    "FAM_SOE_MA": "并购重组",
    "FAM_FRONTIER": "量子科技",
    "FAM_ENV": "环保",
}

CUTOFF = "2025-02-14"


def main():
    eng = ThreeWayThemeEngine()
    # Precompute sorted KPL dates for 20-trading-day lookback
    all_lines = [ln for ln in open(KPL_JL, encoding="utf-8") if ln.strip()]
    dates_all = [str(json.loads(ln).get("date", ""))[:10] for ln in all_lines]

    n_pre = n_post = 0
    stk_tot_post = stk_upgraded = stk_burst_sw = stk_kept_kpl = 0
    new_plate_ctr = Counter()

    with open(OUT_JL, "w", encoding="utf-8") as fout:
        for i, ln in enumerate(all_lines):
            d = json.loads(ln)
            dt = str(d.get("date", ""))[:10]
            if dt < CUTOFF:
                fout.write(ln if ln.endswith("\n") else ln + "\n")
                n_pre += 1
                continue
            n_post += 1
            p20_dt = dates_all[max(0, i - 20)]
            # Deduplicate stocks per day while preserving their best original KPL plate
            stk_orig_plate: dict[str, tuple[str, list]] = {}
            for p in d.get("plates", []):
                pn = str(p.get("plate", "") or "").strip()
                for s in p.get("stocks", []):
                    if not s:
                        continue
                    c6 = str(s[0]).strip()[:6].zfill(6)
                    if c6 not in stk_orig_plate:
                        stk_orig_plate[c6] = (pn, list(s))

            grouped: dict[str, list] = defaultdict(list)
            for c6, (orig_pn, s_rec) in stk_orig_plate.items():
                stk_tot_post += 1
                # Keep non-theme / ST / sub-new intact
                if orig_pn in ("ST板块", "ST摘帽", "次新股", "新股与次新股"):
                    grouped[orig_pn].append(s_rec)
                    stk_kept_kpl += 1
                    continue
                fc = eng._zsxq_fam_cnts(c6, dt)
                tot = sum(fc.values())
                chosen_pn = orig_pn
                if tot >= 3:
                    ranked = sorted(fc.items(), key=lambda x: -x[1])
                    top1_f, top1_c = ranked[0]
                    w1 = top1_c / tot
                    # Check 20-day dynamic burst switch
                    fc20 = eng._zsxq_fam_cnts(c6, p20_dt)
                    d20 = {f: fc[f] - fc20.get(f, 0) for f in fc if fc[f] - fc20.get(f, 0) > 0}
                    d20_tot = sum(d20.values())
                    burst_f = ""
                    if d20_tot >= 2:
                        bf, bc = max(d20.items(), key=lambda x: x[1])
                        if bc >= 2 and (bc / d20_tot) >= 0.45:
                            burst_f = bf
                    if burst_f and burst_f != top1_f and burst_f in FAM_TO_CANON_CN:
                        chosen_pn = FAM_TO_CANON_CN[burst_f]
                        stk_upgraded += 1
                        stk_burst_sw += 1
                    elif w1 >= 0.45 and top1_f in FAM_TO_CANON_CN:
                        chosen_pn = FAM_TO_CANON_CN[top1_f]
                        stk_upgraded += 1
                    else:
                        stk_kept_kpl += 1
                else:
                    stk_kept_kpl += 1

                if len(s_rec) >= 3:
                    s_rec = list(s_rec)
                    s_rec[2] = chosen_pn
                grouped[chosen_pn].append(s_rec)
                new_plate_ctr[chosen_pn] += 1

            new_plates = [{"plate": k, "stocks": v} for k, v in sorted(grouped.items(), key=lambda kv: -len(kv[1]))]
            out_obj = dict(d)
            out_obj["plates"] = new_plates
            fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")

    print(f"Built {OUT_JL.name}: pre_days={n_pre}, post_days={n_post}")
    print(f"Post stock-days={stk_tot_post}: upgraded={stk_upgraded} ({stk_upgraded/stk_tot_post*100:.1f}%, incl burst_switch={stk_burst_sw}), kept_KPL={stk_kept_kpl} ({stk_kept_kpl/stk_tot_post*100:.1f}%)")
    print("Top 15 upgraded plates (2025-02-14..2026-12-04):", new_plate_ctr.most_common(15))


if __name__ == "__main__":
    main()
