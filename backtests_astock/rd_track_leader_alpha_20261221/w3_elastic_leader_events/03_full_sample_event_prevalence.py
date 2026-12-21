#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 3a: Full-sample PIT event prevalence across all 15,177 wave-stock rows (2024-2026)."""
from __future__ import annotations
import json, re, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_data import NOTICES_DB, OUT_DIR, PREANN_PATH

PATTERNS = {
    "E1_turnaround_gov": re.compile(r"董事长|总经理|总裁|首席执行官|聘任|辞职|股权激励|员工持股|回购|重整|摘帽|撤销.*风险警示|管理层"),
    "E2_tam_customer": re.compile(r"定点|重大合同|中标|战略合作|合作协议|框架协议|扩产|投资建设|新产线|产能|设立.*子公司|量产|送样|大客户|订单|增资"),
    "E3_ma_control": re.compile(r"重大资产重组|发行股份购买|购买资产|收购|股权转让|控制权|控股股东变更|实控人变更|并购|资产注入|协议转让|要约收购"),
    "E4_profit_inflect": re.compile(r"扭亏|预增|大幅上升|业绩预告|业绩快报|预盈"),
    "E5_product_tech_price": re.compile(r"获批|临床|注册证|新药|审评|专利|提价|涨价|调价|新品|发布|认证|通过.*验收|授权许可|许可协议"),
    "E6_tape_abn": re.compile(r"股票交易异常波动|严重异常波动"),
}

def main():
    rdf = pd.read_parquet(OUT_DIR / "all_wave_stock_records.parquet")
    r24 = rdf[rdf["period"] == "2024_2026"].copy()
    r24["code6"] = r24["code6"].astype(str).str.zfill(6)
    r24["t0_dt"] = pd.to_datetime(r24["t0"])
    codes = set(r24["code6"].unique())

    # Load all 2023-10 to 2026-12 notices for these codes in one fast pass
    with sqlite3.connect(f"file:{NOTICES_DB}?mode=ro", uri=True) as con:
        rows = con.execute(
            "SELECT sec_code, trade_date_avail, title FROM notices "
            "WHERE trade_date_avail >= '2023-10-01' AND trade_date_avail <= '2026-12-21'"
        ).fetchall()

    # Map code -> list of (timestamp_days, bitmask)
    code_events: dict[str, list[tuple[int, int]]] = {}
    p_items = list(PATTERNS.items())
    for sc, dt_s, title in rows:
        if not sc or not dt_s or not title:
            continue
        c6 = str(sc).zfill(6)
        if c6 not in codes:
            continue
        mask = 0
        for idx, (_, rx) in enumerate(p_items):
            if rx.search(title):
                mask |= (1 << idx)
        if mask:
            try:
                d_int = int(pd.Timestamp(dt_s[:10]).value // 86400_000_000_000)
                code_events.setdefault(c6, []).append((d_int, mask))
            except Exception:
                pass

    # Load earnings preannouncements (ONLY net profit turnaround / growth!)
    ep = pd.read_parquet(PREANN_PATH)
    ep["c6"] = ep["SECURITY_CODE"].astype(str).str.zfill(6)
    ep = ep[ep["c6"].isin(codes) & (ep["NOTICE_DATE"].astype(str) >= "2023-10-01")].copy()
    ep_pos = ep[ep["PREDICT_TYPE"].isin(["扭亏", "预增", "略增", "续盈"]) | (ep["ADD_AMP_LOWER"].fillna(-999) >= 50)]
    ep_turn = ep[ep["PREDICT_TYPE"] == "扭亏"]
    ep_pos_map: dict[str, list[int]] = {}
    ep_turn_map: dict[str, list[int]] = {}
    for _, er in ep_pos.iterrows():
        try:
            d_int = int(pd.Timestamp(str(er["NOTICE_DATE"])[:10]).value // 86400_000_000_000)
            ep_pos_map.setdefault(er["c6"], []).append(d_int)
        except Exception:
            pass
    for _, er in ep_turn.iterrows():
        try:
            d_int = int(pd.Timestamp(str(er["NOTICE_DATE"])[:10]).value // 86400_000_000_000)
            ep_turn_map.setdefault(er["c6"], []).append(d_int)
        except Exception:
            pass

    # Match events in PIT window [t0 - 60d, t0 + 5d] (and [t0 - 90d, t0 + 5d] for governance turnaround)
    t0_days = (r24["t0_dt"].astype("int64") // 86400_000_000_000).values
    c6_arr = r24["code6"].values
    flags = {k: np.zeros(len(r24), dtype=np.int8) for k in PATTERNS}
    flags["E4_preann_pos"] = np.zeros(len(r24), dtype=np.int8)
    flags["E4_preann_turnaround"] = np.zeros(len(r24), dtype=np.int8)

    for i in range(len(r24)):
        c6 = c6_arr[i]
        d0 = t0_days[i]
        evs = code_events.get(c6)
        if evs:
            comb_60, comb_90, comb_launch = 0, 0, 0
            for ed, m in evs:
                diff = ed - d0
                if -90 <= diff <= 5:
                    comb_90 |= m
                if -60 <= diff <= 5:
                    comb_60 |= m
                if -5 <= diff <= 15:
                    comb_launch |= m
            for idx, (k, _) in enumerate(p_items):
                if k == "E1_turnaround_gov":
                    flags[k][i] = 1 if (comb_90 & (1 << idx)) else 0
                elif k == "E6_tape_abn":
                    flags[k][i] = 1 if (comb_launch & (1 << idx)) else 0
                else:
                    flags[k][i] = 1 if (comb_60 & (1 << idx)) else 0
        for ed in ep_pos_map.get(c6, ()):
            if -60 <= (ed - d0) <= 10:
                flags["E4_preann_pos"][i] = 1
                break
        for ed in ep_turn_map.get(c6, ()):
            if -90 <= (ed - d0) <= 10:
                flags["E4_preann_turnaround"][i] = 1
                break

    for k, arr in flags.items():
        r24[k] = arr
    # Composite archetypes
    r24["A1_distress_turnaround"] = ((r24["dd250_pct"] <= -25) & ((r24["E1_turnaround_gov"] == 1) | (r24["E4_preann_turnaround"] == 1))).astype(int)
    r24["A2_tam_jump"] = r24["E2_tam_customer"]
    r24["A3_ma_reorg"] = r24["E3_ma_control"]
    r24["A4_profit_jump"] = ((r24["E4_preann_pos"] == 1) | (r24["E4_profit_inflect"] == 1)).astype(int)
    r24["A5_product_tech_price"] = r24["E5_product_tech_price"]
    r24["A6_youzi_launch"] = ((r24["zt_in_launch5"] >= 1) | (r24["E6_tape_abn"] == 1)).astype(int)
    r24["any_fund_event"] = ((r24["A1_distress_turnaround"] == 1) | (r24["A2_tam_jump"] == 1) | (r24["A3_ma_reorg"] == 1) | (r24["A4_profit_jump"] == 1) | (r24["A5_product_tech_price"] == 1)).astype(int)
    r24["double_resonance"] = ((r24["any_fund_event"] == 1) & (r24["A6_youzi_launch"] == 1)).astype(int)

    cols_check = ["A1_distress_turnaround", "A2_tam_jump", "A3_ma_reorg", "A4_profit_jump", "E4_preann_turnaround", "A5_product_tech_price", "A6_youzi_launch", "any_fund_event", "double_resonance"]
    res = {"by_leader_type": {}, "by_group_new_leader": {}, "conditional_excess_pp": {}}
    for lt in ["新弹性龙头逆袭", "老龙头续强", "赛道普通同行"]:
        sub = r24[r24["leader_type"] == lt]
        res["by_leader_type"][lt] = {"n": int(len(sub)), **{c: round(float(sub[c].mean() * 100), 1) for c in cols_check}}
    for grp, gdf in r24[r24["leader_type"] == "新弹性龙头逆袭"].groupby("group"):
        res["by_group_new_leader"][grp] = {"n": int(len(gdf)), **{c: round(float(gdf[c].mean() * 100), 1) for c in cols_check}}
    for c in cols_check:
        s1, s0 = r24[r24[c] == 1], r24[r24[c] == 0]
        res["conditional_excess_pp"][c] = {
            "hit_n": int(len(s1)),
            "hit_top2_rate_pct": round(float(s1["role"].isin(["top1", "top2"]).mean() * 100), 1),
            "miss_top2_rate_pct": round(float(s0["role"].isin(["top1", "top2"]).mean() * 100), 1),
            "hit_new_leader_rate_pct": round(float((s1["leader_type"] == "新弹性龙头逆袭").mean() * 100), 1),
            "miss_new_leader_rate_pct": round(float((s0["leader_type"] == "新弹性龙头逆袭").mean() * 100), 1),
            "hit_mean_excess_pp": round(float(s1["excess_med_pp"].mean()), 2),
            "miss_mean_excess_pp": round(float(s0["excess_med_pp"].mean()), 2),
        }

    r24.to_parquet(OUT_DIR / "wave_stock_events_2024_2026.parquet", index=False)
    with open(OUT_DIR / "step3_event_prevalence.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
