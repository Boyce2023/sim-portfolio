#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Case study: 000030 vs 603370/603667 & 5Y historical 'sector surges, fringe dumps' scan."""
from __future__ import annotations
import json, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/rd_authenticity_5y_20261214/mechanism"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
KPL_JL = SIM / "data/kpl_plates_5y_2021_2026_complete.jsonl"

def main() -> None:
    kb = json.load(open(SIM / "data/stock_subsector_kb.json"))["stocks"]
    # 1. Exact comparison of 000030 vs 603370 vs 603667 from KB
    case_comp = {}
    for c6 in ("000030", "603370", "603667"):
        v = kb.get(c6, {})
        case_comp[c6] = {
            "name": v.get("name"), "sw2": v.get("sw2"), "mcap_yi": v.get("mcap_yi"),
            "market_core_tier": v.get("market_core_tier"), "tape_verdict": v.get("tape_verdict"),
            "rob_ex_corr_5m": v.get("rob_ex_corr_5m"), "rob_ex_corr_1m": v.get("rob_ex_corr_1m"),
            "rob_max_20d_corr": v.get("rob_max_20d_corr"),
            "rob_top15_ex_pct": v.get("rob_top15_ex_pct"), "rob_top15_true_zt": v.get("rob_top15_true_zt"),
            "revenue_stage": v.get("revenue_stage"), "zsxq_2026_rob_hits": v.get("zsxq_2026_rob_hits"),
        }
    # 2. Scan 5Y KPL plates: on days where a KPL plate has >= 5 limit-ups ("sector big surge day"),
    # compare stocks with high prior KPL tenure (old core, >=3 prior hits in 180d) vs first-time/fringe (0 prior hits)
    # on their next-day (T+1) open->close or T+1 return!
    kpl_rows = []
    with open(KPL_JL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            dt = str(obj["date"])[:10]
            for pl in obj.get("plates", []):
                pname = str(pl.get("plate", ""))
                stks = pl.get("stocks", [])
                if not pname or pname == "其他":
                    continue
                for s in stks:
                    c6 = str(s[0]).zfill(6)
                    kpl_rows.append((dt, pname, c6, len(stks)))
    kdf = pd.DataFrame(kpl_rows, columns=["dt", "plate", "c6", "plate_sz"])
    kdf = kdf.sort_values(["c6", "plate", "dt"]).drop_duplicates(["dt", "plate", "c6"])
    # Strict PIT prior appearances in same plate in past 180 calendar days
    kdf["dt_ts"] = pd.to_datetime(kdf["dt"])
    prior_cnt = np.zeros(len(kdf), dtype=np.int32)
    for (_, _), idx in kdf.groupby(["c6", "plate"], sort=False).groups.items():
        arr = kdf.loc[idx, "dt_ts"].to_numpy()
        for j in range(len(arr)):
            lo = arr[j] - np.timedelta64(180, "D")
            # strictly before arr[j]
            cnt = 0
            for k in range(j - 1, -1, -1):
                if arr[k] >= lo:
                    cnt += 1
                else:
                    break
            prior_cnt[idx[j]] = cnt
    kdf["prior_180d_hits"] = prior_cnt

    # Load next-day return from SFC for all KPL surge-day stocks
    surge = kdf[kdf["plate_sz"] >= 5].copy()
    codes = sorted(surge["c6"].unique())
    sfc = pq.read_table(SFC_PQ, columns=["date", "code6", "open", "close", "pre_close", "ret", "open_ret", "intraday_ret", "is_zt", "is_yizi", "float_mv_yi"],
                        filters=[("code6", "in", codes)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"])
    sfc["next_dt"] = sfc.groupby("code6")["date"].shift(-1)
    sfc["next_open_ret"] = sfc.groupby("code6")["open_ret"].shift(-1)
    sfc["next_ret"] = sfc.groupby("code6")["ret"].shift(-1)
    sfc["next_intraday"] = sfc.groupby("code6")["intraday_ret"].shift(-1)
    sfc["next_is_yizi"] = sfc.groupby("code6")["is_yizi"].shift(-1)
    sfc["next2_ret"] = sfc.groupby("code6")["ret"].shift(-2)
    m = surge.merge(sfc[["date", "code6", "float_mv_yi", "next_dt", "next_open_ret", "next_ret", "next_intraday", "next_is_yizi", "next2_ret"]],
                    left_on=["dt", "c6"], right_on=["date", "code6"], how="inner")
    # Buyable next day (not yizi, open_ret > -0.095)
    mb = m[(m["next_is_yizi"] == 0) & m["next_intraday"].notna()].copy()
    # Define "fringe dump" = next_intraday <= -0.05 (open->close dump >=5%) or next_ret <= -0.05
    mb["is_dump_5pct"] = mb["next_intraday"] <= -0.05
    mb["is_core_old"] = mb["prior_180d_hits"] >= 2
    mb["is_first_tag"] = mb["prior_180d_hits"] == 0
    mb["yr_grp"] = np.where(mb["dt"] < "2025-01-01", "2021_2024", "2025_2026")
    stats = {}
    for yg in ("ALL", "2021_2024", "2025_2026"):
        sub = mb if yg == "ALL" else mb[mb["yr_grp"] == yg]
        for label, mask in [("first_tag_0", sub["prior_180d_hits"] == 0), ("repeat_1", sub["prior_180d_hits"] == 1), ("old_core_ge2", sub["prior_180d_hits"] >= 2)]:
            g = sub[mask]
            # Equal weight by date (D15)
            d_g = g.groupby("dt").agg(
                open_ret=("next_open_ret", "mean"), intra=("next_intraday", "mean"),
                ret=("next_ret", "mean"), dump5=("is_dump_5pct", "mean"),
            )
            stats[f"{yg}__{label}"] = {
                "n_obs": int(len(g)), "n_days": int(len(d_g)),
                "ew_open_pct": round(float(d_g["open_ret"].mean() * 100), 2),
                "ew_intra_pct": round(float(d_g["intra"].mean() * 100), 2),
                "ew_t1_ret_pct": round(float(d_g["ret"].mean() * 100), 2),
                "ew_dump5_rate_pct": round(float(d_g["dump5"].mean() * 100), 1),
            }
    res = {"case_000030_vs_core": case_comp, "surge_day_tenure_stats": stats,
           "total_surge_plate_days": int(surge[["dt", "plate"]].drop_duplicates().shape[0]),
           "total_first_tag_dumps": int((mb["is_first_tag"] & mb["is_dump_5pct"]).sum())}
    json.dump(res, open(OUT / "prep3_case_000030.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
