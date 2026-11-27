#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""P0-2: Clean Shenwan 2021 Level-1/2/3 PIT Industry Classification Table."""
import json
import os
import sys
import time
import pandas as pd

assert "yfinance" not in sys.modules, "D12 violation"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SRC_DIR = f"{ROOT}/sim-portfolio/backtest/2026-10-08-sector"
PATCH_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches"
OUT_PQ = f"{PATCH_DIR}/sw_2021_pit_clean.parquet"
AUDIT_JSON = f"{PATCH_DIR}/p0_2_sw2021_audit.json"
os.makedirs(PATCH_DIR, exist_ok=True)

LEADERS_16 = [
    "300308", "300394", "300502", "300570", "002428", "603678", "300408", "688183",
    "002463", "002938", "603186", "688146", "603629", "002929", "300750", "601012",
]


def main():
    t0 = time.time()
    sw_code = pd.read_excel(f"{SRC_DIR}/sw_code.xls", dtype=str)
    sw_code["industry_code"] = sw_code["行业代码"].astype(str).str.strip()
    sw_code = sw_code.drop_duplicates("industry_code")
    code_map = sw_code.set_index("industry_code")[["一级行业名称", "二级行业名称", "三级行业名称"]].to_dict("index")

    sw_stk = pd.read_excel(f"{SRC_DIR}/sw_stock.xls", dtype=str)
    sw_stk["code"] = sw_stk["股票代码"].astype(str).str.strip().str.zfill(6)
    sw_stk["industry_code"] = sw_stk["行业代码"].astype(str).str.strip()
    sw_stk["start_dt"] = pd.to_datetime(sw_stk["计入日期"], errors="raise").dt.normalize()
    sw_stk["update_date"] = pd.to_datetime(sw_stk["更新日期"], errors="coerce").dt.strftime("%Y-%m-%d")

    sw_stk = sw_stk.sort_values(["code", "start_dt", "update_date"]).drop_duplicates(
        subset=["code", "start_dt"], keep="last"
    ).reset_index(drop=True)

    # Compute non-overlapping end_date = next interval start_dt - 1 day; None for active interval
    next_start = sw_stk.groupby("code")["start_dt"].shift(-1)
    end_dt = next_start - pd.Timedelta(days=1)
    sw_stk["start_date"] = sw_stk["start_dt"].dt.strftime("%Y-%m-%d")
    sw_stk["end_date"] = end_dt.dt.strftime("%Y-%m-%d")
    sw_stk.loc[end_dt.isna(), "end_date"] = None

    sw_stk["sw1"] = sw_stk["industry_code"].map(lambda c: code_map[c]["一级行业名称"] if c in code_map and pd.notna(code_map[c]["一级行业名称"]) else None)
    sw_stk["sw2"] = sw_stk["industry_code"].map(lambda c: code_map[c]["二级行业名称"] if c in code_map and pd.notna(code_map[c]["二级行业名称"]) else None)
    sw_stk["sw3"] = sw_stk["industry_code"].map(lambda c: code_map[c]["三级行业名称"] if c in code_map and pd.notna(code_map[c]["三级行业名称"]) else None)
    sw_stk["is_sw2021"] = sw_stk["sw3"].notna()

    out = sw_stk[["code", "industry_code", "sw1", "sw2", "sw3", "start_date", "end_date", "is_sw2021", "update_date"]].copy()
    out.to_parquet(OUT_PQ, index=False, compression="snappy")

    # Verify zero interval overlap and 16/16 leader hits
    closed = out[out["end_date"].notna()]
    bad_intervals = int((closed["start_date"] > closed["end_date"]).sum())
    sw21_codes = set(out.loc[out["is_sw2021"], "code"].unique())
    hits_all = sorted(set(LEADERS_16) & set(out["code"].unique()))
    hits_sw21 = sorted(set(LEADERS_16) & sw21_codes)

    audit = {
        "output": OUT_PQ,
        "rows": int(len(out)),
        "unique_stocks": int(out["code"].nunique()),
        "sw2021_mapped_rows": int(out["is_sw2021"].sum()),
        "sw2021_mapped_stocks": int(len(sw21_codes)),
        "legacy_pre2021_rows": int((~out["is_sw2021"]).sum()),
        "active_rows": int(out["end_date"].isna().sum()),
        "bad_intervals": bad_intervals,
        "start_date_min": str(out["start_date"].min()),
        "start_date_max": str(out["start_date"].max()),
        "leaders_hit_all": f"{len(hits_all)}/16",
        "leaders_hit_sw2021": f"{len(hits_sw21)}/16",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[P0-2 DONE] rows={len(out):,}, stocks={out['code'].nunique()}, sw21_stocks={len(sw21_codes)}, leaders={len(hits_sw21)}/16, bad_intervals={bad_intervals}")


if __name__ == "__main__":
    main()
