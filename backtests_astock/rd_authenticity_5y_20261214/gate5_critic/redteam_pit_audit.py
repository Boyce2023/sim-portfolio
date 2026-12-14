#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""redteam_pit_audit.py — Independent red-team PIT audit of authenticity_pit_5y.parquet."""
from __future__ import annotations

import json, os, sqlite3, sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
AUTH_PQ = SIM / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"
OUT = Path(__file__).resolve().parent


def main() -> None:
    schema = pq.read_schema(AUTH_PQ)
    cols = schema.names
    print(f"[Schema] total_cols={len(cols)}")
    print("  cols:", cols)

    # 1. Zero financial valuation/profitability/growth metrics check
    fin_ban = ("pe", "pb", "ps", "roe", "roa", "margin", "profit", "net_inc", "fcf", "cashflow", "growth", "yoy", "eps", "ebitda", "valuation")
    flagged_fin = [c for c in cols if any(b in c.lower().split("_") for b in fin_ban)]
    print(f"[FinBanCheck] flagged={flagged_fin}")

    # 2. Delisted stock inclusion & primary key uniqueness
    df_pk = pd.read_parquet(AUTH_PQ, columns=["date", "code6", "kpl_primary_plate", "is_orthodox_union", "mainbiz_tier", "target_kpl_corr_rank_60d", "tape_corr_60d", "tape_main_up_sync_score", "hard_falsify_flag", "auth_tape_nonfin_score"])
    delist = pd.read_parquet(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet", columns=["ticker", "date"])
    delist["date"] = pd.to_datetime(delist["date"]).dt.strftime("%Y-%m-%d")
    delist_21 = set(delist[delist["date"] >= "2021-01-04"]["ticker"].astype(str).str[:6])
    auth_codes = set(df_pk["code6"].unique())
    delist_hit = delist_21 & auth_codes
    print(f"[DelistedCheck] delisted_since_2021={len(delist_21)}, in_auth={len(delist_hit)}, dup_pk={int(df_pk.duplicated(['date','code6']).sum())}")

    # 3. Timestamp precision check on Notices DB, Tox parquet, IR QA DB
    def _ts_audit(label: str, vals: list[str]) -> dict:
        s = pd.Series(vals, dtype=str).str.strip()
        no_time = int((s.str.len() < 19).sum())
        midn = int(s.str.slice(11, 19).eq("00:00:00").sum())
        le0925 = int((s.str.slice(11, 19) <= "09:25:00").sum())
        return {"label": label, "n": len(s), "len_lt_19": no_time, "exact_000000": midn, "le_0925_pct": round(le0925 / max(len(s), 1) * 100, 2)}

    ts_res = []
    con_n = sqlite3.connect(f"file:{SIM / 'data/cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    ts_res.append(_ts_audit("notices_db", [r[0] for r in con_n.execute("SELECT pub_datetime_cst FROM notices WHERE pub_datetime_cst >= '2021-01-01' LIMIT 50000")]))
    con_n.close()
    tx = pd.read_parquet(SIM / "data/pit_reg_tox_notices_5y_complete.parquet", columns=["pub_datetime_cst"])
    ts_res.append(_ts_audit("tox_pq", tx["pub_datetime_cst"].astype(str).tolist()))
    con_ir = sqlite3.connect(f"file:{SIM / 'backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db'}?mode=ro", uri=True)
    ts_res.append(_ts_audit("ir_qa_db", [r[0] for r in con_ir.execute("SELECT pub_datetime_cst FROM ir_qa WHERE fetch_status='DONE'")]))
    con_ir.close()
    for r in ts_res:
        print(f"[TimestampAudit] {r}")

    # 4. Spot-check 000030 vs 603370 vs 603667 on 2026-12-11
    spot = pd.read_parquet(AUTH_PQ, filters=[("date", "==", "2026-12-11"), ("code6", "in", ["000030", "603370", "603667"])])
    keep = ["date", "code6", "kpl_primary_plate", "sw_match_kpl", "mainbiz_match_kpl", "mainbiz_tier", "mainop_match_rev_pct",
            "rev_top1_sw2_60d", "rev_top1_kpl_60d", "target_kpl_corr_rank_20d", "target_kpl_corr_rank_60d",
            "kpl_ex_corr_60d", "sw2_ex_corr_60d", "tape_main_up_sync_score", "revealed_regime_shift", "is_orthodox_union", "hard_falsify_flag", "auth_tape_nonfin_score"]
    print("\n[SpotCheck 2026-12-11: 000030 vs 603370 vs 603667]")
    print(spot[[c for c in keep if c in spot.columns]].to_string(index=False))

    out_json = {"total_cols": len(cols), "cols": cols, "flagged_fin": flagged_fin,
                "delisted_since_2021": len(delist_21), "delisted_in_auth": len(delist_hit),
                "timestamp_audit": ts_res, "spot_20261211": spot[[c for c in keep if c in spot.columns]].to_dict("records")}
    (OUT / "redteam_pit_audit.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
