#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_build_deliverables.py — Assemble s5_26h2_addons.json from verified step1-3 outputs."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent


def _clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    recs = []
    for row in df.to_dict("records"):
        cleaned = {}
        for k, v in row.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                cleaned[k] = None
            else:
                cleaned[k] = v
        recs.append(cleaned)
    return recs


def main() -> None:
    pur = pd.read_csv(OUT_DIR / "s5_subaccount_purify.csv")
    add = pd.read_csv(OUT_DIR / "addons_scan_summary.csv")
    ov = pd.read_csv(OUT_DIR / "addons_overlap_summary.csv")
    wk20 = pd.read_csv(OUT_DIR / "wide_k1_20rules_audit.csv")
    wk_cf = pd.read_csv(OUT_DIR / "wide_k1_counterfactual_joint.csv")
    abn_t = pd.read_parquet(OUT_DIR / "abn12_purify_trades.parquet")
    pa_t = pd.read_parquet(OUT_DIR / "proto_a_candidates.parquet")

    retire_df = wk20[wk20["verdict"] != "KEEP"]
    keep_df = wk20[wk20["verdict"] == "KEEP"]

    payload = {
        "schema": "s5_26h2_transient_addons_v1",
        "as_of_date": "2026-12-11",
        "live_abn12_check": "2026-12-14 (603232 格尔软件 limit-down -13.48% net 80bps)",
        "cost_model": "80bps_roundtrip_strict_pit_zero_yfinance_zero_financials",
        "part1_abn12_purification": {
            "conclusion": "KILL S3only (ds_zt 3..5); PURIFY s_abn12 strictly to S4_Pure (ds_zt 1..2, open [-3.5%, +3.5%])",
            "why_overheat_filters_fail": "100% (6/6) of 26H2 S3only trades have consec_rt35>=3 and cum_rt>=148.8%; overheat filters leave 0-2 trades in 26H2",
            "kill_switch": "1) 连续2笔触发次日跌停或亏超-8% 2) 近5笔净均益<0%或滚动10笔胜率<55% 3) 全市场日成交连续5日<1.3T",
            "metrics": _clean_records(pur[pur["variant"].isin(["S4_Pure_b35", "S4_Pure_b35_YelK1", "S3only_b35", "S3_Pure_b35_YelK1", "S3only_noConsec35ge3", "S3only_cumRT_lt120"])]),
            "s3only_26h2_trades": _clean_records(abn_t[(abn_t["buy_date"] >= "2026-07-01") & abn_t["ds_zt"].between(3, 5) & abn_t["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9)][["buy_date", "exit_date", "code6", "name", "ds_zt", "consec_rt35", "cum_rt_since_zt", "t1_mkt_t", "net_ret_080"]]),
        },
        "part1_existing_subaccounts": {
            "metrics": _clean_records(pur[pur["variant"].isin(["s_duli_4b", "s_5ban_SZ_Lt22T", "s_duli_20cm_L6bON", "Core30_MA5_Prod"])]),
            "regime_verdicts": {
                "s_duli_4b": "KEEP_TRANSIENT_SUBACCOUNT (active >=2026-10-15, sweet spot 1.3-1.7T; 26H2_1015 5/5 +15.29% avg 1.8591x; kill if >=2.0T or 2x-8% loss; 4/5 overlap S4.5 eod so keep separate slot)",
                "s_5ban": "KEEP_IN_S45_TIER0 (26H2 SZ_Lt22T 16/17 WR 94.1% +11.73% 3.3807x; <1.3T 7.7% WR & >=2.2T H1 0.53x -> hard停机 <1.3T 或 >=2.2T)",
                "s_duli_20cm": "KEEP_IN_S45_TIER0_L6B (26H2 L6bON 38 trades 55.3% WR 1.7536x; >=1.7T 35 trades 1.7767x vs 1.3-1.7T -3.04%; L6b causal switch mandatory)",
                "Core30_MA5": "WATCH_ONLY_NO_LIVE (26H2 full 0.9123x, >=1.7T 0.8198x, Idle_26H2 0.9427x; only 26H2_1015 1.5117x; evaluate through 2027-01-10)",
            },
        },
        "part2_26h2_addon_scan": {
            "verdicts": {
                "ProtoA_Surge18_NonYZ": "ADOPT_AS_26H2_INDEPENDENT_SUBACCOUNT (26H2 n=14 WR 71.4% DEW +7.24% 1-slot 1.6569x st3=1.1914x, 7.7% ov s_3to4, 0% ov S4.5 picked; plateau 1.5..2.2 positive; STRICT 2026H2 transient, failed 21-24/2025; kill if t1_mkt_t<1.5T or rolling 5 avg<-1% or 2 consec -8% losses)",
                "ProtoB_20cmCap10B": "KILL (26H2 0.2288x..0.5901x, DEW -3.05%..-4.95%; 20cm capacity without LHB_1d_inst & Table2 fails)",
                "ProtoC_BreadthPolicy": "KILL (all 3 breadth tiers & policy pulse negative in 26H2: 0.4810x..0.9683x)",
                "ProtoD_2to3Tail1430": "KILL_NOISE (21-24 0.0738x, 25 0.2571x, 26H1 0.6754x; 26H2 st3=0.9109x<1.0x, plateau >=1400 falls to 0.8806x, Idle_26H2 0.9571x)",
            },
            "summary_metrics": _clean_records(add),
            "overlap_metrics": _clean_records(ov),
            "proto_a_pa1_26h2_trades": _clean_records(pa_t[(pa_t["buy_date"] >= "2026-07-01") & (pa_t["mr_amt_surge_20d"] >= 1.8) & (~pa_t["sig_yizi"])][["buy_date", "exit_date", "code6", "name", "mr_amt_surge_20d", "open_ret", "t1_mkt_t", "main_idle_0925", "net_ret_080"]]),
        },
        "part3_wide_k1_retirement": {
            "retire_count": int(len(retire_df)),
            "keep_count": int(len(keep_df)),
            "immediate_retire_ids": retire_df["id"].tolist(),
            "keep_ids": keep_df["id"].tolist(),
            "rules_audit": _clean_records(wk20),
            "counterfactual_joint": _clean_records(wk_cf),
        },
    }
    (OUT_DIR / "s5_26h2_addons.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[step4 DONE] wrote s5_26h2_addons.json")


if __name__ == "__main__":
    main()
