#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
compute_orig_baselines.py — Read-only benchmark extraction of original (with banned financials)
and stripped zero-fin crippled baselines on exact 2021-01-01 .. 2026-12-02 splits:
  IS (2021-01-01..2023-12-31), VAL (2024-01-01..2025-06-30), VAL_EX924, VAULT (2025-07-01..2026-12-02).
Outputs separate locked JSONs:
  - _cache/ref_baselines_is_val.json (only <= 2025-06-30)
  - _cache/ref_baselines_vault.json (locked until Round 10)
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

LIB_DIR = Path(__file__).resolve().parent
V33_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_e2_e3_swing_fusion_20261203")
sys.path.insert(0, str(V33_DIR))

import _data_hub as dh  # noqa: E402
import _fusion_engine as fe  # noqa: E402


def _metrics_from_res(res: dict[str, Any], cal_df: pd.DataFrame, s_dt: str, e_dt: str) -> dict[str, Any]:
    m = fe.compute_7metrics(res, s_dt, e_dt)
    csub = cal_df[(cal_df["date"] >= s_dt) & (cal_df["date"] <= e_dt)]
    n_days = max(1, len(csub))
    c_before = cal_df[cal_df["date"] < s_dt]
    c3_base = float(c_before["csi300_c"].iloc[-1]) if not c_before.empty else float(csub["csi300_c"].iloc[0])
    c3_mult = float(csub["csi300_c"].iloc[-1] / max(c3_base, 1e-9)) if not csub.empty else 1.0
    mult = float(m["mult"])
    daily_bps = (np.log(max(mult, 1e-6)) / n_days) * 10000.0
    m["csi300_mult"] = round(c3_mult, 4)
    m["excess_csi300_pct"] = round((mult - c3_mult) * 100.0, 2)
    m["daily_bps"] = round(float(daily_bps), 2)
    return m


def _filter_q_ex924(q: dict[int, list[dict]], dates: np.ndarray) -> dict[int, list[dict]]:
    out = {}
    for ti, lst in q.items():
        ds = str(dates[ti])
        if "2024-09-24" <= ds <= "2024-10-10":
            continue
        out[ti] = lst
    return out


def main() -> None:
    hub = dh.build_or_load_px_hub("2026-12-02", use_cache=True)
    with open(dh.CACHE_DIR / "v33_signals.pkl", "rb") as f:
        v3_data = pickle.load(f)
    v3_sigs, v3_tags = v3_data["sigs"], v3_data["v3_tags"]
    e3_df = pd.read_parquet(dh.CACHE_DIR / "e3_scored_pool.parquet")
    e2_df = pd.read_parquet(dh.CACHE_DIR / "e2_scored_pool.parquet")
    cal_df = pd.read_parquet(LIB_DIR / "track_e3_coev/_cache/market_cal.parquet")
    end_d = str(hub["dates"][-1])

    specs = [
        ("E3_ORIG_EOD", "E3", e3_df, "he_r2_score_orig", 82.0, "tie_h1", "EOD"),
        ("E3_CRIPPLED_EOD", "E3", e3_df, "he_r2_score_zf", 82.0, "tie_h1", "EOD"),
        ("E3_ORIG_T1O", "E3", e3_df, "he_r2_score_orig", 82.0, "tie_h1", "OPEN"),
        ("E3_CRIPPLED_T1O", "E3", e3_df, "he_r2_score_zf", 82.0, "tie_h1", "OPEN"),
        ("E2_ORIG_EOD", "E2", e2_df, "sc_orig", 82.0, "amt_t_yi", "EOD"),
        ("E2_CRIPPLED_EOD", "E2", e2_df, "sc_purezf", 82.0, "amt_t_yi", "EOD"),
        ("E2_ORIG_T1O", "E2", e2_df, "sc_orig", 82.0, "amt_t_yi", "OPEN"),
        ("E2_CRIPPLED_T1O", "E2", e2_df, "sc_purezf", 82.0, "amt_t_yi", "OPEN"),
    ]

    iv_out: dict[str, Any] = {}
    vt_out: dict[str, Any] = {}

    for lbl, fam, df_s, sc_c, thr, tie_c, bm in specs:
        q = fe.build_swing_queues(df_s, hub, fam, sc_c, thr, tie_c, buy_mode=bm, max_gap_t1o=None)
        q_ex = _filter_q_ex924(q, hub["dates"])
        kw = {"e3_q": q} if fam == "E3" else {"e2_q": q}
        kw_ex = {"e3_q": q_ex} if fam == "E3" else {"e2_q": q_ex}
        iv_bps: dict[str, Any] = {}
        vt_bps: dict[str, Any] = {}
        for bps in (30, 50, 120):
            r_all = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, start_date="2021-01-04", end_date=end_d, rt_bps=bps, arch="SWING_ONLY", prio_order=(fam,), **kw)
            r_ex = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, start_date="2024-01-01", end_date="2025-06-30", rt_bps=bps, arch="SWING_ONLY", prio_order=(fam,), **kw_ex)
            iv_bps[f"{bps}bps"] = {
                "IS": _metrics_from_res(r_all, cal_df, "2021-01-04", "2023-12-31"),
                "VAL": _metrics_from_res(r_all, cal_df, "2024-01-01", "2025-06-30"),
                "VAL_EX924": _metrics_from_res(r_ex, cal_df, "2024-01-01", "2025-06-30"),
            }
            vt_bps[f"{bps}bps"] = {
                "FULL_21_26": _metrics_from_res(r_all, cal_df, "2021-01-04", end_d),
                "VAULT": _metrics_from_res(r_all, cal_df, "2025-07-01", end_d),
                "Y2026": _metrics_from_res(r_all, cal_df, "2026-01-01", end_d),
            }
        iv_out[lbl] = iv_bps
        vt_out[lbl] = vt_bps
        print(f"[Ref {lbl}] IS@30={iv_bps['30bps']['IS']['mult']:.2f}x VAL_ex924={iv_bps['30bps']['VAL_EX924']['mult']:.2f}x | VLT@30={vt_bps['30bps']['VAULT']['mult']:.2f}x FULL={vt_bps['30bps']['FULL_21_26']['mult']:.2f}x")

    # V3.3 Mode B reference (for Round 10 overlap & fusion check)
    r_v3 = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, start_date="2021-01-04", end_date=end_d, v3_mode="PURE_TIME_NO_SL", rt_bps=30, arch="BASELINE")
    vt_out["V33_MODE_B_30bps"] = {
        "FULL_21_26": _metrics_from_res(r_v3, cal_df, "2021-01-04", end_d),
        "IS": _metrics_from_res(r_v3, cal_df, "2021-01-04", "2023-12-31"),
        "VAL": _metrics_from_res(r_v3, cal_df, "2024-01-01", "2025-06-30"),
        "VAULT": _metrics_from_res(r_v3, cal_df, "2025-07-01", end_d),
        "held_dates": [str(hub["dates"][i + int(np.searchsorted(hub["dates"], "2021-01-04"))]) for i, hf in enumerate(r_v3["held_frac"]) if hf > 0.5],
        "v3_trades": r_v3["trades"][["strat", "signal_date", "entry_date", "exit_date", "ticker", "ret_pct"]].to_dict("records"),
    }

    cache_p = LIB_DIR / "_cache"
    cache_p.mkdir(parents=True, exist_ok=True)
    (cache_p / "ref_baselines_is_val.json").write_text(json.dumps(iv_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (cache_p / "ref_baselines_vault.json").write_text(json.dumps(vt_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Ref] Saved ref_baselines_is_val.json & ref_baselines_vault.json")


if __name__ == "__main__":
    main()
