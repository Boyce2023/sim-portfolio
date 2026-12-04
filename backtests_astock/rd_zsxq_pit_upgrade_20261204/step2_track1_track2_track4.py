#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_track1_track2_track4.py — Evaluate Track 1 (Vetoes), Track 2 (60d Burst vs Crowding), Track 4 (Limit-Up Upgrade)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_pit_upgrade_20261204")
sys.path.insert(0, str(OUT_DIR))
from _eval_lib import build_daily_index, load_csi300_series, batch_simulate, select_single_slot, eval_dual_epochs


def split_stats(df: pd.DataFrame, ret_col: str = "ret_030") -> dict[str, Any]:
    res = {}
    for ep, lo, hi in [("DEV_2025", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]:
        sub = df[(df["dt"] >= lo) & (df["dt"] <= hi)]
        if sub.empty:
            res[ep] = {"n": 0, "days": 0, "ew_pct": None, "raw_pct": None, "wr_pct": None, "ex3_pct": None}
            continue
        ew = sub.groupby("dt")[ret_col].mean().to_numpy(float)
        raw = sub[ret_col].dropna().to_numpy(float)
        sr = np.sort(ew)
        ex3 = sr[:-3] if len(sr) > 5 else (sr[:-1] if len(sr) > 2 else sr)
        res[ep] = {
            "n": int(len(raw)), "days": int(len(ew)),
            "ew_pct": round(float(ew.mean() * 100.0), 2),
            "raw_pct": round(float(raw.mean() * 100.0), 2),
            "wr_pct": round(float((raw > 0).mean() * 100.0), 2),
            "ex3_pct": round(float(ex3.mean() * 100.0), 2) if len(ex3) else None,
        }
    return res


def run_track1(df: pd.DataFrame, idx_map: dict[str, Any]) -> dict[str, Any]:
    print("=== Running Track 1: Risk/Fake-Theme/Spiral-Break Vetoes ===")
    hyg = (~df["is_st"]) & (df["listed_days"] > 5) & (~df["is_yizi_open"]) & (df["open"] > 0) & (df["dt"] >= "2025-02-13")
    pools = {
        "10cm_1to2": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 1),
        "10cm_2to3": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 2),
        "10cm_3to4": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 3),
        "20cm_1to2": hyg & df["is_20cm"] & (df["prev_streak"] == 1),
        "20cm_deepopen": hyg & df["is_20cm"] & (df["prev_streak"] == 1) & (df["open_ret"] >= -0.10) & (df["open_ret"] <= -0.03),
        "zsxq_burst_all": hyg & (df["burst60_pos"] >= 3.0) & (df["open_ret"] >= -0.02) & (df["open_ret"] <= 0.05),
    }

    flag_risk = df["cnt_risk"] > 0
    flag_fake = (df["burst60_pos"] >= 3.0) & (df["cnt_bull"] > 0) & (df["prev_ret_1d"] <= 0.0) & (df["prev_amt_ratio_20d"] < 1.1) & (df["open_ret"] < 0.01)
    flag_spiral_brk = (
        ((df["prev_ret_5d"] >= 0.15) | (df["prev_ret_10d"] >= 0.25))
        & ((df["cnt_pos"] + df["cnt_policy"]) > 0)
        & (
            ((df["prev_amt_ratio_20d"] >= 1.4) & ((df["prev_ret_1d"] < 0.0) | (df["prev_intraday_ret"] < -0.02)))
            | (df["prev_lhb_lasa_buy_pct"].fillna(0.0) >= 18.0)
            | (df["sw2_prev_F_spiral_break_alert"].fillna(0.0) >= 1.0)
        )
    )
    vetoes = {"risk_debunk": flag_risk, "fake_theme": flag_fake, "spiral_break": flag_spiral_brk}

    out = {}
    for pname, pmask in pools.items():
        sub_c = df.loc[pmask, ["dt", "c6", "prev_stk_amt_mkt_bps", "amt_20d_mean"]].copy()
        sub_c["risk_debunk"] = flag_risk.loc[pmask].to_numpy()
        sub_c["fake_theme"] = flag_fake.loc[pmask].to_numpy()
        sub_c["spiral_break"] = flag_spiral_brk.loc[pmask].to_numpy()
        sim1 = batch_simulate(sub_c, idx_map, mode="t1_close")
        sim2 = batch_simulate(sub_c, idx_map, mode="t2_close")
        p_out = {"t1_all": split_stats(sim1), "t2_all": split_stats(sim2), "vetoes": {}}
        for vname in vetoes:
            if vname == "fake_theme" and pname != "zsxq_burst_all":
                continue
            f1, u1 = sim1[sim1[vname]], sim1[~sim1[vname]]
            f2, u2 = sim2[sim2[vname]], sim2[~sim2[vname]]
            p_out["vetoes"][vname] = {
                "t1_flagged": split_stats(f1), "t1_unflagged": split_stats(u1),
                "t2_flagged": split_stats(f2), "t2_unflagged": split_stats(u2),
            }
        out[pname] = p_out
        rd = p_out["vetoes"]["risk_debunk"]
        print(f"  [{pname}] risk_debunk T+1 DEV: flag={rd['t1_flagged']['DEV_2025']} vs clean={rd['t1_unflagged']['DEV_2025']} | OOS: flag={rd['t1_flagged']['OOS_2026']} vs clean={rd['t1_unflagged']['OOS_2026']}")
    return out


def run_track2(df: pd.DataFrame, idx_map: dict[str, Any], cal_dates: list[str], c300_ret: np.ndarray) -> dict[str, Any]:
    print("=== Running Track 2: 60d-Burst New-Catalyst + Real-Money vs Repeater Crowding ===")
    hyg = (~df["is_st"]) & (df["listed_days"] > 5) & (~df["is_yizi_open"]) & (df["open"] > 0) & (df["dt"] >= "2025-02-13") & (df["prev_amt_20d_mean"].fillna(0.0) >= 0.5)
    mild_open = (df["open_ret"] >= -0.02) & (df["open_ret"] <= 0.05)

    # Daily cross-sectional 90th percentile of share_pos_3d (for crowding comparison without volume-drift bias)
    q90_3d = df.loc[hyg & (df["share_pos_3d"] > 0)].groupby("dt")["share_pos_3d"].transform(lambda s: s.quantile(0.90))
    df["_q90_3d"] = np.nan
    df.loc[q90_3d.index, "_q90_3d"] = q90_3d
    df["_q90_3d"] = df.groupby("dt")["_q90_3d"].transform("max").fillna(1e9)

    variants = {
        "early_burst_raw": hyg & mild_open & (df["days_since_last_pos"] >= 30) & (df["burst60_pos"] >= 3.0) & (df["prev_ret_3d"].fillna(0.0) < 0.15) & (df["cnt_risk"] == 0),
        "early_burst_money": hyg & mild_open & (df["days_since_last_pos"] >= 30) & (df["burst60_pos"] >= 3.0) & (df["prev_ret_3d"].fillna(0.0) < 0.15) & (df["prev_amt_ratio_20d"].fillna(0.0) >= 1.2) & (df["prev_ret_1d"].fillna(0.0) > 0.0) & (df["cnt_risk"] == 0),
        "early_wburst_money": hyg & mild_open & (df["days_since_last_pos"] >= 30) & (df["wburst60_pos"] >= 3.0) & (df["prev_ret_3d"].fillna(0.0) < 0.15) & (df["prev_amt_ratio_20d"].fillna(0.0) >= 1.2) & (df["prev_ret_1d"].fillna(0.0) > 0.0) & (df["cnt_risk"] == 0),
        "crowd_surge_all": hyg & (df["share_pos_3d"] >= df["_q90_3d"]) & (df["prev_ret_5d"].fillna(0.0) >= 0.15),
        "crowd_repeater_dump": hyg & (df["share_pos_3d"] >= df["_q90_3d"]) & (df["burst60_pos"] < 2.5) & (df["prev_ret_5d"].fillna(0.0) >= 0.15) & ((df["prev_intraday_ret"].fillna(0.0) < 0.0) | (df["prev_lhb_lasa_buy_pct"].fillna(0.0) >= 15.0)),
    }

    def fast_base_day_mean(mask: pd.Series, off: int, fee: float = 0.0030) -> pd.Series:
        # Vectorized causal base pool mean with is_dt_exact deferral
        sub = df[["dt", "c6", "adj_open", "adj_c", "is_dt_exact", "is_yizi_dt"]].copy()
        g = sub.groupby("c6", sort=False)
        exit_ac = g["adj_c"].shift(-off)
        exit_dt_flag = g["is_dt_exact"].shift(-off).eq(True)
        next_op = g["adj_open"].shift(-(off + 1))
        next_ac = g["adj_c"].shift(-(off + 1))
        exit_px = np.where(exit_dt_flag & (next_op > 0), next_op, exit_ac)
        ret = (exit_px / sub["adj_open"]) * (1.0 - fee) - 1.0
        sub["_ret"] = ret
        return sub.loc[mask & sub["_ret"].notna()].groupby("dt")["_ret"].mean()

    out = {}
    for brd_name, brd_mask in [("10cm", ~df["is_20cm"]), ("20cm", df["is_20cm"])]:
        out[brd_name] = {}
        for h_mode, off in [("t1_close", 1), ("t3_close", 3), ("t5_close", 5)]:
            base_day_mean = fast_base_day_mean(hyg & mild_open & brd_mask, off, 0.0030)
            out[brd_name][h_mode] = {}
            for vname, vmask in variants.items():
                m = vmask & brd_mask
                vc = df.loc[m, ["dt", "c6", "burst60_pos", "prev_stk_amt_mkt_bps"]].copy()
                vsim = batch_simulate(vc, idx_map, mode=h_mode)
                if vsim.empty:
                    out[brd_name][h_mode][vname] = {"empty": True}
                    continue
                vslot30 = select_single_slot(vsim, "burst60_pos", "prev_stk_amt_mkt_bps")
                ev30 = eval_dual_epochs(vsim, vslot30, base_day_mean, cal_dates, c300_ret, "ret_030", "mtm_030")
                ev80 = eval_dual_epochs(vsim, vslot30, base_day_mean, cal_dates, c300_ret, "ret_080", "mtm_080")
                out[brd_name][h_mode][vname] = {"fee_30bps": ev30, "fee_80bps": ev80}
                d25, o26 = ev30["daily_ew"]["DEV_2025"], ev30["daily_ew"]["OOS_2026"]
                print(f"  [T2 {brd_name} {h_mode} {vname}] DEV25 ew={d25['mean_pct']}% (sel={d25['sel_alpha_pp']}pp, n={d25['n_signals']}) | OOS26 ew={o26['mean_pct']}% (sel={o26['sel_alpha_pp']}pp, n={o26['n_signals']})")
    df.drop(columns=["_q90_3d"], inplace=True)
    return out


def run_track4(df: pd.DataFrame, idx_map: dict[str, Any], cal_dates: list[str], c300_ret: np.ndarray) -> dict[str, Any]:
    print("=== Running Track 4: Limit-Up Pool Money-First + Text-Confirmation Upgrade ===")
    hyg = (~df["is_st"]) & (df["listed_days"] > 5) & (~df["is_yizi_open"]) & (df["open"] > 0) & (df["dt"] >= "2025-02-13") & (~df["is_20cm"])
    out = {}
    for s_name, prev_s in [("1to2", 1), ("2to3", 2), ("3to4", 3)]:
        raw_mask = hyg & (df["prev_streak"] == prev_s)
        raw_df = df.loc[raw_mask, ["dt", "c6", "prev_stk_amt_mkt_bps", "prev_seal_ratio", "prev_amt_ratio_20d", "open_ret",
                                    "cnt_pos", "cnt_order", "cnt_price", "cnt_report", "cnt_risk", "burst60_pos", "wburst60_pos"]].copy()
        out[s_name] = {}
        for mode in ("t1_close", "zt_chain_t1"):
            raw_sim = batch_simulate(raw_df, idx_map, mode=mode)
            raw_day_mean = raw_sim.groupby("dt")["ret_030"].mean()
            sub_masks = {
                "raw_all": np.ones(len(raw_sim), dtype=bool),
                "with_zsxq_pos": raw_sim["cnt_pos"].to_numpy() > 0,
                "without_zsxq_pos": raw_sim["cnt_pos"].to_numpy() == 0,
                "with_burst60_ge2": (raw_sim["burst60_pos"].to_numpy() >= 2.0) & (raw_sim["cnt_risk"].to_numpy() == 0),
                "ch_order": raw_sim["cnt_order"].to_numpy() > 0,
                "ch_price": raw_sim["cnt_price"].to_numpy() > 0,
                "ch_report": raw_sim["cnt_report"].to_numpy() > 0,
                "money_only": (raw_sim["prev_amt_ratio_20d"].fillna(0).to_numpy() >= 1.2) & (raw_sim["open_ret"].to_numpy() >= 0.0) & (raw_sim["open_ret"].to_numpy() <= 0.06),
                "money_plus_zsxq": (raw_sim["prev_amt_ratio_20d"].fillna(0).to_numpy() >= 1.2) & (raw_sim["open_ret"].to_numpy() >= 0.0) & (raw_sim["open_ret"].to_numpy() <= 0.06) & (raw_sim["cnt_pos"].to_numpy() > 0) & (raw_sim["cnt_risk"].to_numpy() == 0),
            }
            out[s_name][mode] = {}
            for kname, kmask in sub_masks.items():
                sub_s = raw_sim.loc[kmask].copy()
                if sub_s.empty:
                    out[s_name][mode][kname] = {"empty": True}
                    continue
                sort_c = "burst60_pos" if "burst" in kname or "zsxq" in kname else "prev_stk_amt_mkt_bps"
                slot_s = select_single_slot(sub_s, sort_c, "prev_stk_amt_mkt_bps")
                ev30 = eval_dual_epochs(sub_s, slot_s, raw_day_mean, cal_dates, c300_ret, "ret_030", "mtm_030")
                ev80 = eval_dual_epochs(sub_s, slot_s, raw_day_mean, cal_dates, c300_ret, "ret_080", "mtm_080")
                out[s_name][mode][kname] = {"fee_30bps": ev30, "fee_80bps": ev80}
                d25, o26 = ev30["daily_ew"]["DEV_2025"], ev30["daily_ew"]["OOS_2026"]
                s25, s26 = ev30["slot"]["DEV_2025"], ev30["slot"]["OOS_2026"]
                print(f"  [T4 {s_name} {mode} {kname}] DEV25 ew={d25['mean_pct']}% (sel={d25['sel_alpha_pp']}pp, n={d25['n_signals']}) slot={s25['mean_pct']}% | OOS26 ew={o26['mean_pct']}% (sel={o26['sel_alpha_pp']}pp, n={o26['n_signals']}) slot={s26['mean_pct']}%")
    return out


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "_cache/pit_panel_2025_2026.parquet")
    cal_dates = sorted(df.loc[df["dt"] >= "2025-02-13", "dt"].unique().tolist())
    c300_ret = load_csi300_series(cal_dates)
    idx_map = build_daily_index(df)
    res = {
        "track1": run_track1(df, idx_map),
        "track2": run_track2(df, idx_map, cal_dates, c300_ret),
        "track4": run_track4(df, idx_map, cal_dates, c300_ret),
    }
    (OUT_DIR / "_cache/tracks_1_2_4_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved tracks_1_2_4_results.json")


if __name__ == "__main__":
    main()
