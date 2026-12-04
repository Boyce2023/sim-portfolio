#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_bare_playbooks.py — Step 2 Bare-Pool Testing for Playbooks 1, 2, 3 on IS (21-23) & VAL (24)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _sim_eval_lib as sel  # noqa: E402
from _pit_data_lib import M5_PQ  # noqa: E402


def eval_mask(
    df: pd.DataFrame,
    mask: np.ndarray,
    daily_idx: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    name: str,
    sort_col: str = "prev_amt_20d_mean",
    horizons: tuple[str, ...] = ("t1_close", "simple2", "t3_close", "t5_close", "ma5_trail", "peak20_dd9_ma5"),
    entry_type: str = "open",
) -> list[dict[str, Any]]:
    sub = df[mask & (df["dt"] <= "2024-12-31")].copy()
    if sub.empty:
        return []
    cal_iv = [d for d in meta["cal_eval"] if d <= "2024-12-31"]
    csi_iv = meta["csi_r"][: len(cal_iv)]
    fee_ratio = (1.0 - 0.0080) / (1.0 - 0.0030)
    out = []
    for hm in horizons:
        res_l = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode=hm, fee=0.0030, entry_type=entry_type)
                 for c6, dt_s in zip(sub["c6"], sub["dt"])]
        sub["exit_date"] = [x["exit_date"] for x in res_l]
        sub["exit_hhmm"] = [x["exit_hhmm"] for x in res_l]
        sub["ret_030"] = [x["net_ret"] for x in res_l]
        sub["ret_080"] = (1.0 + sub["ret_030"].to_numpy(float)) * fee_ratio - 1.0
        sub["mtm_030"] = [x["mtm"] for x in res_l]
        slot_df = sel.select_single_slot(sub, sort_col=sort_col, buy_hhmm=(1500 if entry_type == "close" else 925))
        raw_ser = meta["raw_bench"][f"{hm}_030"]
        ev30 = sel.eval_dual_epochs(sub, slot_df, raw_ser, cal_iv, csi_iv, "ret_030", "mtm_030")
        ev80 = sel.eval_dual_epochs(sub, slot_df, meta["raw_bench"][f"{hm}_080"], cal_iv, csi_iv, "ret_080", "mtm_030")
        for ep in ("IS", "VAL"):
            d_ew = ev30["daily_ew"].get(ep, {})
            d_sl = ev30["slot"].get(ep, {})
            d_ew80 = ev80["daily_ew"].get(ep, {})
            d_sl80 = ev80["slot"].get(ep, {})
            out.append({
                "name": name, "horizon": hm, "entry": entry_type, "epoch": ep,
                "n_sig": d_ew.get("n_signals", 0), "n_days": d_ew.get("n", 0),
                "ew_030": d_ew.get("mean_pct"), "ew_080": d_ew80.get("mean_pct"),
                "ew_sel_pp": d_ew.get("sel_alpha_pp"), "ew_wr": d_ew.get("wr_pct"),
                "ew_ex3": d_ew.get("ex3_pct"), "ew_nav": d_ew.get("nav"),
                "n_slot": d_sl.get("n", 0), "sl_030": d_sl.get("mean_pct"), "sl_080": d_sl80.get("mean_pct"),
                "sl_sel_pp": d_sl.get("sel_alpha_pp"), "sl_wr": d_sl.get("wr_pct"),
                "sl_ex3": d_sl.get("ex3_pct"), "sl_nav": d_sl.get("nav"),
                "sl_csi_ex": d_sl.get("excess_pp"),
            })
    return out


def build_playbook_masks(df: pd.DataFrame) -> list[tuple[str, np.ndarray, str, str]]:
    """Build bare-pool masks (1-4 core rules) for Playbook 1, 2, 3. Returns (name, mask, sort_col, entry_type)."""
    hyg = df["hygiene_ok"].to_numpy(bool) & (df["kpl180_hit"].to_numpy() == 1)
    op = df["open_ret"].to_numpy(float)
    d10_st = df["d10_max_streak"].fillna(0).to_numpy(float)
    d10_op = df["d10_open_ret"].fillna(-1).to_numpy(float)
    d10_yz = df["d10_yizi_open"].fillna(0).to_numpy(float) == 1
    d10_r5 = df["d10_ret_5d"].fillna(0).to_numpy(float)
    pr1 = df["prev_ret"].fillna(0).to_numpy(float)
    pr5 = df["prev_ret_5d"].fillna(0).to_numpy(float)
    pr20 = df["prev_ret_20d"].fillna(0).to_numpy(float)
    p_zt = df["prev_is_zt"].fillna(False).to_numpy(bool)
    p_brk20 = df["prev_brk_20d_high"].fillna(False).to_numpy(bool)
    zt60 = df["prev_zt_cnt_60d"].fillna(0).to_numpy(float)
    zt120 = df["prev_zt_cnt_120d"].fillna(0).to_numpy(float)
    big120 = df["prev_big10_cnt_120d"].fillna(0).to_numpy(float)
    amt20 = df["prev_amt_20d_mean"].fillna(0).to_numpy(float)
    amp20 = df["prev_amp_20d"].fillna(0).to_numpy(float)
    rfm = df["prev_real_free_mcap_yi"].fillna(999).to_numpy(float)
    fcnt = df["prev_fund_cnt"].fillna(0).to_numpy(float)
    fhold = df["prev_fund_hold_pct_float"].fillna(0).to_numpy(float)
    lhb180 = df["lhb_inst_net_180d_yi"].fillna(0).to_numpy(float)
    lasa = df["prev_lhb_lasa_buy_pct"].fillna(0).to_numpy(float)
    cli_sz = df["cli_p_sz"].fillna(0).to_numpy(float)
    cli_rk = df["cli_p_rk"].fillna(99).to_numpy(float)
    cli_amrk = df["cli_amt20_rk"].fillna(999).to_numpy(float)
    d10_rk5 = df["d10_ret5_rk"].fillna(999).to_numpy(float)

    # Anti-exhaustion & mainline reflexivity (strictly PIT <= T-1, using sub_* if matched else sw2_*)
    ex10 = np.where(df["sub_ex_10d_prior"].notna(), df["sub_ex_10d_prior"], df["sw2_ex_10d_prior"]).astype(float)
    amts = np.where(df["sub_amt_surge_20d"].notna(), df["sub_amt_surge_20d"], df["sw2_amt_surge_20d"]).astype(float)
    anti_exh = ~((np.nan_to_num(ex10, nan=0.0) >= 0.10) & (np.nan_to_num(amts, nan=0.0) >= 2.0))
    quad = np.where(df["sub_quadrant"].notna(), df["sub_quadrant"], df["sw2_quadrant"])
    brk_al = np.where(df["sub_F_spiral_break_alert"].notna(), df["sub_F_spiral_break_alert"], df["sw2_F_spiral_break_alert"]).astype(float)
    t2_mon = np.where(df["sub_score_track2_money"].notna(), df["sub_score_track2_money"], df["sw2_score_track2_money"]).astype(float)
    main_ok = (pd.Series(quad).fillna("") != "Q3_EmptyNoise").to_numpy() & (np.nan_to_num(brk_al, nan=0.0) == 0)

    specs: list[tuple[str, np.ndarray, str, str]] = []
    # --- Playbook 1: 20cm Dragon #2 following 10cm leader (>=3B / >=4B) ---
    d10_str3 = (d10_st >= 3) & (d10_yz | (d10_op >= 0.02))
    d10_str4 = (d10_st >= 4) & (d10_yz | (d10_op >= 0.02))
    c20_mom = p_zt | (pr1 >= 0.08) | (pr5 >= 0.15) | (d10_rk5 <= 2)
    c20_nozt = (pr1 >= 0.07) & (~p_zt) | (p_brk20 & (pr5 >= 0.12))
    specs.append(("PB1_3B_Chase_2to12", hyg & d10_str3 & c20_mom & (op >= 0.02) & (op <= 0.12), "prev_ret_5d", "open"))
    specs.append(("PB1_4B_Chase_2to12", hyg & d10_str4 & c20_mom & (op >= 0.02) & (op <= 0.12), "prev_ret_5d", "open"))
    specs.append(("PB1_3B_Div_m2to45", hyg & d10_str3 & c20_mom & (op >= -0.02) & (op <= 0.045) & anti_exh, "prev_ret_5d", "open"))
    specs.append(("PB1_3B_NoZT_Div", hyg & d10_str3 & c20_nozt & (op >= -0.02) & (op <= 0.045) & anti_exh, "prev_ret_5d", "open"))
    specs.append(("PB1_3B_NoZT_Chase", hyg & d10_str3 & c20_nozt & (op >= 0.02) & (op <= 0.12) & anti_exh, "prev_ret_5d", "open"))

    # --- Playbook 2: 10cm board height (>=2B / >=3B) -> 20cm old monster catch-up ---
    d10_early = (d10_st >= 2) & (d10_op >= 0.0)
    old_mon = (zt60 >= 1) | (zt120 >= 2) | (big120 >= 3)
    not_cli = (pr5 <= 0.20) & (pr20 <= 0.45) & ((d10_r5 - pr5) >= 0.10)
    lasa_ok20 = lasa <= 20.0
    specs.append(("PB2_2B_OldMon_Div", hyg & d10_early & old_mon & not_cli & (op >= -0.02) & (op <= 0.045), "prev_zt_cnt_120d", "open"))
    specs.append(("PB2_3B_OldMon_Div", hyg & (d10_st >= 3) & old_mon & not_cli & (op >= -0.02) & (op <= 0.045), "prev_zt_cnt_120d", "open"))
    specs.append(("PB2_2B_OldMon_Ignite", hyg & d10_early & old_mon & not_cli & (pr1 >= 0.03) & (op >= -0.02) & (op <= 0.06) & lasa_ok20 & anti_exh, "prev_zt_cnt_120d", "open"))
    specs.append(("PB2_2B_OldMon_0to6", hyg & d10_early & old_mon & not_cli & (op >= 0.0) & (op <= 0.06) & anti_exh, "prev_zt_cnt_120d", "open"))

    # --- Playbook 3: High-breadth climax -> 20cm institutional bellwether ---
    cli6 = cli_sz >= 6
    cli8 = cli_sz >= 8
    inst_id = ((fcnt >= 10) | (fhold >= 3.0) | (lhb180 > 0.3)) & (lasa <= 16.0)
    liq_bell = (amt20 >= 3.0) & (cli_amrk <= 5) & (amp20 >= 0.035)
    liq_rfm = liq_bell & (rfm >= 30.0) & (rfm <= 300.0)
    specs.append(("PB3_Cli6_TopLiq_All", hyg & cli6 & (amt20 >= 3.0) & (cli_amrk <= 3) & (op >= -0.02) & (op <= 0.06), "prev_amt_20d_mean", "open"))
    specs.append(("PB3_Cli8_Inst_Div", hyg & cli8 & inst_id & liq_bell & main_ok & anti_exh & (op >= -0.02) & (op <= 0.045), "prev_amt_20d_mean", "open"))
    specs.append(("PB3_Cli6_InstRfm_Div", hyg & cli6 & inst_id & liq_rfm & main_ok & anti_exh & (op >= -0.02) & (op <= 0.045), "prev_amt_20d_mean", "open"))
    specs.append(("PB3_Cli6_Inst_Mom", hyg & cli6 & inst_id & liq_bell & (pr1 >= 0.03) & main_ok & anti_exh & (op >= -0.02) & (op <= 0.06), "prev_amt_20d_mean", "open"))
    specs.append(("PB3_Top1_Inst_Money", hyg & (cli_rk == 1) & (cli_sz >= 6) & inst_id & liq_bell & (np.nan_to_num(t2_mon, nan=0.0) >= 55) & anti_exh & (op >= -0.02) & (op <= 0.06), "prev_amt_20d_mean", "open"))
    return specs


def check_5m_coverage(df: pd.DataFrame, specs: list[tuple[str, np.ndarray, str, str]]) -> None:
    m5 = pd.read_parquet(M5_PQ, columns=["c6", "date"])
    m5_keys = set(zip(m5["date"].astype(str).str[:10], m5["c6"].astype(str)))
    print("\n=== 5m Intraday Coverage Check (Per-Year) ===", flush=True)
    for nm, m, _, _ in specs[:6]:
        sub = df[m][["dt", "c6"]].copy()
        sub["yr"] = sub["dt"].str[:4]
        sub["has5m"] = [((d, c) in m5_keys) for d, c in zip(sub["dt"], sub["c6"])]
        cov = sub.groupby("yr")["has5m"].agg(["count", "mean"]).to_dict("index")
        s_cov = " ".join(f"{y}:{int(v['count'])}({v['mean']*100:.0f}%)" for y, v in sorted(cov.items()))
        print(f"  {nm:24s} -> {s_cov}", flush=True)


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "panel20_full.parquet")
    with open(CACHE_DIR / "daily_idx20_full.pkl", "rb") as f:
        daily_idx = pickle.load(f)
    with open(CACHE_DIR / "meta_full.pkl", "rb") as f:
        meta = pickle.load(f)

    specs = build_playbook_masks(df)
    check_5m_coverage(df, specs)

    all_rows = []
    for nm, m, sc, et in specs:
        res = eval_mask(df, m, daily_idx, meta, nm, sort_col=sc, entry_type=et)
        all_rows.extend(res)

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT_DIR / "step2_bare_results.csv", index=False)
    print("\n=== Step 2 Bare Playbooks Summary (IS 21-23 & VAL 24, 30bps/80bps) ===", flush=True)
    for (nm, hm), g in res_df.groupby(["name", "horizon"], sort=False):
        r_is = g[g["epoch"] == "IS"].iloc[0] if (g["epoch"] == "IS").any() else None
        r_va = g[g["epoch"] == "VAL"].iloc[0] if (g["epoch"] == "VAL").any() else None
        if r_is is None:
            continue
        is_str = f"IS(d={r_is['n_days']:3d}/s={r_is['n_slot']:3d}): ew={r_is['ew_030'] or 0:+5.2f}%(80={r_is['ew_080'] or 0:+5.2f}%,sel={r_is['ew_sel_pp'] or 0:+5.2f}pp) sl={r_is['sl_030'] or 0:+5.2f}%(nav={r_is['sl_nav']:.2f})"
        va_str = f"VAL(d={r_va['n_days']:3d}/s={r_va['n_slot']:3d}): ew={r_va['ew_030'] or 0:+5.2f}%(80={r_va['ew_080'] or 0:+5.2f}%,sel={r_va['ew_sel_pp'] or 0:+5.2f}pp) sl={r_va['sl_030'] or 0:+5.2f}%(nav={r_va['sl_nav']:.2f})" if r_va is not None else ""
        print(f"  {nm:22s} {hm:14s} | {is_str} | {va_str}", flush=True)


if __name__ == "__main__":
    main()
