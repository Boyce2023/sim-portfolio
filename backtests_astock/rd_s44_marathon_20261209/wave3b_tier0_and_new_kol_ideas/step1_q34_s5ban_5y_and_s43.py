#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_q34_s5ban_5y_and_s43.py — Q3.4: 5Y s_5ban <2.2T guardrail & 2025-2026 S4.3+W1 merge without 2026.07 lock."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w3b_lib as w3  # noqa: E402


def compute_switch_col(df: pd.DataFrame, mask: pd.Series, lo_dt: str = "2021-01-01", start_on: bool = False) -> pd.Series:
    """Strictly causal SZ switch updated on settled trades within `mask` from `lo_dt`."""
    tdf = df.sort_values(["buy_date", "amt_yi_sig", "code6"], ascending=[True, False, True], kind="mergesort")
    hist: list[tuple[str, float, int]] = []
    out = pd.Series(False, index=df.index)
    for idx, r in tdf.iterrows():
        if str(r["buy_date"]) < lo_dt:
            continue
        bdt = str(r["buy_date"])[:10]
        settled = [x for x in sorted(hist, key=lambda x: x[0]) if x[0] < bdt]
        sub_m = settled[-3:]
        if len(sub_m) < 2:
            on = start_on
        else:
            reg_c = sum(x[2] for x in sub_m)
            l2 = sub_m[-2:]
            loss2 = all(x[1] < 0 for x in l2)
            loss3 = len(sub_m) == 3 and sum(1 for x in sub_m if x[1] > 0) <= 1 and float(np.mean([x[1] for x in sub_m])) < 0
            on = not (reg_c >= 2 or loss2 or loss3)
        if bool(mask.loc[idx]):
            out.loc[idx] = bool(on)
            if bool(r["is_settled"]):
                hist.append((str(r["exit_date"])[:10], float(r["net_ret"]), int(r["reg_any_flag"])))
    return out


def to_5y_cands(df_sub: pd.DataFrame) -> pd.DataFrame:
    if df_sub.empty:
        return pd.DataFrame()
    out = pd.DataFrame({
        "buy_date": df_sub["buy_date"].astype(str).str[:10],
        "buy_hhmm": 925,
        "exit_date": df_sub["exit_date"].astype(str).str[:10],
        "exit_hhmm": df_sub["exit_hhmm"].astype(int),
        "code6": df_sub["code6"].astype(str).str.zfill(6),
        "name": df_sub["name"].astype(str),
        "sid": "s_5ban",
        "score": df_sub["sig_streak"].astype(float),
        "tie_amt_bps": df_sub["amt_yi_sig"].astype(float),
        "is_untrig": False,
        "net_ret_030": df_sub["net_ret"].astype(float),
        "net_ret_080": df_sub["net_ret_080"].astype(float),
        "mtm_030": [json.loads(x) for x in df_sub["mtm_pairs_json"]],
        "mtm_080": [json.loads(x) for x in df_sub["mtm_pairs_080_json"]],
    })
    return out


def to_s43_records(df_sub: pd.DataFrame, fee_mode: str) -> pd.DataFrame:
    if df_sub.empty:
        return pd.DataFrame()
    ret_c = "net_ret" if fee_mode == "030" else "net_ret_080"
    mtm_c = "mtm_pairs_json" if fee_mode == "030" else "mtm_pairs_080_json"
    return pd.DataFrame({
        "buy_date": df_sub["buy_date"].astype(str).str[:10],
        "buy_hhmm": 925,
        "exit_date": df_sub["exit_date"].astype(str).str[:10],
        "exit_hhmm": df_sub["exit_hhmm"].astype(int),
        "code6": df_sub["code6"].astype(str).str.zfill(6),
        "name": df_sub["name"].astype(str),
        "strategy": "s_5ban", "sid": "s_5ban", "tier": "s_5ban",
        "score": df_sub["sig_streak"].astype(float),
        "net_ret": df_sub[ret_c].astype(float),
        "is_untrig": False,
        "mtm_pairs_json": df_sub[mtm_c],
        "prio": 0.1,
        "t0_date": df_sub["signal_date"].astype(str).str[:10],
        "legs_json": None,
        "tie_amt_bps": df_sub["amt_yi_sig"].astype(float),
        "exit_reason": df_sub["exit_reason"].astype(str),
        "dt_deferred": False, "open_pct": df_sub["entry_gap_pct"].astype(float),
        "is_open_mtm": False, "leg_details": None, "leg": "s_5ban",
        "v11_branch": "s_5ban", "is_b2_multiday": False, "d1_is_zt": False,
        "space_10d100_t1": df_sub["space_10d100_t1"].fillna(100.0).astype(float),
        "space_30d200_t1": df_sub["space_30d200_t1"].fillna(200.0).astype(float),
        "reg_risk_10d": df_sub["reg_risk_10d"].fillna(0).astype(int),
        "reg_letter_10d": df_sub["reg_letter_10d"].fillna(0).astype(int),
        "halt_10d": df_sub["halt_10d"].fillna(0).astype(int),
        "zdjk_active": df_sub["zdjk_active"].fillna(False).astype(bool),
        "zdjk_json_same_dt": df_sub["zdjk_json_same_dt"].fillna(False).astype(bool),
        "sig_date": df_sub["signal_date"].astype(str).str[:10],
        "mkt_ice_3d_max": 0,
    })


def run_q34() -> None:
    t0 = time.time()
    df5 = pd.read_parquet(w3.W2C_DIR / "_cache/s5ban_5y_enriched.parquet")
    hs_map, _, _ = w3.hdc.load_hs300_nav()
    cal_5y = sorted([d for d in hs_map.keys() if "2021-01-04" <= d <= "2026-12-03"])

    m_sz = (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0)
    m_a34 = (df5["space_10d100_t1"].fillna(100.0) > 0.0) & (df5["space_30d200_t1"].fillna(200.0) > 15.0)
    m_yz_cnt = df5["yizi_cnt_5b"] <= 2
    m_yz_run = df5["yizi_max_run_5b"] <= 2
    base_clean = m_sz & m_a34 & m_yz_cnt
    base_run = m_sz & m_a34 & m_yz_run

    df5["sw_5y_rawsz"] = compute_switch_col(df5, df5["mkt"] == "SZ", "2021-01-01", False)
    df5["sw_5y_filt22"] = compute_switch_col(df5, base_clean & (df5["mkt_t"] < 2.2), "2021-01-01", False)
    df5["sw_5y_filt22_starton"] = compute_switch_col(df5, base_clean & (df5["mkt_t"] < 2.2), "2021-01-01", True)
    df5["sw_5y_filt_raw"] = compute_switch_col(df5, base_clean, "2021-01-01", False)
    df5["sw_2y_filt22"] = compute_switch_col(df5, base_clean & (df5["mkt_t"] < 2.2), "2025-01-01", False)
    df5["sw_2y_rawsz"] = compute_switch_col(df5, df5["mkt"] == "SZ", "2025-01-01", False)
    df5["sw_26_rawsz"] = compute_switch_col(df5, df5["mkt"] == "SZ", "2026-01-01", False)

    turn_gates = [
        ("NoCap", pd.Series(True, index=df5.index)),
        ("Lt18T", df5["mkt_t"] < 1.8),
        ("Lt20T", df5["mkt_t"] < 2.0),
        ("Lt22T", df5["mkt_t"] < 2.2),
        ("Lt25T", df5["mkt_t"] < 2.5),
        ("Ma60_Lt100", df5["ma60_ratio"].fillna(1.0) < 1.0),
        ("Ma60_Lt110", df5["ma60_ratio"].fillna(1.0) < 1.1),
        ("Ma60_Lt120", df5["ma60_ratio"].fillna(1.0) < 1.2),
    ]
    sw_modes = [
        ("NoSw", pd.Series(True, index=df5.index)),
        ("Sw5Y_RawSZ", df5["sw_5y_rawsz"]),
        ("Sw5Y_Filt22", df5["sw_5y_filt22"]),
        ("Sw5Y_StartOn", df5["sw_5y_filt22_starton"]),
    ]

    wins_5y = [
        ("21_24", "2021-01-04", "2024-12-31"),
        ("2025", "2025-01-02", "2025-12-31"),
        ("26H1_01_06", "2026-01-01", "2026-06-30"),
        ("26H2_07_12", "2026-07-01", "2026-12-03"),
        ("26_01_09", "2026-01-01", "2026-09-30"),
        ("26_1015p", "2026-10-15", "2026-12-03"),
        ("ALL_5Y", "2021-01-04", "2026-12-03"),
    ]
    rows_5y = []
    for ytag, ymask in [("YzCnt2", base_clean), ("YzRun2", base_run)]:
        for tnm, tmask in turn_gates:
            for snm, smask in sw_modes:
                if ytag == "YzRun2" and tnm not in ("NoCap", "Lt22T"):
                    continue
                if snm != "NoSw" and tnm not in ("NoCap", "Lt20T", "Lt22T", "Lt25T"):
                    continue
                sub = df5[ymask & tmask & smask].copy()
                r30, r80 = w3.w2c.run_single_slot_5y(to_5y_cands(sub), cal_5y, hs_map, use_cb=False)
                rows_5y.extend(w3.w2c.eval_5y_periods(r30, r80, f"{ytag}_{tnm}_{snm}", windows=wins_5y))
    pd.DataFrame(rows_5y).to_csv(w3.OUT_DIR / "q34_s5ban_5y_standalone.csv", index=False)

    # Part B: 2025-2026 S4.3+W1 merge WITHOUT 2026-07-01 lock
    bundle = w3.w2c.load_s43_base_bundle()
    b30_9, b80_9, p_9 = bundle["w1_9"]
    p_t0 = {**p_9, "s_5ban": 0.1, "s_duli_20cm": 0.2}
    dd20 = bundle["enr"]["df_d20"][bundle["enr"]["df_d20"]["l6b_switch_on"]].copy()
    d20_30 = w3.h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", bundle["dm"], "2026-07-01", "2026-12-03", False)
    d20_80 = w3.h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", bundle["dm"], "2026-07-01", "2026-12-03", True)
    d20_30 = d20_30[~w3.h7.build_filter_mask(d20_30, w3.w2c.W1_RULES, True)].copy()
    d20_80 = d20_80[~w3.h7.build_filter_mask(d20_80, w3.w2c.W1_RULES, True)].copy()

    rows_s43 = []
    for sc_nm, add_d20 in [("w1_9_p5b", False), ("w1_t0_nolock", True)]:
        rk_b = w3.s2b.make_custom_rank_key(p_t0 if add_d20 else p_9, "s4_default", None)
        base30 = pd.concat([b30_9, d20_30], ignore_index=True) if add_d20 else b30_9
        base80 = pd.concat([b80_9, d20_80], ignore_index=True) if add_d20 else b80_9
        r0_30, r0_80 = w3.s2b.run_9strat_slot_sim(bundle["assets"], base30, base80, rk_b, "2025-01-02", "2026-12-03")
        rows_s43.append(w3.eval_s43_curve_ext(r0_30, r0_80, sc_nm, "00_BASE_NO5B"))

    # Also exact w1_t0 with Jul+ lock reference
    wt30, wt80, pt0 = bundle["w1_t0"]
    rt30, rt80 = w3.s2b.run_9strat_slot_sim(bundle["assets"], wt30, wt80, w3.s2b.make_custom_rank_key(pt0, "s4_default", None), "2025-01-02", "2026-12-03")
    rows_s43.append(w3.eval_s43_curve_ext(rt30, rt80, "w1_t0_ref", "00_W1T0_JUL_LOCK_ORIG"))

    s43_specs = [
        ("01_NoSw_Raw", base_clean),
        ("02_NoSw_Lt18T", base_clean & (df5["mkt_t"] < 1.8)),
        ("03_NoSw_Lt20T", base_clean & (df5["mkt_t"] < 2.0)),
        ("04_NoSw_Lt22T", base_clean & (df5["mkt_t"] < 2.2)),
        ("05_NoSw_Lt25T", base_clean & (df5["mkt_t"] < 2.5)),
        ("06_NoSw_Ma60Lt110", base_clean & (df5["ma60_ratio"].fillna(1.0) < 1.1)),
        ("07_NoSw_Ma60Lt120", base_clean & (df5["ma60_ratio"].fillna(1.0) < 1.2)),
        ("08_Sw5YRaw_Lt22T", base_clean & (df5["mkt_t"] < 2.2) & df5["sw_5y_rawsz"]),
        ("09_Sw5YFilt22_Lt22T", base_clean & (df5["mkt_t"] < 2.2) & df5["sw_5y_filt22"]),
        ("10_Sw2YFilt22_Lt22T", base_clean & (df5["mkt_t"] < 2.2) & df5["sw_2y_filt22"]),
        ("11_Sw26Raw_Lt22T", base_clean & (df5["mkt_t"] < 2.2) & df5["sw_26_rawsz"]),
        ("12_Sw26Raw_Lt22T_YzRun2", base_run & (df5["mkt_t"] < 2.2) & df5["sw_26_rawsz"]),
        ("13_Sw2YFilt22_NoCap", base_clean & df5["sw_2y_filt22"]),
    ]
    for sc_nm, add_d20 in [("w1_9_p5b", False), ("w1_t0_nolock", True)]:
        base30 = pd.concat([b30_9, d20_30], ignore_index=True) if add_d20 else b30_9
        base80 = pd.concat([b80_9, d20_80], ignore_index=True) if add_d20 else b80_9
        rk_m = w3.s2b.make_custom_rank_key(p_t0, "s4_default", None)
        for snm, sm in s43_specs:
            sub = df5[sm & (df5["buy_date"] >= "2025-01-02") & (df5["buy_date"] <= "2026-12-03")].copy()
            s5_30 = to_s43_records(sub, "030")
            s5_80 = to_s43_records(sub, "080")
            d30 = pd.concat([base30, s5_30], ignore_index=True) if not s5_30.empty else base30
            d80 = pd.concat([base80, s5_80], ignore_index=True) if not s5_80.empty else base80
            d30 = d30[~w3.h7.build_filter_mask(d30, w3.w2c.W1_RULES, True)].copy()
            d80 = d80[~w3.h7.build_filter_mask(d80, w3.w2c.W1_RULES, True)].copy()
            r30, r80 = w3.s2b.run_9strat_slot_sim(bundle["assets"], d30, d80, rk_m, "2025-01-02", "2026-12-03")
            n_5b = int((r80["tdf"]["sid"] == "s_5ban").sum()) if not r80["tdf"].empty else 0
            rows_s43.append(w3.eval_s43_curve_ext(r30, r80, sc_nm, snm, {"n_5b": n_5b}))
    pd.DataFrame(rows_s43).to_csv(w3.OUT_DIR / "q34_s5ban_s43_nolock.csv", index=False)
    print(f"[Q3.4 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    run_q34()
