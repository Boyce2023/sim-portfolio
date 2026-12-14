#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""analyze_sell_relay.py — Direction 1 Full Anatomy & Contrast Hypothesis Test."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
CACHE_DIR = CUR / "_cache"

EPOCHS = [
    ("5Y", "2021-11-16", "2026-12-03"),
    ("21_24", "2021-11-16", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("26_OOS", "2026-01-01", "2026-12-03"),
]


def _agg_slice(sub: pd.DataFrame) -> dict[str, Any]:
    if sub.empty:
        return {"n": 0, "zt_pct": np.nan, "avg80": np.nan, "dew80": np.nan, "t1_ret": np.nan, "bm_ret": np.nan, "bm_t1": np.nan}
    r80 = sub["net_ret_080"].to_numpy(float)
    t1r = sub["t1_ret"].to_numpy(float)
    t1z = sub["t1_is_zt"].to_numpy(bool)
    dew = float(sub.groupby("dt")["net_ret_080"].mean().mean() * 100.0)
    return {
        "n": int(len(sub)),
        "zt_pct": round(float(np.mean(t1z) * 100.0), 1),
        "avg80": round(float(np.mean(r80) * 100.0), 2),
        "dew80": round(dew, 2),
        "t1_ret": round(float(np.nanmean(t1r) * 100.0), 2),
        "bm_ret": round(float(np.mean(r80 <= -0.05) * 100.0), 1),
        "bm_t1": round(float(np.nanmean(t1r <= -0.07) * 100.0), 1),
    }


def _eval_groups(df: pd.DataFrame, groups: list[tuple[str, pd.Series]], tag: str) -> pd.DataFrame:
    rows = []
    for gname, mask in groups:
        sub_g = df[mask.fillna(False)]
        row: dict[str, Any] = {"panel": tag, "group": gname}
        for ep, lo, hi in EPOCHS:
            m_ep = (sub_g["dt"] >= lo) & (sub_g["dt"] <= hi)
            st = _agg_slice(sub_g[m_ep])
            for k, v in st.items():
                row[f"{ep}_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def _contrast_groups_1to2(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    sc = df["nxt_score_raw"].fillna(-999.0)
    sc_nop = df["nxt_score_no_open"].fillna(-999.0)
    v_oh = df["nxt_veto_open_hi"].fillna(False).astype(bool)
    v_ol = df["nxt_veto_open_lo"].fillna(False).astype(bool)
    v_ow = df["nxt_veto_open_win"].fillna(False).astype(bool)
    v_fd = df["nxt_veto_fund"].fillna(False).astype(bool)
    p_nxt = df["nxt_passed_next"].fillna(False).astype(bool)
    in_w = (~v_ow) & (~v_fd)
    m1_ok = df["t1_open_ret"].between(-0.065, 0.025) & (df["s12_xq_pre_d2"] < 4) & (df["d2_seal_ratio"].isna() | (df["d2_seal_ratio"] < 0.25))
    return [
        ("ALL_SEALED", pd.Series(True, index=df.index)),
        ("A_passed_next(>=90&noVeto)", p_nxt),
        ("B_inWin_noFund_hiSc(>=90)", in_w & (sc >= 90)),
        ("C_inWin_noFund_midSc(70-89)", in_w & (sc >= 70) & (sc < 90)),
        ("D_inWin_noFund_loSc(<70)", in_w & (sc < 70)),
        ("E_openHi_only(noFund)", v_oh & (~v_fd)),
        ("E1_openHi_noFund_hiBase(>=85)", v_oh & (~v_fd) & (sc_nop >= 85)),
        ("E2_openHi_noFund_loBase(<85)", v_oh & (~v_fd) & (sc_nop < 85)),
        ("E3_openHi_yizi(buyable=0)", (~df["nxt_buyable_open_t1"].fillna(True)) & (~v_fd)),
        ("F_openLo_only(<-6.5%,noFund)", v_ol & (~v_fd)),
        ("G_veto_fund(real_defect)", v_fd),
        ("G1_xq_ge4", df["nxt_xq_cnt_next"].fillna(0) >= 4),
        ("G2_p3b_ge1", df["nxt_p3b_next"].fillna(0) >= 1),
        ("G3_tox_or_reg_or_a1a4", df["nxt_tox_90d"].fillna(False) | df["nxt_reg_10d"].fillna(False) | df["nxt_a1_a4"].fillna(False)),
        ("G4_sv_org_ge20", df["nxt_sv_org_60d"].fillna(0) >= 20),
        ("G5_psz_ge15", df["nxt_plate_sz_next"].fillna(0) >= 15),
        ("H_M1_active_exempt", m1_ok),
        ("H_not_M1", ~m1_ok),
    ]


def _groups_2to3(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    sc = df["nxt_score_raw"]
    v_oh = df["nxt_veto_open_hi"].fillna(False).astype(bool)
    v_ol = df["nxt_veto_open_lo"].fillna(False).astype(bool)
    v_ow = df["nxt_veto_open_win"].fillna(False).astype(bool)
    v_obc = df["nxt_veto_obc0"].fillna(False).astype(bool)
    v_fd = df["nxt_veto_fund"].fillna(False).astype(bool)
    p_nxt = df["nxt_passed_next"].fillna(False).astype(bool)
    return [
        ("ALL_SEALED", pd.Series(True, index=df.index)),
        ("A_passed_next(>=90&noVeto)", p_nxt),
        ("B_passed_S(>=102)", p_nxt & (sc >= 102)),
        ("C_noVeto_midSc(78-89)", (~v_ow) & (~v_obc) & (~v_fd) & (sc >= 78) & (sc < 90)),
        ("D_noVeto_loSc(<78)", (~v_ow) & (~v_obc) & (~v_fd) & (sc < 78)),
        ("E_openHi(>9.2%_or_yizi,noFund)", v_oh & (~v_fd)),
        ("F_openLo(<3.0%,noFund)", v_ol & (~v_fd)),
        ("G_obc0_only(noOpenVeto&noFund)", (~v_ow) & v_obc & (~v_fd)),
        ("H_veto_fund(real_defect)", v_fd),
        ("I_sc_raw>=90_any", sc >= 90),
        ("J_sc_raw<78_any", sc < 78),
    ]


def _groups_3to4(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    sc = df["nxt_score_raw"]
    v_oh = df["nxt_veto_open_hi"].fillna(False).astype(bool)
    v_ol = df["nxt_veto_open_lo"].fillna(False).astype(bool)
    v_ow = df["nxt_veto_open_win"].fillna(False).astype(bool)
    v_hr = df["nxt_veto_hr12"].fillna(False).astype(bool)
    v_fd = df["nxt_veto_fund"].fillna(False).astype(bool)
    p_nxt = df["nxt_passed_next"].fillna(False).astype(bool)
    return [
        ("ALL_SEALED", pd.Series(True, index=df.index)),
        ("A_passed_next(>=114&noVeto)", p_nxt),
        ("B_noVeto_midSc(104-113)", (~v_ow) & (~v_hr) & (~v_fd) & (sc >= 104) & (sc < 114)),
        ("C_noVeto_loSc(<104)", (~v_ow) & (~v_hr) & (~v_fd) & (sc < 104)),
        ("D_openHi(>7.5%_or_yizi,noFund)", v_oh & (~v_fd)),
        ("E_openLo(<2.0%,noFund)", v_ol & (~v_fd)),
        ("F_hr_lt12_only(noFund)", v_hr & (~v_fd)),
        ("G_veto_fund(real_defect)", v_fd),
        ("H_sc_raw>=114_any", sc >= 114),
        ("I_sc_raw<104_any", sc < 104),
    ]


def main() -> None:
    pkg = pickle.load(open(CACHE_DIR / "relay_master.pkl", "rb"))
    parts = []
    for st, df_raw, fn in [
        ("1to2->2to3", pkg["df12"], _contrast_groups_1to2),
        ("2to3->3to4", pkg["df23"], _groups_2to3),
        ("3to4->4to5", pkg["df34"], _groups_3to4),
    ]:
        s_all = df_raw[df_raw["t0_is_zt"]].copy()
        s_pk = s_all[s_all["is_picked"]].copy()
        parts.append(_eval_groups(s_all, fn(s_all), f"{st}_ALL_PASSED"))
        parts.append(_eval_groups(s_pk, fn(s_pk), f"{st}_PICKED"))
    res = pd.concat(parts, ignore_index=True)
    res.to_csv(CUR / "sell_relay_anatomy.csv", index=False)
    for pnl in res["panel"].unique():
        print(f"\n=== {pnl} ===")
        sub = res[res["panel"] == pnl][["group", "5Y_n", "5Y_zt_pct", "5Y_avg80", "5Y_dew80", "5Y_bm_ret", "21_24_n", "21_24_avg80", "2025_n", "2025_avg80", "26_OOS_n", "26_OOS_avg80"]]
        print(sub.to_string(index=False))


if __name__ == "__main__":
    main()
