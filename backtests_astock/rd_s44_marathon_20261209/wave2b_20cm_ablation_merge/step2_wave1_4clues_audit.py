#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_wave1_4clues_audit.py — 5Y IS(21-25)->OOS(26) & S4.3 verification of Wave 1's 4 20cm clues."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import pickle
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

import _w2b_lib as w2b  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402


def _eval_5y_leg(leg: str, tag: str, df: pd.DataFrame, sc: np.ndarray, km: np.ndarray, pack: dict[str, Any]) -> dict[str, Any]:
    mask = km & (sc >= 70.0) & df["ret_use"].notna()
    sub = df.loc[mask].copy()
    cands = pd.DataFrame({
        "dt": sub["dt"], "exit_dt": sub["ed_use"], "hhmm": 925, "c6": sub["c6"],
        "name": sub["name"], "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
        "score": sc[mask], "tie_bps": sub["tie_bps"].fillna(0.0).astype(float),
        "buy_ao": sub["adj_open"].astype(float), "leg": leg,
    }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates(["dt", "c6"]) if not sub.empty else pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"])
    ev = w2b.calc_slot1_5y_metrics(cands, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"])
    row: dict[str, Any] = {"scope": f"5Y_{leg}", "scheme": tag}
    for ep in ("IS_21_25", "Y21_24", "Y2025", "OOS_2026", "LAST_2Y", "FULL_5Y"):
        for k, v in ev[ep].items():
            row[f"{ep}_{k}"] = v
    return row


def bucket_diagnostics_5y(pack: dict[str, Any]) -> pd.DataFrame:
    """Compute exact IS (21-25) vs OOS (26) conditional splits for all 4 Wave 1 clues across L4/L2/L1."""
    rows = []
    for leg, key in [("L4", "l4"), ("L2", "l2"), ("L1", "l1")]:
        df = pack[key].copy()
        if leg == "L4":
            km = (~(df["c1k_below"].fillna(False) & df["old_ov"].fillna(False))).to_numpy(bool)
        elif leg == "L1":
            km = (df["old_elig_a"] | df["old_elig_b"]).to_numpy(bool) & (~(df["c1k_below"].fillna(False) & df["old_ov"].fillna(False))).to_numpy(bool)
        else:
            km = np.ones(len(df), bool)
        sub = df[km & (df["old_score_uni"] >= 70.0) & df["ret_use"].notna()].copy()
        sub["r80"] = (1.0 + sub["ret_use"].astype(float)) / 0.997 * 0.992 - 1.0
        sub["is_first_ord"] = (sub["ord_trig_today"].fillna(False).astype(bool)) & (sub["ord_cnt_10d"].fillna(0) == 1)
        sub["is_rep_ord"] = (sub["ord_trig_today"].fillna(False).astype(bool)) & (sub["ord_cnt_10d"].fillna(0) >= 2)
        conds = [
            ("Clue1_sec_stk_ge4", sub["sec_max_stk"].fillna(0) >= 4),
            ("Clue1_sw2_stk_ge4", sub["sw2_max_stk"].fillna(0) >= 4),
            ("Clue1_kpl_stk_ge4", sub["kpl_max_stk"].fillna(0) >= 4),
            ("Clue2_pct250_lt25", sub["mkt_amt_pct_250d"].fillna(0.5) < 0.25),
            ("Clue2_ice3d_ge3", sub["mkt_ice_3d_max"].fillna(0) >= 3),
            ("Clue2_pct250_lt25_NO_ICE", (sub["mkt_amt_pct_250d"].fillna(0.5) < 0.25) & (sub["mkt_ice_3d_max"].fillna(0) < 3)),
            ("Clue3_t1_wave2_dt", sub["t1_wave2_dt"].fillna(0) == 1),
            ("Clue4_10d100_le0", sub["space_10d100_t1"].fillna(100) <= 0.0),
            ("Clue4_10d100_0_10", sub["space_10d100_t1"].fillna(100).gt(0.0) & sub["space_10d100_t1"].fillna(100).le(10.0)),
            ("Clue4_10d100_10_20", sub["space_10d100_t1"].fillna(100).gt(10.0) & sub["space_10d100_t1"].fillna(100).le(20.0)),
            ("Clue4_30d200_le15", sub["space_30d200_t1"].fillna(200) <= 15.0),
            ("Clue4_30d200_15_30", sub["space_30d200_t1"].fillna(200).gt(15.0) & sub["space_30d200_t1"].fillna(200).le(30.0)),
            ("Clue4_ord_trig_today", sub["ord_trig_today"].fillna(False).astype(bool)),
            ("Clue4_first_ord_only", sub["is_first_ord"]),
            ("Clue4_repeat_ord", sub["is_rep_ord"]),
        ]
        for ep, lo, hi in [("IS_21_25", "2021-01-04", "2025-12-31"), ("Y21_24", "2021-01-04", "2024-12-31"),
                           ("Y2025", "2025-01-01", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]:
            se = sub[(sub["dt"] >= lo) & (sub["dt"] <= hi)]
            for cnm, cm in conds:
                m_e = cm.loc[se.index].to_numpy(bool)
                g1, g0 = se.loc[m_e, "r80"].to_numpy(float), se.loc[~m_e, "r80"].to_numpy(float)
                rows.append({
                    "leg": leg, "epoch": ep, "feature": cnm,
                    "n1": int(len(g1)), "wr1%": round(float((g1 > 0).mean() * 100), 1) if len(g1) else np.nan,
                    "avg1%": round(float(g1.mean() * 100), 2) if len(g1) else np.nan,
                    "n0": int(len(g0)), "wr0%": round(float((g0 > 0).mean() * 100), 1) if len(g0) else np.nan,
                    "avg0%": round(float(g0.mean() * 100), 2) if len(g0) else np.nan,
                    "spread_pp": round(float((g1.mean() - g0.mean()) * 100), 2) if (len(g1) and len(g0)) else np.nan,
                })
    return pd.DataFrame(rows)


def run_5y_clues_variants(pack: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for leg, key in [("L4", "l4"), ("L2", "l2"), ("L1", "l1")]:
        df = pack[key].copy().reset_index(drop=True)
        sc0 = df["old_score_uni"].to_numpy(float)
        if leg == "L4":
            km0 = (~(df["c1k_below"].fillna(False) & df["old_ov"].fillna(False))).to_numpy(bool)
        elif leg == "L1":
            km0 = (df["old_elig_a"] | df["old_elig_b"]).to_numpy(bool) & (~(df["c1k_below"].fillna(False) & df["old_ov"].fillna(False))).to_numpy(bool)
        else:
            km0 = np.ones(len(df), bool)

        sec4 = (df["sec_max_stk"].fillna(0) >= 4).to_numpy(bool)
        sw4 = (df["sw2_max_stk"].fillna(0) >= 4).to_numpy(bool)
        p20 = (df["mkt_amt_pct_250d"].fillna(0.5) < 0.20).to_numpy(bool)
        p25 = (df["mkt_amt_pct_250d"].fillna(0.5) < 0.25).to_numpy(bool)
        p30 = (df["mkt_amt_pct_250d"].fillna(0.5) < 0.30).to_numpy(bool)
        ice3 = (df["mkt_ice_3d_max"].fillna(0) >= 3).to_numpy(bool)
        w2dt = (df["t1_wave2_dt"].fillna(0) == 1).to_numpy(bool)
        first_ord = (df["ord_trig_today"].fillna(False).astype(bool) & (df["ord_cnt_10d"].fillna(0) == 1)).to_numpy(bool)
        ord_tod = df["ord_trig_today"].fillna(False).astype(bool).to_numpy(bool)
        abn_hi = ((df["space_10d100_t1"].fillna(100) <= 10.0) | (df["space_30d200_t1"].fillna(200) <= 20.0)).to_numpy(bool)
        abn_w1 = ((df["space_10d100_t1"].fillna(100) <= 0.0) | (df["space_30d200_t1"].fillna(200) <= 15.0)).to_numpy(bool)

        specs = [
            ("00_Base", sc0, km0),
            ("C1_Hard_sec_stk>=4", sc0, km0 & (~sec4)),
            ("C1_Hard_sw2_stk>=4", sc0, km0 & (~sw4)),
            ("C1_Pen_-5_sec_stk>=4", sc0 - np.where(sec4, 5.0, 0.0), km0),
            ("C2_Veto_Ice3", sc0, km0 & (~ice3)),
            ("C2_Veto_pct250<20", sc0, km0 & (~p20)),
            ("C2_Veto_pct250<25", sc0, km0 & (~p25)),
            ("C2_Veto_pct250<30", sc0, km0 & (~p30)),
            ("C2_Ice3_AND_pct250<25", sc0, km0 & (~ice3) & (~p25)),
            ("C3_Hard_Wave2DT", sc0, km0 & (~w2dt)),
            ("C3_Pen_-4_Wave2DT", sc0 - np.where(w2dt, 4.0, 0.0), km0),
            ("C3_Pen_-6_Wave2DT", sc0 - np.where(w2dt, 6.0, 0.0), km0),
            ("C3_RankOnly_-6_Wave2DT", np.where(w2dt & (sc0 >= 70.0), np.maximum(70.01, sc0 - 6.0), sc0), km0),
            ("C4_W1_A3_A4_Hard", sc0, km0 & (~abn_w1)),
            ("C4_FirstOrd_+4", sc0 + np.where(first_ord, 4.0, 0.0), km0),
            ("C4_OrdToday_+4", sc0 + np.where(ord_tod, 4.0, 0.0), km0),
            ("C4_AbnHi_Pen_-5", sc0 - np.where(abn_hi, 5.0, 0.0), km0),
        ]
        for nm, sc_u, km_u in specs:
            rows.append(_eval_5y_leg(leg, nm, df, sc_u, km_u, pack))
    return pd.DataFrame(rows)


def run_s43_clues(pack: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all 4 clues across BASE_S43_LIVE, BASE_S43_W1, and WithTier0_SZ with exact DROP/ADD diffs."""
    assets = ydl.load_all_assets()
    d30_9, d80_9 = pack["d30_9"].copy(), pack["d80_9"].copy()
    d5_sz = pack["df_5b"][pack["df_5b"]["actionable_sz_avoid_sw"]].copy()
    dd20 = pack["df_d20"][pack["df_d20"]["l6b_switch_on"]].copy()
    import _ice_lib as il
    dm = il.build_or_load_ice_table()
    t0_30 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                       h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    t0_80 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                       h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)
    d30_t0 = pd.concat([d30_9, t0_30], ignore_index=True)
    d80_t0 = pd.concat([d80_9, t0_80], ignore_index=True)
    prio_9 = dict(s4.S42_PRIO)
    prio_t0 = {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}

    def _apply_clue(df: pd.DataFrame, base_w1: bool, tag: str) -> pd.DataFrame:
        d = df.copy()
        if base_w1:
            m_w1 = h7.build_filter_mask(d, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)
            d = d[~m_w1].copy().reset_index(drop=True)
        sc = d["score"].astype(float).to_numpy(copy=True)
        st = d["sid"].astype(str).to_numpy()
        keep = np.ones(len(d), dtype=bool)
        is_l1 = st == "s_20cm_l1_lowopen"
        is_l2 = st == "s_20cm_l2_inst"
        is_l4 = st == "s_20cm_l4_v11"
        is_20 = is_l1 | is_l2 | is_l4
        sec4 = d["sec_max_stk"].fillna(0).to_numpy() >= 4
        sw4 = d["sw2_max_stk"].fillna(0).to_numpy() >= 4
        p20 = d["mkt_amt_pct_250d"].fillna(0.5).to_numpy() < 0.20
        p25 = d["mkt_amt_pct_250d"].fillna(0.5).to_numpy() < 0.25
        p30 = d["mkt_amt_pct_250d"].fillna(0.5).to_numpy() < 0.30
        w2dt = d["t1_wave2_dt"].fillna(0).to_numpy() == 1
        first_ord = d["ord_trig_today"].fillna(False).to_numpy(bool) & (d["ord_cnt_10d"].fillna(0).to_numpy() == 1)
        ord_tod = d["ord_trig_today"].fillna(False).to_numpy(bool)

        if tag == "C1_Hard_L1L4_sec>=4":
            keep &= ~((is_l1 | is_l4) & sec4)
        elif tag == "C1_Hard_L1L4_sw2>=4":
            keep &= ~((is_l1 | is_l4) & sw4)
        elif tag == "C1_Soft_-5_L1L4_sec>=4":
            sc[(is_l1 | is_l4) & sec4] -= 5.0
        elif tag == "C1_RankOnly_-5_L1L4_sec>=4":
            m = (is_l1 | is_l4) & sec4 & (sc >= 70.0)
            sc[m] = np.maximum(70.01, sc[m] - 5.0)
        elif tag == "C2_VetoL4_pct250<20":
            keep &= ~(is_l4 & p20)
        elif tag == "C2_VetoL4_pct250<25":
            keep &= ~(is_l4 & p25)
        elif tag == "C2_VetoL4_pct250<30":
            keep &= ~(is_l4 & p30)
        elif tag == "C3_RankOnly_-5_20cm_Wave2DT":
            m = is_20 & w2dt & (sc >= 70.0)
            sc[m] = np.maximum(70.01, sc[m] - 5.0)
        elif tag == "C3_Soft_-4_20cm_Wave2DT":
            sc[is_20 & w2dt] -= 4.0
        elif tag == "C3_Soft_-6_20cm_Wave2DT":
            sc[is_20 & w2dt] -= 6.0
        elif tag == "C3_Soft_-6_L1L2_Wave2DT":
            sc[(is_l1 | is_l2) & w2dt] -= 6.0
        elif tag == "C4_FirstOrd_+4_20cm":
            sc[is_20 & first_ord] += 4.0
        elif tag == "C4_OrdToday_+4_20cm":
            sc[is_20 & ord_tod] += 4.0
        elif tag == "C4_Abn10d_10_Pen_-4":
            m = is_20 & (d["space_10d100_t1"].fillna(100).to_numpy() <= 10.0)
            sc[m] -= 4.0
        keep &= (~is_20) | (sc >= 70.0)
        d["score"] = sc
        return d[keep].reset_index(drop=True)

    tags = [
        "00_BASE", "C1_Hard_L1L4_sec>=4", "C1_Hard_L1L4_sw2>=4", "C1_Soft_-5_L1L4_sec>=4",
        "C1_RankOnly_-5_L1L4_sec>=4", "C2_VetoL4_pct250<20", "C2_VetoL4_pct250<25", "C2_VetoL4_pct250<30",
        "C3_RankOnly_-5_20cm_Wave2DT", "C3_Soft_-4_20cm_Wave2DT", "C3_Soft_-6_20cm_Wave2DT",
        "C3_Soft_-6_L1L2_Wave2DT", "C4_FirstOrd_+4_20cm", "C4_OrdToday_+4_20cm", "C4_Abn10d_10_Pen_-4",
    ]
    rows, diff_rows = [], []
    for scope, src30, src80, pmap, bw1 in [
        ("BASE_S43_LIVE", d30_9, d80_9, prio_9, False),
        ("BASE_S43_W1", d30_9, d80_9, prio_9, True),
        ("W1_WithTier0_SZ", d30_t0, d80_t0, prio_t0, True),
    ]:
        rk = s2b.make_custom_rank_key(pmap, "s4_default", None)
        b_keys = None
        for tg in tags:
            x30, x80 = _apply_clue(src30, bw1, tg), _apply_clue(src80, bw1, tg)
            r30, r80 = s2b.run_9strat_slot_sim(assets, x30, x80, rk, lo_dt="2025-01-02", hi_dt="2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            if b_keys is None:
                b_keys = ck
            dr, ad = sorted(set(b_keys) - set(ck)), sorted(set(ck) - set(b_keys))
            rows.append(h7.eval_windows(r30, r80, scope, tg, {"drop_n": len(dr), "add_n": len(ad)}))
            for k in dr:
                diff_rows.append({"scope": scope, "scheme": tg, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": b_keys[k][0], "ret80%": b_keys[k][1]})
            for k in ad:
                diff_rows.append({"scope": scope, "scheme": tg, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})
    return pd.DataFrame(rows), pd.DataFrame(diff_rows)


def main() -> None:
    t0 = time.time()
    pack = pickle.load(open(w2b.OUT_DIR / "_cache_w2b.pkl", "rb"))
    bd = bucket_diagnostics_5y(pack)
    bd.to_csv(w2b.OUT_DIR / "part2_clues_bucket_diag_5y.csv", index=False)
    df5 = run_5y_clues_variants(pack)
    df5.to_csv(w2b.OUT_DIR / "part2_clues_5y_variants.csv", index=False)
    s4_df, s4_diff = run_s43_clues(pack)
    s4_df.to_csv(w2b.OUT_DIR / "part2_clues_s43_results.csv", index=False)
    s4_diff.to_csv(w2b.OUT_DIR / "part2_clues_s43_diffs.csv", index=False)
    print(f"[Part2 DONE in {time.time() - t0:.1f}s]")
    print(s4_df[["scope", "scheme", "drop_n", "add_n", "25_80x", "26_80x", "26_ex3x", "2Y_80x", "2Y_ex300x", "2Y_mdd", "2Y_cal"]].to_string(index=False))


if __name__ == "__main__":
    main()
