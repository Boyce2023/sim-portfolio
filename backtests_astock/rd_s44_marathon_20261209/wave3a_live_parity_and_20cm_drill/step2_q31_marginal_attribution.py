#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_q31_marginal_attribution.py — Q3.1: TRUE_LIVE_S43 baseline + pure marginal attribution + chained-luck check."""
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

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
MAR = CUR.parent
SIM = MAR.parent.parent
W2B_DIR = MAR / "wave2b_20cm_ablation_merge"
W1C_DIR = MAR / "wave1c_abn_and_s4_refine"
S42_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
ICE_DIR = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209"

for _p in (CUR, W2B_DIR, W1C_DIR, S42_DIR, C_DIR, YF_DIR, ICE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402

RANGLU_SIDS = ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen")


def _select_20cm_rows(
    df20_raw: pd.DataFrame,
    use_w1: bool = False,
    add_l1_a2: bool = False,
    sw2_thr_l1l4: int | None = None,
    l1_w2dt_pen: float = 0.0,
    l1_688_pen: float = 0.0,
    keep_all_passed: bool = False,
) -> pd.DataFrame:
    """Apply 20cm modifications on gates_ok pool, re-filter >=70, and mirror evaluate_20cm_ranglu_today per-leg top-1."""
    d = df20_raw.copy()
    sc = d["score"].astype(float).to_numpy(copy=True)
    st = d["sid"].astype(str).to_numpy()
    keep = np.ones(len(d), dtype=bool)
    is_l1 = st == "s_20cm_l1_lowopen"
    is_l4 = st == "s_20cm_l4_v11"
    is_l2 = st == "s_20cm_l2_inst"

    if add_l1_a2:
        sc[is_l1] += d["l1_a2_delta"].fillna(0.0).to_numpy(float)[is_l1]
    if sw2_thr_l1l4 is not None:
        sw2 = d["sw2_max_stk"].fillna(0.0).to_numpy(float)
        keep &= ~((is_l1 | is_l4) & (sw2 >= float(sw2_thr_l1l4)))
    if l1_w2dt_pen != 0.0:
        w2dt = d["t1_wave2_dt"].eq(True).to_numpy(bool)
        sc[is_l1 & w2dt] -= float(l1_w2dt_pen)
    if l1_688_pen != 0.0:
        is688 = d["code6"].astype(str).str.zfill(6).str.startswith(("688", "689")).to_numpy(bool)
        sc[is_l1 & is688] -= float(l1_688_pen)

    keep &= (sc >= 70.0)
    d["score"] = sc
    sub = d[keep].copy()
    if sub.empty:
        return sub
    if use_w1:
        mw1 = h7.build_filter_mask(sub, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)
        sub = sub[~mw1].copy()
        if sub.empty:
            return sub
    # Apply C2 rank yield (-5 clamp 70.01) for any L2 row newly crossing 70.0
    m_c2y = (sub["sid"] == "s_20cm_l2_inst") & sub["l2_c2_yield_elig"].eq(True) & (sub["c2_yield_pen"] == 0.0)
    if m_c2y.any():
        sub.loc[m_c2y, "score"] = np.maximum(70.01, sub.loc[m_c2y, "score"] - 5.0)
    # Sort within each leg identically to fast_20cm_ranglu_today (L2 uses score + l2_tiebreak_bonus)
    sub["_leg_sort"] = sub["score"] + np.where(sub["sid"] == "s_20cm_l2_inst", sub["l2_tiebreak_bonus"].fillna(0.0), 0.0)
    sub = sub.sort_values(["buy_date", "sid", "_leg_sort", "tie_amt_bps"], ascending=[True, True, False, False], kind="mergesort")
    if not keep_all_passed:
        sub = sub.drop_duplicates(["buy_date", "sid"], keep="first")
    return sub.drop(columns=["_leg_sort"]).reset_index(drop=True)


def _combine_s43(base_df: pd.DataFrame, df20_sel: pd.DataFrame, use_w1: bool) -> pd.DataFrame:
    """Combine non-20cm rows from base_df with selected 20cm rows, applying W1 to 10cm if use_w1."""
    non20 = base_df[~base_df["sid"].isin(RANGLU_SIDS)].copy()
    if use_w1:
        mw1 = h7.build_filter_mask(non20, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)
        non20 = non20[~mw1].copy()
    common_cols = [c for c in non20.columns if c in df20_sel.columns]
    # Preserve all columns needed by s2b.run_9strat_slot_sim
    out = pd.concat([non20, df20_sel], ignore_index=True)
    return out.reset_index(drop=True)


def _run_and_record(
    assets: dict[str, Any], scope: str, scheme: str,
    x30: pd.DataFrame, x80: pd.DataFrame, rk: Any,
    base_keys: dict[tuple[str, str, str], tuple[str, float]] | None,
    rows: list[dict], diff_rows: list[dict], luck_rows: list[dict],
    strip_luck: bool = True,
) -> dict[tuple[str, str, str], tuple[str, float]]:
    r30, r80 = s2b.run_9strat_slot_sim(assets, x30, x80, rk, lo_dt="2025-01-02", hi_dt="2026-12-03")
    ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
    if base_keys is None:
        base_keys = ck
    dr, ad = sorted(set(base_keys) - set(ck)), sorted(set(ck) - set(base_keys))
    dr_dts, ad_dts = {k[0] for k in dr}, {k[0] for k in ad}
    same_day_n = len(dr_dts & ad_dts)
    bridge_adds = [k for k in ad if k[0] not in dr_dts]
    rows.append(h7.eval_windows(r30, r80, scope, scheme, {
        "drop_n": len(dr), "add_n": len(ad), "same_day_dates": same_day_n, "pure_bridge_adds": len(bridge_adds),
    }))
    for k in dr:
        diff_rows.append({"scope": scope, "scheme": scheme, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": base_keys[k][0], "ret80%": base_keys[k][1], "is_bridge": False})
    for k in ad:
        diff_rows.append({"scope": scope, "scheme": scheme, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1], "is_bridge": k[0] not in dr_dts})
    if strip_luck and len(ad) > 0:
        top1 = sorted(ad, key=lambda k: ck[k][1], reverse=True)[0]
        checks = [("StripTop1", [top1])] + ([("StripAllBridge", bridge_adds)] if bridge_adds else [])
        for ltag, blk_keys in checks:
            blk_set = {(k[0], k[2]) for k in blk_keys}
            m30 = pd.Series(list(zip(x30["buy_date"].astype(str), x30["code6"].astype(str)))).isin(blk_set).to_numpy(bool)
            m80 = pd.Series(list(zip(x80["buy_date"].astype(str), x80["code6"].astype(str)))).isin(blk_set).to_numpy(bool)
            r30_s, r80_s = s2b.run_9strat_slot_sim(assets, x30[~m30], x80[~m80], rk, lo_dt="2025-01-02", hi_dt="2026-12-03")
            luck_rows.append(h7.eval_windows(r30_s, r80_s, scope, f"{scheme}|{ltag}", {
                "stripped_n": len(blk_keys),
                "stripped_desc": ",".join(f"{k[0]}_{ck[k][0]}({ck[k][1]}%)" for k in blk_keys[:3]),
            }))
    return base_keys


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    w2b_pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))
    w3a_pack = pickle.load(open(CUR / "_cache_w3a_live_parity.pkl", "rb"))

    d30_9, d80_9 = w2b_pack["d30_9"].copy(), w2b_pack["d80_9"].copy()
    d5_sz = w2b_pack["df_5b"][w2b_pack["df_5b"]["actionable_sz_avoid_sw"]].copy()
    dd20 = w2b_pack["df_d20"][w2b_pack["df_d20"]["l6b_switch_on"]].copy()
    t0_30 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                       h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    t0_80 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                       h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)
    d30_t0, d80_t0 = pd.concat([d30_9, t0_30], ignore_index=True), pd.concat([d80_9, t0_80], ignore_index=True)

    prio_9 = dict(s4.S42_PRIO)
    prio_t0 = {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}
    p421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
    modes = w3a_pack["modes"]
    rows, diff_rows, luck_rows = [], [], []

    # 1) Reference OLD_CACHE_d80_9 (13,613.79x) & OLD_CACHE+W1 (29,425.45x)
    rk_raw = s2b.make_custom_rank_key(prio_9, "s4_default", None)
    rk_421 = s2b.make_custom_rank_key(prio_9, "s4_default", p421)
    _run_and_record(assets, "REF_OLD_CACHE", "00_OLD_d80_9_BASE", d30_9, d80_9, rk_raw, None, rows, diff_rows, luck_rows, False)
    mw1_30 = h7.build_filter_mask(d30_9, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)
    mw1_80 = h7.build_filter_mask(d80_9, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)
    _run_and_record(assets, "REF_OLD_CACHE", "01_OLD_d80_9_plus_W1", d30_9[~mw1_30], d80_9[~mw1_80], rk_raw, None, rows, diff_rows, luck_rows, False)

    # 2) TRUE_LIVE_S43 (on_disk) + marginal specs + repaired modes
    specs_ondisk = [
        ("00_TRUE_LIVE_S43(on_disk)", "on_disk", False, False, None, 0.0, 0.0, None),
        ("01_a_L1_Restore_A2_ALL", "on_disk", False, True, None, 0.0, 0.0, None),
        ("02_b_W1(Ice3+A1..A4)", "on_disk", True, False, None, 0.0, 0.0, None),
        ("03_c_Prio_L4>L2>L1", "on_disk", False, False, None, 0.0, 0.0, p421),
        ("04_d_sw2>=4_L1L4", "on_disk", False, False, 4, 0.0, 0.0, None),
        ("05_e1_L1_W2DT_-6", "on_disk", False, False, None, 6.0, 0.0, None),
        ("06_e2_L1_688Pen_-4", "on_disk", False, False, None, 0.0, 4.0, None),
        ("07_e_L1_W2DT6_688p4", "on_disk", False, False, None, 6.0, 4.0, None),
        ("08_Combo_b+c+d+e(NoA2)", "on_disk", True, False, 4, 6.0, 4.0, p421),
        ("09_Combo_a+b+c+d+e(FullS44)", "on_disk", True, True, 4, 6.0, 4.0, p421),
        ("10_BugFix_KPL_s0_Only", "kpl_fixed", False, False, None, 0.0, 0.0, None),
        ("11_BugFix_KPL+ZSXQ_Ind", "kpl_zsxq_fixed", False, False, None, 0.0, 0.0, None),
        ("12_BugFix_Full+Combo_bcde", "kpl_zsxq_fixed", True, False, 4, 6.0, 4.0, p421),
        ("13_BugFix_Full+Combo_abcde", "kpl_zsxq_fixed", True, True, 4, 6.0, 4.0, p421),
    ]
    bk_disk = None
    for sch, md, uw1, ua2, swt, w2p, p688, subp in specs_ondisk:
        rk = rk_421 if subp else rk_raw
        s20_30 = _select_20cm_rows(modes[md]["d30"], uw1, ua2, swt, w2p, p688)
        s20_80 = _select_20cm_rows(modes[md]["d80"], uw1, ua2, swt, w2p, p688)
        x30, x80 = _combine_s43(d30_9, s20_30, uw1), _combine_s43(d80_9, s20_80, uw1)
        bk_disk = _run_and_record(assets, "TRUE_LIVE_S43", sch, x30, x80, rk, bk_disk, rows, diff_rows, luck_rows, sch != specs_ondisk[0][0])

    # 3) On top of TRUE_LIVE_S43 + W1 (isolate c/d/e/a incremental value AFTER W1!)
    bk_w1 = None
    for sch, md, ua2, swt, w2p, p688, subp in [
        ("00_LIVE_W1_BASE", "on_disk", False, None, 0.0, 0.0, None),
        ("01_a_L1_A2_ALL", "on_disk", True, None, 0.0, 0.0, None),
        ("02_c_Prio_L4>L2>L1", "on_disk", False, None, 0.0, 0.0, p421),
        ("03_d_sw2>=4_L1L4", "on_disk", False, 4, 0.0, 0.0, None),
        ("04_e_L1_W2DT6_688p4", "on_disk", False, None, 6.0, 4.0, None),
        ("05_Combo_c+d+e", "on_disk", False, 4, 6.0, 4.0, p421),
        ("06_Combo_a+c+d+e", "on_disk", True, 4, 6.0, 4.0, p421),
    ]:
        rk = rk_421 if subp else rk_raw
        s20_30 = _select_20cm_rows(modes[md]["d30"], True, ua2, swt, w2p, p688)
        s20_80 = _select_20cm_rows(modes[md]["d80"], True, ua2, swt, w2p, p688)
        x30, x80 = _combine_s43(d30_9, s20_30, True), _combine_s43(d80_9, s20_80, True)
        bk_w1 = _run_and_record(assets, "TRUE_LIVE_W1", sch, x30, x80, rk, bk_w1, rows, diff_rows, luck_rows, sch != "00_LIVE_W1_BASE")

    # 4) On top of kpl_zsxq_fixed (isolate a..e after fixing the 2 silent lookup bugs!)
    bk_fix = None
    for sch, uw1, ua2, swt, w2p, p688, subp in [
        ("00_KPL_ZSXQ_FIXED_BASE", False, False, None, 0.0, 0.0, None),
        ("01_a_L1_A2_ALL", False, True, None, 0.0, 0.0, None),
        ("02_b_W1(Ice3+A1..A4)", True, False, None, 0.0, 0.0, None),
        ("03_c_Prio_L4>L2>L1", False, False, None, 0.0, 0.0, p421),
        ("04_d_sw2>=4_L1L4", False, False, 4, 0.0, 0.0, None),
        ("05_e_L1_W2DT6_688p4", False, False, None, 6.0, 4.0, None),
        ("06_Combo_bcde", True, False, 4, 6.0, 4.0, p421),
        ("07_Combo_abcde", True, True, 4, 6.0, 4.0, p421),
    ]:
        rk = rk_421 if subp else rk_raw
        s20_30 = _select_20cm_rows(modes["kpl_zsxq_fixed"]["d30"], uw1, ua2, swt, w2p, p688)
        s20_80 = _select_20cm_rows(modes["kpl_zsxq_fixed"]["d80"], uw1, ua2, swt, w2p, p688)
        x30, x80 = _combine_s43(d30_9, s20_30, uw1), _combine_s43(d80_9, s20_80, uw1)
        bk_fix = _run_and_record(assets, "LIVE_KPL_ZSXQ_FIXED", sch, x30, x80, rk, bk_fix, rows, diff_rows, luck_rows, sch != "00_KPL_ZSXQ_FIXED_BASE")

    # 5) Tier 0 SZ checkpoints
    rk_t0_raw = s2b.make_custom_rank_key(prio_t0, "s4_default", None)
    rk_t0_421 = s2b.make_custom_rank_key(prio_t0, "s4_default", p421)
    bk_t0 = None
    for sch, md, ua2, swt, w2p, p688, subp in [
        ("00_TRUE_LIVE_W1_Tier0", "on_disk", False, None, 0.0, 0.0, None),
        ("01_LIVE_W1_Tier0_S44_bcde", "on_disk", False, 4, 6.0, 4.0, p421),
        ("02_LIVE_W1_Tier0_S44_abcde", "on_disk", True, 4, 6.0, 4.0, p421),
        ("03_FIXED_W1_Tier0_BASE", "kpl_zsxq_fixed", False, None, 0.0, 0.0, None),
        ("04_FIXED_W1_Tier0_S44_abcde", "kpl_zsxq_fixed", True, 4, 6.0, 4.0, p421),
    ]:
        rk = rk_t0_421 if subp else rk_t0_raw
        s20_30 = _select_20cm_rows(modes[md]["d30"], True, ua2, swt, w2p, p688)
        s20_80 = _select_20cm_rows(modes[md]["d80"], True, ua2, swt, w2p, p688)
        x30, x80 = _combine_s43(d30_t0, s20_30, True), _combine_s43(d80_t0, s20_80, True)
        bk_t0 = _run_and_record(assets, "TRUE_LIVE_W1_Tier0", sch, x30, x80, rk, bk_t0, rows, diff_rows, luck_rows, sch != "00_TRUE_LIVE_W1_Tier0")

    res_df, diff_df, lk_df = pd.DataFrame(rows), pd.DataFrame(diff_rows), pd.DataFrame(luck_rows)
    res_df.to_csv(CUR / "q31_bridge_and_ablation.csv", index=False)
    diff_df.to_csv(CUR / "q31_trade_diffs.csv", index=False)
    lk_df.to_csv(CUR / "q31_chained_luck_stripped.csv", index=False)
    print(f"[Wave3A Step2 DONE in {time.time() - t0:.1f}s]")
    cols = ["scope", "scheme", "drop_n", "add_n", "pure_bridge_adds", "25_80x", "26_80x", "26_ex3x", "2Y_80x", "2Y_30x", "2Y_ex3x", "2Y_mdd", "2Y_cal"]
    print(res_df[cols].to_string(index=False))
    print("\n=== CHAINED LUCK STRIPPED ===")
    if not lk_df.empty:
        print(lk_df[["scope", "scheme", "stripped_n", "25_80x", "26_80x", "2Y_80x", "2Y_ex3x", "stripped_desc"]].to_string(index=False))


if __name__ == "__main__":
    main()
