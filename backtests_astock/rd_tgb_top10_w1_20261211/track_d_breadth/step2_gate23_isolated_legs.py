#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_gate23_isolated_legs.py — Gate 2 & 3 Per-Strategy Isolated Breadth Gate & Drop Anatomy."""
from __future__ import annotations

import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _breadth_common import JW_DIR, OUT_DIR, SIM
from _breadth_legs import eval_isolated_leg, load_breadth_lu

if str(JW_DIR) not in sys.path:
    sys.path.insert(0, str(JW_DIR))

import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_builders_t1 as jb1  # noqa: E402
import _jw_builders_t2 as jb2  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_patchers as pat  # noqa: E402


def _build_leg_fns(base: dict[str, Any]) -> list[tuple[str, str, Any, bool]]:
    ctx_l = type("CtxLite", (), {
        "ref30": base["ref30"], "ref80": base["ref80"], "assets": base["assets"],
        "prev_all": base["prev_all"], "comp": {"dm": base["dm"]}, "abn_cache": base["abn_cache"],
    })()

    b_pk_12, b_ut_12 = jb1._eval_s12_cached(base, set())
    def fn_1to2(ks: pd.Series | None) -> pd.DataFrame:
        if ks is None:
            return jb1.build_1to2_joint(base, set(), set(), 0.0, 18.0)
        eh = base["d12"]["df_h"]["d2_dt"].astype(str).str[:10].map(ks).fillna(True).to_numpy(bool)
        et = base["d12"]["df_tf"]["dt"].astype(str).str[:10].map(ks).fillna(True).to_numpy(bool)
        pk, ut = pat12._eval_1to2_raw(base["d12"], extra_h=eh, extra_t=et)
        return jb2.apply_custom_a34(jb1._s12_diff_patch(base, b_pk_12, b_ut_12, pk, ut), 0.0, 18.0)

    def fn_2to3(ks: pd.Series | None) -> pd.DataFrame:
        if ks is None:
            return jb1.build_2to3_joint(base, set(), set(), 0.0, 18.0)
        p23 = base["p23"]
        eh = p23["df_h"]["dt"].astype(str).str[:10].map(ks).fillna(True).to_numpy(bool)
        et = p23["df_tf"]["dt"].astype(str).str[:10].map(ks).fillna(True).to_numpy(bool)
        pk = pat._pick_2to3_table(p23, p23["df_h"]["base_sc"].to_numpy(float), p23["df_tf"]["base_sc"].to_numpy(float), -0.065, 0.025, 15, 20, 90.0, False, eh, et)
        return jb2.apply_custom_a34(jb1._s23_diff_patch(base, jb1._s23_eval(base, set()), pk), 0.0, 18.0)

    def fn_3to4(ks: pd.Series | None) -> pd.DataFrame:
        if ks is None:
            return jb1.build_3to4_joint(base, {"S34_pos20_50"}, set(), 0.0, 18.0)
        df34 = base["p34"]["trig_cache"][0.065]
        em = df34["dt"].astype(str).str[:10].map(ks).fillna(True).to_numpy(bool)
        sc = jb1._s34_scores(df34, {"S34_pos20_50"})
        _, o80 = pat.build_3to4_override(ctx_l, df34, base["p34"]["pe34_fake_ut"], sc_vec=sc, thr=90.0, extra_mask=em)
        return jb2.apply_custom_a34(o80, 0.0, 18.0)

    def _filt(df: pd.DataFrame, ks: pd.Series | None) -> pd.DataFrame:
        if ks is None or df.empty:
            return df.copy()
        m = df["buy_date"].astype(str).str[:10].map(ks).fillna(True).to_numpy(bool)
        return df[m].copy()

    d45_b = jb1.build_4to5_joint(base, set(), set(), 0.0, 18.0)
    dsh_b = jb2.build_shigh_joint(base, set(), set(), "CB_thresh5_preW1", 0.0, 18.0)
    dfg_b = jb2.build_fangong_joint(base, set(), set(), use_pack_narrow=False)
    c21 = jb3.build_20cm_joint(base, False, {"L4_F05_sr", "L4_F08_yz20", "L2_rk_slope"}, set(), 0.0, 18.0)
    c25 = jb3.build_20cm_joint(base, True, {"L4_F05_sr", "L4_F08_yz20", "L2_rk_slope"}, set(), 0.0, 18.0)
    d20_b = pd.concat([c21, c25], ignore_index=True)
    m80 = base["abn12_m80"]
    dabn_b = m80[(m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= 12.0) & (m80["t1_real_turn_pct"] > 35.0) & m80["open_ret"].between(-0.035, 0.035)].copy()
    dabn_b["mkt_ice_3d_max"] = dabn_b["sig_date"].astype(str).str[:10].map(base["raw_pit"]["ice_3d_max"]).fillna(0).astype(int)
    df5 = pd.read_parquet(SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge/_cache/s5ban_5y_enriched.parquet")
    df5 = df5.loc[:, ~df5.columns.duplicated()].copy()
    m5 = (df5["mkt"] == "SZ") & (df5["zdjk_active"].fillna(False) == False) & (df5["reg_letter_10d"].fillna(0) == 0) & (df5["space_10d100_t1"].fillna(100) > 0) & (df5["space_30d200_t1"].fillna(200) > 18.0) & (df5["mkt_t"].fillna(0) < 2.2) & (df5["buy_date"] <= "2026-12-03")
    d5_b = df5[m5].copy()
    d5_b["sid"], d5_b["strategy"], d5_b["tier"], d5_b["score"], d5_b["buy_hhmm"], d5_b["is_untrig"] = "s_5ban", "5ban", "5ban", 100.0, 925, False
    d5_b["net_ret"], d5_b["mtm_pairs_json"], d5_b["sig_date"] = d5_b["net_ret_080"].astype(float), d5_b["mtm_pairs_080_json"], d5_b["signal_date"].astype(str).str[:10]
    d5_b["mkt_ice_3d_max"] = d5_b["sig_date"].map(base["raw_pit"]["ice_3d_max"]).fillna(0).astype(int)
    d5_m3 = jb2.apply_custom_a34(base["pack_other_m3"][base["pack_other_m3"]["sid"] == "s_5ban"], 0.0, 18.0)
    d20d_m3 = jb2.apply_custom_a34(base["pack_other_m3"][base["pack_other_m3"]["sid"] == "s_duli_20cm"], 0.0, 18.0)

    return [
        ("s_1to2", "2021-11-16", fn_1to2, False),
        ("s_2to3", "2021-11-16", fn_2to3, False),
        ("s_3to4", "2022-01-04", fn_3to4, False),
        ("s_4to5", "2022-01-05", lambda ks, d=d45_b: _filt(d, ks), False),
        ("s_high", "2022-01-25", lambda ks, d=dsh_b: _filt(d, ks), True),
        ("s_20cm_l4_v11", "2021-01-05", lambda ks, d=d20_b[d20_b["sid"] == "s_20cm_l4_v11"]: _filt(d, ks), True),
        ("s_20cm_l2_inst", "2021-01-05", lambda ks, d=d20_b[d20_b["sid"] == "s_20cm_l2_inst"]: _filt(d, ks), True),
        ("s_20cm_l1_lowopen", "2021-01-05", lambda ks, d=d20_b[d20_b["sid"] == "s_20cm_l1_lowopen"]: _filt(d, ks), True),
        ("s_fangong", "2022-03-17", lambda ks, d=dfg_b: _filt(d, ks), True),
        ("s_5ban_5y", "2021-01-05", lambda ks, d=d5_b: _filt(d, ks), True),
        ("s_5ban_m3", "2025-02-13", lambda ks, d=d5_m3: _filt(d, ks), True),
        ("s_duli_20cm_m3", "2025-02-13", lambda ks, d=d20d_m3: _filt(d, ks), True),
        ("s_abn12", "2021-11-29", lambda ks, d=dabn_b: _filt(d, ks), True),
    ]


def main() -> None:
    t0 = time.time()
    base = jwa.load_joint_base()
    b_lu = load_breadth_lu()
    leg_fns = _build_leg_fns(base)

    all_perf, all_drop = [], []
    for leg_nm, lo_dt, df_fn, az in leg_fns:
        t1 = time.time()
        p_rows, d_rows = eval_isolated_leg(fe, jwc, base, leg_nm, df_fn, b_lu, lo_dt, "2026-12-03", apply_zdjk=az)
        all_perf.extend(p_rows)
        all_drop.extend(d_rows)
        b_row = p_rows[0]
        print(f"  [{leg_nm:18s}] ALL_n={b_row['ALL_n']:3d} wr={b_row['ALL_wr%']}% nav={b_row['ALL_80x']:8.2f}x 26_n={b_row['26_OOS_n']:2d} 26_nav={b_row['26_OOS_80x']:6.2f}x ({time.time()-t1:.1f}s)", flush=True)

    pd.DataFrame(all_perf).to_csv(OUT_DIR / "gate23_isolated_legs_perf.csv", index=False)
    pd.DataFrame(all_drop).to_csv(OUT_DIR / "gate23_isolated_legs_drop_anatomy.csv", index=False)
    print(f"[Gate 2+3 Isolated Legs DONE in {time.time()-t0:.1f}s] perf={len(all_perf)} drop={len(all_drop)}")


if __name__ == "__main__":
    main()
