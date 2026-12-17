#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_direction_b_factor_gate_flips.py — Compare Zeroing/GateOff vs Sign-Flipping Reverse Bonus across all dragging factors & gates."""
from __future__ import annotations

import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from _w9_common import CACHE_DIR, DECAY_CACHE, OUT_DIR, SIM, W4_DIR, W7_DIR, WINDOWS_5Y, bh_fdr, summarize_trades
from _w9_dir_b_lib import enrich_dir_b_columns, eval_dir_b_variant
from _w9_eval_lib import compute_mtm_single, pick_strategy_slot

SD_L4 = 6.324420882616706
SD_L2 = 5.979453827899261


def _blocked_gate_cohorts(df: pd.DataFrame) -> pd.DataFrame:
    """Audit raw blocked cohort performance (IS/OOS/2026/2026H2/5Y) for key Direction B gates."""
    specs: list[tuple[str, str, str, pd.Series]] = []
    # L4 F061 non-margin (other gates ok, score>=70 and score>=65)
    l4 = df[df["sid"] == "s_20cm_l4_v11"]
    l4_other = l4["gate_a1_a4"].fillna(False) & (l4["sw2_max_stk"].fillna(9) < 4) & (l4["mkt_ice_3d_max"].fillna(9) < 3) & (~l4["is_ov_veto"].fillna(True)) & (~l4["b2_veto"].fillna(True))
    specs.append(("s_20cm_l4_v11", "F061_non_margin_ge70", "非两融(其余硬门全过且score>=70)", l4_other & (~l4["margin_elig"].fillna(True)) & (l4["score"] >= 70.0)))
    specs.append(("s_20cm_l4_v11", "F061_non_margin_ge65", "非两融(其余硬门全过且score>=65)", l4_other & (~l4["margin_elig"].fillna(True)) & (l4["score"] >= 65.0)))
    specs.append(("s_20cm_l4_v11", "L4_sw2_ge4", "L4 sw2拥挤>=4(其余门过且>=70)", l4["gate_a1_a4"].fillna(False) & l4["margin_elig"].fillna(False) & (l4["sw2_max_stk"].fillna(0) >= 4) & (l4["mkt_ice_3d_max"].fillna(9) < 3) & (~l4["is_ov_veto"].fillna(True)) & (~l4["b2_veto"].fillna(True)) & (l4["score"] >= 70.0)))
    specs.append(("s_20cm_l4_v11", "L4_ice_ge3", "L4 连冰>=3(其余门过且>=70)", l4["gate_a1_a4"].fillna(False) & l4["margin_elig"].fillna(False) & (l4["sw2_max_stk"].fillna(9) < 4) & (l4["mkt_ice_3d_max"].fillna(0) >= 3) & (~l4["is_ov_veto"].fillna(True)) & (~l4["b2_veto"].fillna(True)) & (l4["score"] >= 70.0)))
    specs.append(("s_20cm_l4_v11", "L4_b2_veto", "L4 B2高估传统医药(其余门过且>=70)", l4["gate_a1_a4"].fillna(False) & l4["margin_elig"].fillna(False) & (l4["sw2_max_stk"].fillna(9) < 4) & (l4["mkt_ice_3d_max"].fillna(9) < 3) & (~l4["is_ov_veto"].fillna(True)) & l4["b2_veto"].fillna(False) & (l4["score"] >= 70.0)))

    # L2 C2 fund8
    l2 = df[df["sid"] == "s_20cm_l2_inst"]
    specs.append(("s_20cm_l2_inst", "L2_C2_fund8", "L2 公募净增>=8(A1..A4过且>=70)", l2["gate_a1_a4"].fillna(False) & (l2["fund_same_chg"].fillna(0) >= 8.0) & (l2["score"] >= 70.0)))

    # 3to4 tox_impair_forecast & A4
    d34 = df[df["sid"] == "s_3to4"]
    specs.append(("s_3to4", "3to4_tox_impair_ge90", "3to4 减值/业绩预告(其余门过且>=90)", d34["can_buy_bmask"].fillna(False) & (~d34["a1_a4_veto"].fillna(True)) & d34["gate_tag"].astype(str).eq("TOX") & d34["tox_impair_forecast"].fillna(False) & (~d34["tox_true_evil"].fillna(True)) & (d34["score"] >= 90.0)))
    specs.append(("s_3to4", "3to4_A4_sp30_ge90", "3to4 A4 30d<=18%(其余门过且>=90)", d34["can_buy_bmask"].fillna(False) & d34["a4_sp30_18"].fillna(False) & (d34["score"] >= 90.0)))

    # 4to5 tox_impair_forecast & hr<12%
    d45 = df[df["sid"] == "s_4to5"]
    specs.append(("s_4to5", "4to5_tox_impair_ge114", "4to5 减值/业绩预告(核心过且>=114)", d45["can_buy"].fillna(False) & d45["core_gate"].fillna(False) & (~d45["d4_blown_pm"].fillna(True)) & (~d45["a1_a4_veto"].fillna(True)) & d45["has_tox_master"].fillna(False) & d45["tox_impair_forecast"].fillna(False) & (~d45["tox_true_evil"].fillna(True)) & (d45["score"] >= 114.0)))
    specs.append(("s_4to5", "4to5_hr_lt12_ge114", "4to5 异动余量<12%(其余门过且>=114)", d45["can_buy"].fillna(False) & d45["core_gate"].fillna(False) & (~d45["d4_blown_pm"].fillna(True)) & (~d45["a1_a4_veto"].fillna(True)) & (~d45["has_tox_master"].fillna(True)) & (d45["hr_pit"].fillna(1.0) < 0.12) & (d45["score"] >= 114.0)))

    rows: list[dict[str, Any]] = []
    for sid, tag, desc, m in specs:
        sub = df.loc[m.index[m]]
        for wn, lo, hi in WINDOWS_5Y:
            w = sub[(sub["buy_date"] >= lo) & (sub["buy_date"] <= hi)]
            sm = summarize_trades(w["net_ret_080"].to_numpy(float) if not w.empty else np.array([]))
            rows.append({"sid": sid, "gate_tag": tag, "desc": desc, "window": wn, **sm})
    return pd.DataFrame(rows)


def _eval_fangong_flips() -> list[dict[str, Any]]:
    fg_dir = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track2_high_fg_tier0"
    for p in (DECAY_DIR := SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm", fg_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import part2_fangong_boundary_slope as p2fg  # noqa: E402
    meta = pickle.load(open(DECAY_CACHE / "meta_cal.pkl", "rb"))
    cal, c300 = meta["cal_5y"], meta["c300"]
    pfg = pickle.load(open(W7_DIR / "_cache/pool_fangong.pkl", "rb"))
    mkt_fg, sub_fg = pfg["mkt"], pfg["sub"].copy()
    sub_fg["_sc0"] = sub_fg["m4_5f_rebuilt"].to_numpy(float)
    _, r80_0, _ = p2fg.build_fangong_baskets(mkt_fg, sub_fg, score_col="_sc0", cal_hi="2026-12-03")
    r80_0["net_ret_080"] = r80_0["net_ret"].astype(float)
    r80_0["net_ret_120"] = (1.0 + r80_0["net_ret_080"]) / 0.992 * 0.988 - 1.0
    bm0 = compute_mtm_single(r80_0, cal, c300, WINDOWS_5Y)

    out = []
    for col in ["fg_amtr20", "fg_sw2_rk", "fg_is_zt_t0", "fg_m4_t0yz", "fg_upsh", "fg_r1_m1"]:
        v = sub_fg[col].to_numpy(float)
        for mtag, mult in [("zero", 0.0), ("flip_-1x", -1.0)]:
            st = sub_fg.copy()
            # Keep active score = sc0 - v + mult * v (if mult=0 -> zero; if mult=-1 -> sign flipped!)
            st["_sc_t"] = st["_sc0"].to_numpy(float) - v + mult * v
            _, r80_v, _ = p2fg.build_fangong_baskets(mkt_fg, st, score_col="_sc_t", cal_hi="2026-12-03")
            r80_v["net_ret_080"] = r80_v["net_ret"].astype(float)
            r80_v["net_ret_120"] = (1.0 + r80_v["net_ret_080"]) / 0.992 * 0.988 - 1.0
            vm = compute_mtm_single(r80_v, cal, c300, WINDOWS_5Y)
            row: dict[str, Any] = {"base_type": "P0", "sid": "s_fangong", "item": col, "kind": "factor", "mode_tag": mtag, "desc": f"反攻 {col} {mtag}", "pool_add_n": 0, "pool_drop_n": 0}
            for wn, _, _ in WINDOWS_5Y:
                row[f"slot_{wn}_n"] = vm[wn]["n"]
                row[f"slot_{wn}_d_nav120%"] = round((vm[wn]["nav120x"] / max(bm0[wn]["nav120x"], 1e-8) - 1.0) * 100.0, 2)
                row[f"slot_{wn}_d_ex2_120%"] = round((vm[wn]["exTop2_120x"] / max(bm0[wn]["exTop2_120x"], 1e-8) - 1.0) * 100.0, 2)
                row[f"slot_{wn}_d_mdd120_pp"] = round(vm[wn]["mdd120%"] - bm0[wn]["mdd120%"], 2)
            out.append(row)
    return out


def main() -> None:
    t0 = time.time()
    full = pd.read_parquet(CACHE_DIR / "w9_full_pools.parquet")
    full = enrich_dir_b_columns(full)
    meta = pickle.load(open(DECAY_CACHE / "meta_cal.pkl", "rb"))
    cal, c300 = meta["cal_5y"], meta["c300"]

    blk_df = _blocked_gate_cohorts(full)
    blk_df.to_csv(OUT_DIR / "w9_dir_b_blocked_gates_audit.csv", index=False)

    rows: list[dict[str, Any]] = []
    sids = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]
    for sid in sids:
        df_s = full[full["sid"] == sid].copy().reset_index(drop=True)
        g0 = df_s["gates_active"].to_numpy(bool)
        sc_cols = ["score", "score_oh3"] if sid in ("s_1to2", "s_3to4", "s_20cm_l1_lowopen") else ["score"]

        for sc_col in sc_cols:
            sc0 = df_s[sc_col].to_numpy(float)
            pass0 = df_s.loc[g0 & (sc0 >= df_s["thr"].to_numpy(float))].copy()
            pk0 = pick_strategy_slot(pass0, sid, use_score_col=sc_col)
            bm0 = compute_mtm_single(pk0, cal, c300, WINDOWS_5Y)
            bkeys0 = {
                wn: {(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in pk0[(pk0["buy_date"] >= lo) & (pk0["buy_date"] <= hi)].itertuples(index=False)}
                if not pk0.empty else set()
                for wn, lo, hi in WINDOWS_5Y
            }

            tests: list[tuple[str, str, str, str, np.ndarray, np.ndarray]] = []
            if sid == "s_1to2":
                v_ap = df_s["f_auc_plate_yz"].fillna(0.0).to_numpy(float)
                tests.append(("f_auc_plate_yz", "factor", "zero", "一进二 敲除f_auc_plate_yz(0)", sc0 - v_ap, g0))
                tests.append(("f_auc_plate_yz", "factor", "flip_opp+15", "一进二 反号f_auc_plate_yz==0加+15", sc0 - v_ap + np.where(v_ap == 0.0, 15.0, 0.0), g0))
                tests.append(("f_auc_plate_yz", "factor", "flip_opp+25", "一进二 反号f_auc_plate_yz==0加+25", sc0 - v_ap + np.where(v_ap == 0.0, 25.0, 0.0), g0))
                v_bt = df_s["f_bon_tp_ht"].fillna(0.0).to_numpy(float)
                tests.append(("f_bon_tp_ht", "factor", "zero", "一进二 敲除f_bon_tp_ht(0)", sc0 - v_bt, g0))
                tests.append(("f_bon_tp_ht", "factor", "flip_opp+15", "一进二 反号f_bon_tp_ht==0加+15", sc0 - v_bt + np.where(v_bt == 0.0, 15.0, 0.0), g0))

            elif sid == "s_2to3":
                for col, bon in [("f_P4_3", 6.0), ("f_P4_3", 10.0)]:
                    v = df_s[col].fillna(0.0).to_numpy(float)
                    if bon == 6.0:
                        tests.append((col, "factor", "zero", f"二进三 敲除{col}(0)", sc0 - v, g0))
                    tests.append((col, "factor", f"flip_opp+{int(bon)}", f"二进三 反号{col}==0加+{int(bon)}", sc0 - v + np.where(v == 0.0, bon, 0.0), g0))
                for col, bon in [("f_P3_2", 5.0), ("f_P3_2", 10.0), ("f_U4", 6.0), ("f_U5", 6.0)]:
                    v = df_s[col].fillna(0.0).to_numpy(float)
                    if not (col == "f_P3_2" and bon == 10.0):
                        tests.append((col, "factor", "zero", f"二进三 敲除负扣分{col}(0)", sc0 - v, g0))
                    tests.append((col, "factor", f"flip_+{int(bon)}", f"二进三 负扣分{col}反号加+{int(bon)}", sc0 - v + np.where(v < 0.0, bon, 0.0), g0))

            elif sid == "s_3to4":
                v_xq = df_s["f_U02_xq4"].fillna(0.0).to_numpy(float)
                tests.append(("f_U02_xq4", "factor", "zero", "三进四 敲除雪球>=4扣15(0)", sc0 - v_xq, g0))
                tests.append(("f_U02_xq4", "factor", "flip_+5", "三进四 雪球>=4反号加+5", sc0 - v_xq + np.where(v_xq < 0.0, 5.0, 0.0), g0))
                tests.append(("f_U02_xq4", "factor", "flip_+10", "三进四 雪球>=4反号加+10", sc0 - v_xq + np.where(v_xq < 0.0, 10.0, 0.0), g0))
                v_reg = df_s["f_T11_ex_reg"].fillna(0.0).to_numpy(float)
                tests.append(("f_T11_ex_reg", "factor", "zero", "三进四 敲除T11监管(0)", sc0 - v_reg, g0))
                tests.append(("f_T11_ex_reg", "factor", "flip_+6", "三进四 T11监管反号加+6", sc0 - v_reg + np.where(v_reg < 0.0, 6.0, 0.0), g0))
                # Hard gates: tox_impair_forecast & A4
                m_imp = df_s["can_buy_bmask"].fillna(False).to_numpy(bool) & (~df_s["a1_a4_veto"].fillna(True).to_numpy(bool)) & df_s["gate_tag"].astype(str).eq("TOX").to_numpy(bool) & df_s["tox_impair_forecast"].fillna(False).to_numpy(bool) & (~df_s["tox_true_evil"].fillna(True).to_numpy(bool))
                tests.append(("gate_tox_impair", "gate", "gate_off+0", "三进四 放行减值/业绩预告(+0)", sc0, g0 | m_imp))
                tests.append(("gate_tox_impair", "gate", "flip_+8", "三进四 减值/业绩预告放行并反加+8", np.where(m_imp, sc0 + 8.0, sc0), g0 | m_imp))
                tests.append(("gate_tox_impair", "gate", "flip_+12", "三进四 减值/业绩预告放行并反加+12", np.where(m_imp, sc0 + 12.0, sc0), g0 | m_imp))
                m_a4 = df_s["can_buy_bmask"].fillna(False).to_numpy(bool) & df_s["gate_tag"].astype(str).str.contains("A18", na=False).to_numpy(bool) & df_s["a4_sp30_18"].fillna(False).to_numpy(bool)
                tests.append(("gate_A4_18", "gate", "gate_off+0", "三进四 放开A4 30d<=18%(+0)", sc0, g0 | m_a4))
                tests.append(("gate_A4_18", "gate", "flip_+8", "三进四 放开A4并反加+8", np.where(m_a4, sc0 + 8.0, sc0), g0 | m_a4))

            elif sid == "s_4to5":
                v_tf = df_s["f45_env_dow_thufri"].fillna(0.0).to_numpy(float)
                tests.append(("f45_env_dow_thufri", "factor", "zero", "四进五 敲除周四五扣分(0)", sc0 - v_tf, g0))
                tests.append(("f45_env_dow_thufri", "factor", "flip_+3", "四进五 周四五反号加+3", sc0 - v_tf + np.where(v_tf < 0.0, 3.0, 0.0), g0))
                v_qs = df_s["f45_lhb_quant_sell_s45"].fillna(0.0).to_numpy(float)
                tests.append(("f45_lhb_quant_sell_s45", "factor", "zero", "四进五 敲除量化卖-2.5(0)", sc0 - v_qs, g0))
                tests.append(("f45_lhb_quant_sell_s45", "factor", "flip_+2.5", "四进五 量化卖反号加+2.5", sc0 - v_qs + np.where(v_qs < 0.0, 2.5, 0.0), g0))
                tests.append(("f45_lhb_quant_sell_s45", "factor", "flip_+5", "四进五 量化卖反号加+5", sc0 - v_qs + np.where(v_qs < 0.0, 5.0, 0.0), g0))
                m_imp45 = df_s["can_buy"].fillna(False).to_numpy(bool) & df_s["core_gate"].fillna(False).to_numpy(bool) & (~df_s["d4_blown_pm"].fillna(True).to_numpy(bool)) & (~df_s["a1_a4_veto"].fillna(True).to_numpy(bool)) & df_s["has_tox_master"].fillna(False).to_numpy(bool) & df_s["tox_impair_forecast"].fillna(False).to_numpy(bool) & (~df_s["tox_true_evil"].fillna(True).to_numpy(bool))
                tests.append(("gate_tox_impair", "gate", "gate_off+0", "四进五 放行减值/业绩预告(+0)", sc0, g0 | m_imp45))
                tests.append(("gate_tox_impair", "gate", "flip_+5", "四进五 减值/业绩预告放行并反加+5", np.where(m_imp45, sc0 + 5.0, sc0), g0 | m_imp45))
                tests.append(("gate_tox_impair", "gate", "flip_+10", "四进五 减值/业绩预告放行并反加+10", np.where(m_imp45, sc0 + 10.0, sc0), g0 | m_imp45))
                m_hr = df_s["can_buy"].fillna(False).to_numpy(bool) & df_s["core_gate"].fillna(False).to_numpy(bool) & (~df_s["d4_blown_pm"].fillna(True).to_numpy(bool)) & (~df_s["a1_a4_veto"].fillna(True).to_numpy(bool)) & (~df_s["has_tox_master"].fillna(True).to_numpy(bool)) & (df_s["hr_pit"].fillna(1.0).to_numpy(float) < 0.12)
                tests.append(("gate_HR12", "gate", "gate_off+0", "四进五 放开HR<12%(+0)", sc0, g0 | m_hr))
                tests.append(("gate_HR12", "gate", "flip_+5", "四进五 放开HR<12%并加+5", np.where(m_hr, sc0 + 5.0, sc0), g0 | m_hr))

            elif sid == "s_high":
                for col, bon in [("f_tech", 4.0), ("f_early_seal", 5.0)]:
                    v = df_s[col].fillna(0.0).to_numpy(float)
                    tests.append((col, "factor", "zero", f"高标 敲除{col}(0)", sc0 - v, g0))
                    tests.append((col, "factor", f"flip_+{int(bon)}", f"高标 {col}反号加+{int(bon)}", sc0 - v + np.where(v < 0.0, bon, 0.0), g0))

            elif sid == "s_20cm_l4_v11":
                c_op = df_s["f_op"].fillna(0.0).to_numpy(float) / SD_L4 * 10.0
                tests.append(("L4_F01_open_gap", "factor", "zero", "L4 敲除F01_open_gap(0)", sc0 - c_op, g0))
                tests.append(("L4_F01_open_gap", "factor", "flip_-1x", "L4 F01_open_gap全反号(-1x)", sc0 - 2.0 * c_op, g0))
                tests.append(("L4_F01_open_gap", "factor", "flip_deep+4", "L4 F01敲除且深低开(f_op<0)加+4", sc0 - c_op + np.where(df_s["f_op"].fillna(0.0).to_numpy(float) < 0.0, 4.0, 0.0), g0))
                c_d3 = df_s["f_dist3"].fillna(0.0).to_numpy(float) / SD_L4 * 10.0
                tests.append(("L4_F03_dist3d30", "factor", "zero", "L4 敲除F03_dist3d30(0)", sc0 - c_d3, g0))
                tests.append(("L4_F03_dist3d30", "factor", "flip_opp+4", "L4 F03敲除且dist3==0加+4", sc0 - c_d3 + np.where(c_d3 == 0.0, 4.0, 0.0), g0))
                tests.append(("L4_F03_dist3d30", "factor", "flip_opp+6", "L4 F03敲除且dist3==0加+6", sc0 - c_d3 + np.where(c_d3 == 0.0, 6.0, 0.0), g0))
                c_yz = df_s["f_yz20_s45"].fillna(0.0).to_numpy(float) / SD_L4 * 10.0
                tests.append(("L4_F08_yizi20", "factor", "zero", "L4 敲除F08_yizi20扣分(0)", sc0 - c_yz, g0))
                tests.append(("L4_F08_yizi20", "factor", "flip_+4", "L4 yizi20>=1反号加+4", sc0 - c_yz + np.where(c_yz < 0.0, 4.0, 0.0), g0))
                # Hard gate F061 non-margin
                m_nm = df_s["gate_a1_a4"].fillna(False).to_numpy(bool) & (df_s["sw2_max_stk"].fillna(9).to_numpy(float) < 4) & (df_s["mkt_ice_3d_max"].fillna(9).to_numpy(float) < 3) & (~df_s["is_ov_veto"].fillna(True).to_numpy(bool)) & (~df_s["b2_veto"].fillna(True).to_numpy(bool)) & (~df_s["margin_elig"].fillna(True).to_numpy(bool))
                tests.append(("gate_F061_non_margin", "gate", "gate_off+0", "L4 拆除F061两融门(非两融+0)", sc0, g0 | m_nm))
                tests.append(("gate_F061_non_margin", "gate", "soft_pen-3", "L4 非两融改软扣分-3", np.where(m_nm, sc0 - 3.0, sc0), g0 | m_nm))
                tests.append(("gate_F061_non_margin", "gate", "flip_+3", "L4 放行非两融并反加+3", np.where(m_nm, sc0 + 3.0, sc0), g0 | m_nm))
                tests.append(("gate_F061_non_margin", "gate", "flip_+5", "L4 放行非两融并反加+5", np.where(m_nm, sc0 + 5.0, sc0), g0 | m_nm))

            elif sid == "s_20cm_l2_inst":
                c_air = df_s["sc_b_air"].fillna(0.0).to_numpy(float) / SD_L2 * 10.0
                tests.append(("L2_B_air", "factor", "zero", "L2 敲除B_air扣分(0)", sc0 - c_air, g0))
                tests.append(("L2_B_air", "factor", "flip_+4", "L2 B_air反号加+4", sc0 - c_air + np.where(c_air < 0.0, 4.0, 0.0), g0))
                c_q1 = df_s["d_quad1"].fillna(0.0).to_numpy(float)
                tests.append(("L2_D_quad1", "factor", "zero", "L2 敲除dQuad1(+6->0)", sc0 - c_q1, g0))
                tests.append(("L2_D_quad1", "factor", "flip_opp+4", "L2 dQuad1==0反加+4", sc0 - c_q1 + np.where(c_q1 == 0.0, 4.0, 0.0), g0))
                m_c2 = df_s["gate_a1_a4"].fillna(False).to_numpy(bool) & (df_s["fund_same_chg"].fillna(0.0).to_numpy(float) >= 8.0)
                tests.append(("gate_L2_C2_fund8", "gate", "gate_off+0", "L2 拆除C2_fund8硬否(+0)", sc0, g0 | m_c2))
                tests.append(("gate_L2_C2_fund8", "gate", "flip_+4", "L2 拆除C2_fund8并反加+4", np.where(m_c2, sc0 + 4.0, sc0), g0 | m_c2))

            elif sid == "s_20cm_l1_lowopen":
                c_siph = df_s["d_p2_siph"].fillna(0.0).to_numpy(float)
                tests.append(("L1_dP2_siph", "factor", "zero", "L1 敲除dP2_siph(0)", sc0 - c_siph, g0))
                tests.append(("L1_dP2_siph", "factor", "flip_-1x", "L1 dP2_siph全反号(-1x)", sc0 - 2.0 * c_siph, g0))
                tests.append(("L1_dP2_siph", "factor", "flip_+3", "L1 dP2_siph<0反号加+3", sc0 - c_siph + np.where(c_siph < 0.0, 3.0, 0.0), g0))
                c_dp1 = df_s["d_p1"].fillna(0.0).to_numpy(float)
                tests.append(("L1_dP1_short", "factor", "zero", "L1 敲除dP1_short(0)", sc0 - c_dp1, g0))
                tests.append(("L1_dP1_short", "factor", "flip_-1x", "L1 dP1_short全反号(-1x)", sc0 - 2.0 * c_dp1, g0))

            for iname, kind, mtag, desc, scn, gn in tests:
                rows.append(eval_dir_b_variant(df_s, sid, iname, kind, mtag, desc, scn, gn, sc_col, bm0, bkeys0, cal, c300))

    rows.extend(_eval_fangong_flips())
    out = pd.DataFrame(rows)
    if "add_5Y_pval" in out.columns:
        out["bh_fdr_add_5y"] = bh_fdr(out["add_5Y_pval"].fillna(1.0).to_numpy(float))
    out.to_csv(OUT_DIR / "w9_dir_b_factor_gate_flips.csv", index=False)

    print(f"[Step 3 DONE in {time.time()-t0:.1f}s | rows={len(out)} | blk_rows={len(blk_df)}]", flush=True)
    print("\n=== Key Blocked Gate Cohorts (5Y / IS / OOS) ===")
    b5 = blk_df[blk_df["window"].isin(["IS_21_24", "OOS_25_26", "5Y"])]
    print(b5[["sid", "gate_tag", "window", "n", "wr120%", "avg120%", "exTop2_avg120%", "l8_80%"]].to_string(index=False))
    print("\n=== Direction B: Sign-Flip vs Zeroing (IS & OOS slot delta) ===")
    cols_s = ["base_type", "sid", "item", "mode_tag", "pool_add_n", "pool_drop_n", "slot_IS_21_24_d_nav120%", "slot_OOS_25_26_d_nav120%", "slot_5Y_d_nav120%", "slot_5Y_d_ex2_120%"]
    print(out[[c for c in cols_s if c in out.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
