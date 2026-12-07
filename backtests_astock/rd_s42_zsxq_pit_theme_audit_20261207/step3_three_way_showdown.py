#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_three_way_showdown.py — Buwen weighted-concept + 3-way (SW vs ZSXQ-Weighted vs KPL) showdown across all S4.2 legs."""
from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
from _pit_zsxq_lib import ZsxqPitLookup  # noqa: E402
from _three_way_theme_lib import ThreeWayThemeEngine  # noqa: E402
from step1a_20cm_audit import eval_daily_pick  # noqa: E402
from step1b_ladder_and_dual_audit import eval_ladder_daily  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
B2_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204/_cache/leg_audit_cache.pkl"
B1_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl"
S41_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s41_11strat_collision_matrix_20261204/_cache/s41_11strat_datasets.pkl"

RE_TRAD = re.compile(r"石油|石化|煤炭|化工|钢铁|电力|公用|燃气|水务|银行|保险|地产|房地产|建筑|建材|水泥|农林|食品|白酒|纺织|服装|商贸|零售|交运|物流|航运|港口|机场|黄金|贵金属|采掘|基础化工|石油石化|交通运输|商贸零售|农林牧渔")
RE_BIO = re.compile(r"医药|生物|医疗")


def eval_pool(df: pd.DataFrame, keep: np.ndarray, sc: np.ndarray, thr: float, rc: str) -> dict:
    sub = df.copy()
    sub["__sc"] = sc
    return eval_daily_pick(sub, "__sc", rc, keep, thr=thr)


def role_summary(df: pd.DataFrame, rc: str, label: str) -> list[dict]:
    rows = []
    for role in ["A_MainResonance", "B_PureCoreNonHot", "C_SideConceptHype", "D_Scattered", "E_ZeroZSXQ"]:
        m = (df["z_role"] == role).values
        d_r = df.loc[m & (df["dt_s"] < "2026-01-01"), rc].dropna().astype(float).values
        o_r = df.loc[m & (df["dt_s"] >= "2026-01-01"), rc].dropna().astype(float).values
        rows.append({
            "leg": label, "role": role,
            "dev_n": len(d_r), "dev_wr": round(float((d_r > 0).mean() * 100), 1) if len(d_r) else 0.0,
            "dev_avg": round(float(d_r.mean() * 100), 2) if len(d_r) else 0.0,
            "oos_n": len(o_r), "oos_wr": round(float((o_r > 0).mean() * 100), 1) if len(o_r) else 0.0,
            "oos_avg": round(float(o_r.mean() * 100), 2) if len(o_r) else 0.0,
        })
    return rows


def tax_spread_row(df: pd.DataFrame, rc: str, leg: str, tax: str, m_hit: np.ndarray) -> dict:
    d_m = (df["dt_s"] < "2026-01-01").values
    o_m = (df["dt_s"] >= "2026-01-01").values
    dh, dn = df.loc[d_m & m_hit, rc].dropna().values, df.loc[d_m & (~m_hit), rc].dropna().values
    oh, on = df.loc[o_m & m_hit, rc].dropna().values, df.loc[o_m & (~m_hit), rc].dropna().values
    return {
        "leg": leg, "taxonomy": tax,
        "dev_hit_n": len(dh), "dev_hit_avg": round(float(dh.mean() * 100), 2) if len(dh) else 0.0,
        "dev_no_avg": round(float(dn.mean() * 100), 2) if len(dn) else 0.0,
        "dev_spread": round(float((dh.mean() - dn.mean()) * 100), 2) if (len(dh) and len(dn)) else 0.0,
        "oos_hit_n": len(oh), "oos_hit_avg": round(float(oh.mean() * 100), 2) if len(oh) else 0.0,
        "oos_no_avg": round(float(on.mean() * 100), 2) if len(on) else 0.0,
        "oos_spread": round(float((oh.mean() - on.mean()) * 100), 2) if (len(oh) and len(on)) else 0.0,
    }


def run_20cm(eng: ThreeWayThemeEngine, lut: ZsxqPitLookup, b2: dict, c1k_below_pit: dict) -> tuple[list[dict], list[dict], list[dict]]:
    res_rows, role_rows, spread_rows = [], [], []
    re_trad = re.compile(r"建材|家居|装饰|食品|饮料|纺织|服装|农业|畜牧|养殖|零售|百货|商贸|地产|物业|煤炭|钢铁|水泥|水务|环保|燃气|旅游|酒店|餐饮|影视|传媒")
    re_bio = re.compile(r"生物|基因|医药|制药|医疗|药业|康泰|诊断|疫苗")
    for leg_name, ret_col, use_ov in [
        ("L4_V11_DeepOpen", "v11_4b_ret_030", True),
        ("L2_Inst", "simp_ret_030", False),
        ("L1_LowOpen", "s4_ret_030", True),
    ]:
        dfx = b2["leg_feat_dfs"][leg_name].copy()
        dfx["dt_s"] = dfx["dt"].astype(str).str[:10]
        dfx["c6"] = dfx["c6"].astype(str).str.zfill(6)
        dfx = dfx[dfx["dt_s"] >= "2025-02-14"].reset_index(drop=True)
        dfx = eng.attach(dfx, "dt_s", "c6")
        dfx["c1k_below"] = dfx["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
        if leg_name == "L4_V11_DeepOpen":
            nm_s = dfx["name"].astype(str) if "name" in dfx.columns else pd.Series("", index=dfx.index)
            fc_s = dfx["fund_cnt"].fillna(0).astype(float) if "fund_cnt" in dfx.columns else pd.Series(0.0, index=dfx.index)
            b2_ok = (~(nm_s.str.contains(re_trad, regex=True) | (nm_s.str.contains(re_bio, regex=True) & (fc_s < 15)))).values
            b1_pen = np.minimum(8.0, 4.0 * dfx["b1_250"].fillna(0.0).values) if "b1_250" in dfx.columns else 0.0
            sc = dfx["score_uni"].astype(float).values - b1_pen
            km = b2_ok & (~(dfx["c1k_below"] & dfx["c6"].isin(lut.old_overseas))).values
        elif leg_name == "L1_LowOpen":
            b2_ok = np.ones(len(dfx), bool)
            sc = dfx["score_uni"].astype(float).values
            km = (~(dfx["c1k_below"] & dfx["c6"].isin(lut.old_overseas))).values
        else:
            b2_ok = np.ones(len(dfx), bool)
            sc = dfx["score_uni"].astype(float).values
            km = np.ones(len(dfx), bool)
        dfx["__base_sc"] = sc
        bp = dfx[km & (sc >= 70.0) & dfx[ret_col].notna()].sort_values(["dt_s", "__base_sc"], ascending=[True, False]).drop_duplicates("dt_s")
        role_rows.extend(role_summary(bp, ret_col, leg_name))
        for tn, mh in [
            ("SW2_Top3Hot", bp["sw2_top3"].values),
            ("ZSXQ_Top1Hot", bp["z_top1_hot"].values),
            ("ZSXQ_WeightedHot>=2", (bp["z_w_hot"] >= 2.0).values),
            ("ZSXQ_PureCore_w1>=55", (bp["z_w1"] >= 0.55).values),
            ("ZSXQ_SideHype", (bp["z_role"] == "C_SideConceptHype").values),
            ("KPL_YestTop3", bp["kpl_yest_top3"].values),
            ("KPL_60dTop1Hot", bp["kpl_60d_top1_hot"].values),
        ]:
            spread_rows.append(tax_spread_row(bp, ret_col, leg_name, tn, mh))
        vlist = [
            ("M0_Base", km, sc),
            ("G3_SW2_Top3_+4", km, sc + np.where(dfx["sw2_top3"], 4.0, 0.0)),
            ("G4_ZSXQ_WgtHot_+4", km, sc + np.where(dfx["z_w_hot"] >= 2.0, 4.0, 0.0)),
            ("G5_ZSXQ_PureCore_+4", km, sc + np.where(dfx["z_w1"] >= 0.55, 4.0, 0.0)),
            ("G6_ZSXQ_RoleA_+4", km, sc + np.where(dfx["z_role"] == "A_MainResonance", 4.0, 0.0)),
            ("G7_ZSXQ_RoleC_+4", km, sc + np.where(dfx["z_role"] == "C_SideConceptHype", 4.0, 0.0)),
            ("G8_KPL_YestTop3_+4", km, sc + np.where(dfx["kpl_yest_top3"], 4.0, 0.0)),
            ("G9_KPL_60dHot_+4", km, sc + np.where(dfx["kpl_60d_top1_hot"], 4.0, 0.0)),
        ]
        if use_ov:
            vlist.insert(1, ("G1_OvCore_w>=45", b2_ok & (~(dfx["c1k_below"] & (dfx["c6"].isin(lut.old_overseas) | (dfx["z_w_ov"] >= 0.45)))).values, sc))
            vlist.insert(2, ("G2_OvCore_w>=60", b2_ok & (~(dfx["c1k_below"] & (dfx["c6"].isin(lut.old_overseas) | (dfx["z_w_ov"] >= 0.60)))).values, sc))
        for vn, k_use, s_use in vlist:
            st = eval_pool(dfx, k_use, s_use, 70.0, ret_col)
            st.update({"leg": leg_name, "variant": vn})
            res_rows.append(st)
    return res_rows, role_rows, spread_rows


def run_ladder_and_extra(eng: ThreeWayThemeEngine, b1: dict, b41: dict, c1k_below_pit: dict) -> tuple[list[dict], list[dict], list[dict]]:
    res_rows, role_rows, spread_rows = [], [], []
    # 1to2
    d1 = b1["pools"]["1to2"]["df_5y"].copy()
    d1["dt_s"] = d1["buy_date"].astype(str).str[:10]
    d1["c6"] = d1["code"].astype(str).str.zfill(6)
    d1 = d1[(d1["dt_s"] >= "2025-02-14") & d1["sim_ok"].astype(bool)].reset_index(drop=True)
    d1 = eng.attach(d1, "dt_s", "c6")
    d1["base_sc"] = d1["v20_score"].astype(float)
    d1["thr_eff"] = np.where(d1["is_pass_official"].astype(bool), np.minimum(d1["base_sc"], 304.8), 304.8)
    bk1 = np.ones(len(d1), bool)
    sc_off = np.where(d1["is_pass_official"], d1["base_sc"], -999.0)
    bp12 = d1[d1["is_pass_official"].astype(bool) & d1["net_ret"].notna()].sort_values(["dt_s", "base_sc"], ascending=[True, False]).drop_duplicates("dt_s")
    role_rows.extend(role_summary(bp12, "net_ret", "1to2"))
    for tn, mh in [
        ("SW2_Top3Hot", bp12["sw2_top3"].values),
        ("ZSXQ_Top1Hot", bp12["z_top1_hot"].values),
        ("ZSXQ_WeightedHot>=2", (bp12["z_w_hot"] >= 2.0).values),
        ("ZSXQ_PureCore_w1>=55", (bp12["z_w1"] >= 0.55).values),
        ("ZSXQ_SideHype", (bp12["z_role"] == "C_SideConceptHype").values),
        ("KPL_YestTop3", bp12["kpl_yest_top3"].values),
        ("KPL_60dTop1Hot", bp12["kpl_60d_top1_hot"].values),
    ]:
        spread_rows.append(tax_spread_row(bp12, "net_ret", "1to2", tn, mh))
    for vn, s_use, k_use in [
        ("M0_Base", sc_off, bk1),
        ("G3_SW2_Top3_Filter", sc_off, d1["sw2_top3"].values),
        ("G4_ZSXQ_WgtHot_Filter", sc_off, (d1["z_w_hot"] >= 2.0).values),
        ("G5_ZSXQ_NoZero", sc_off, (d1["z_tot_cnt"] > 0).values),
        ("G6_ZSXQ_RoleAC_Boost", d1["base_sc"].values + np.where(d1["z_role"].isin(["A_MainResonance", "C_SideConceptHype"]), 15.0, 0.0), bk1),
        ("G7_KPL_YestTop3_Boost", d1["base_sc"].values + np.where(d1["kpl_yest_top3"], 15.0, 0.0), bk1),
        ("G8_KPL_YestTop3_Filter", sc_off, d1["kpl_yest_top3"].values),
        ("G9_KPL_60dHot_Filter", sc_off, d1["kpl_60d_top1_hot"].values),
    ]:
        d1["__sc"] = s_use
        st = eval_ladder_daily(d1, "dt_s", "__sc", "thr_eff", "net_ret", k_use)
        st.update({"leg": "1to2", "variant": vn})
        res_rows.append(st)

    # 2to3, 3to4, 4to5
    for k in ["2to3", "3to4", "4to5"]:
        dk = b1["pools"][k]["df_all"].copy()
        dk["dt_s"] = dk["dt"].astype(str).str[:10]
        dk["c6"] = dk["c6"].astype(str).str.zfill(6)
        dk = dk[(dk["dt_s"] >= "2025-02-14") & (~dk["is_untrig"].astype(bool))].reset_index(drop=True)
        dk = eng.attach(dk, "dt_s", "c6")
        bm = dk["base_mask"].astype(bool).values
        sc = dk["score"].astype(float).values
        bp = dk[bm & (sc >= dk["thr_eff"]) & dk["net_ret_030"].notna()].sort_values(["dt_s", "score"], ascending=[True, False]).drop_duplicates("dt_s")
        role_rows.extend(role_summary(bp, "net_ret_030", k))
        for tn, mh in [
            ("SW2_Top3Hot", bp["sw2_top3"].values),
            ("ZSXQ_Top1Hot", bp["z_top1_hot"].values),
            ("ZSXQ_WeightedHot>=2", (bp["z_w_hot"] >= 2.0).values),
            ("ZSXQ_PureCore_w1>=55", (bp["z_w1"] >= 0.55).values),
            ("ZSXQ_SideHype", (bp["z_role"] == "C_SideConceptHype").values),
            ("KPL_YestTop3", bp["kpl_yest_top3"].values),
            ("KPL_60dTop1Hot", bp["kpl_60d_top1_hot"].values),
        ]:
            spread_rows.append(tax_spread_row(bp, "net_ret_030", k, tn, mh))
        for vn, s_use, k_use in [
            ("M0_Base", sc, bm),
            ("G3_SW2_Top3_+5", sc + np.where(dk["sw2_top3"], 5.0, 0.0), bm),
            ("G4_ZSXQ_WgtHot_+5", sc + np.where(dk["z_w_hot"] >= 2.0, 5.0, 0.0), bm),
            ("G5_ZSXQ_PureCore_+5", sc + np.where(dk["z_w1"] >= 0.55, 5.0, 0.0), bm),
            ("G6_ZSXQ_RoleA_+5", sc + np.where(dk["z_role"] == "A_MainResonance", 5.0, 0.0), bm),
            ("G7_ZSXQ_RoleC_+5", sc + np.where(dk["z_role"] == "C_SideConceptHype", 5.0, 0.0), bm),
            ("G8_KPL_YestTop3_+5", sc + np.where(dk["kpl_yest_top3"], 5.0, 0.0), bm),
            ("G9_KPL_60dHot_+5", sc + np.where(dk["kpl_60d_top1_hot"], 5.0, 0.0), bm),
            ("G10_KPL_YestTop3_Filter", sc, bm & dk["kpl_yest_top3"].values),
        ]:
            dk["__sc"] = s_use
            st = eval_ladder_daily(dk, "dt_s", "__sc", "thr_eff", "net_ret_030", k_use)
            st.update({"leg": k, "variant": vn})
            res_rows.append(st)

    df30_9 = b41["df30_9"].copy()
    for lbl_k, sub_in, rc in [
        ("s_high", df30_9[df30_9["strategy"] == "high"].copy(), "net_ret"),
        ("s_5ban", b41["df_5b"][(b41["df_5b"]["mkt"] == "SZ") & (b41["df_5b"]["yizi_cnt_5b"].fillna(0) < 3)].copy(), "net_ret_030" if "net_ret_030" in b41["df_5b"].columns else "net_ret"),
        ("s_duli_20cm", b41["df_d20"].copy(), "net_ret_030" if "net_ret_030" in b41["df_d20"].columns else "net_ret"),
    ]:
        sub_in["dt_s"] = sub_in["buy_date"].astype(str).str[:10]
        sub_in = sub_in[sub_in["dt_s"] >= "2025-02-14"].reset_index(drop=True)
        sub_in = eng.attach(sub_in, "dt_s", "code6")
        role_rows.extend(role_summary(sub_in, rc, lbl_k))
    return res_rows, role_rows, spread_rows


def main():
    eng = ThreeWayThemeEngine()
    lut = ZsxqPitLookup()
    b2 = pickle.load(open(B2_PATH, "rb"))
    b1 = pickle.load(open(B1_PATH, "rb"))
    b41 = pickle.load(open(S41_PATH, "rb"))
    cal = [str(x)[:10] for x in b1["cal"]]
    p1k = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(b1["c1k"], dtype=float))), index=cal)
    c1k_below_pit = (p1k < p1k.rolling(20).mean()).shift(1).fillna(False).to_dict()

    r20, rl20, sp20 = run_20cm(eng, lut, b2, c1k_below_pit)
    r10, rl10, sp10 = run_ladder_and_extra(eng, b1, b41, c1k_below_pit)
    pd.DataFrame(r20 + r10).to_csv(DIR / "part3_threeway_variants.csv", index=False)
    pd.DataFrame(rl20 + rl10).to_csv(DIR / "part3_role_breakdown.csv", index=False)
    pd.DataFrame(sp20 + sp10).to_csv(DIR / "part3_taxonomy_spreads.csv", index=False)

    # Compact console summary <= 3KB
    dfv = pd.DataFrame(r20 + r10)
    print("=== DUAL-POSITIVE CANDIDATES (DEV_x80 > M0 AND OOS_x80 > M0) ===")
    for leg, g in dfv.groupby("leg", sort=False):
        m0 = g[g["variant"] == "M0_Base"].iloc[0]
        wins = g[(g["variant"] != "M0_Base") & (g["dev_x80"] > m0["dev_x80"]) & (g["oos_x80"] > m0["oos_x80"])]
        print(f"[{leg}] M0: DEV {m0['dev_n']}t {m0['dev_x30']:.2f}x(80bp {m0['dev_x80']:.2f}x) | OOS {m0['oos_n']}t {m0['oos_x30']:.2f}x(80bp {m0['oos_x80']:.2f}x) -> dual-pos: {len(wins)}")
        for r in wins.itertuples():
            print(f"   WIN {r.variant:22s}: DEV {r.dev_n}t {r.dev_x30:.2f}x({r.dev_x80:.2f}x) | OOS {r.oos_n}t {r.oos_x30:.2f}x({r.oos_x80:.2f}x)")


if __name__ == "__main__":
    main()
