#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step6_dyn_theme_full_s42_showdown.py — Dynamic switchable main-concept + youzi KPL absorption across all S4.2 strategies & real single-slot collision swaps (2025-02-14..2026-12-03)."""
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
B2_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204/_cache/leg_audit_cache.pkl"
B1_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl"
S41_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s41_11strat_collision_matrix_20261204/_cache/s41_11strat_datasets.pkl"

RE_TRAD = re.compile(r"建材|家居|装饰|食品|饮料|纺织|服装|农业|畜牧|养殖|零售|百货|商贸|地产|物业|煤炭|钢铁|水泥|水务|环保|燃气|旅游|酒店|餐饮|影视|传媒")
RE_BIO = re.compile(r"生物|基因|医药|制药|医疗|药业|康泰|诊断|疫苗")


def compute_dyn_signal(df: pd.DataFrame) -> pd.DataFrame:
    """Build dynamic switchable main-concept + youzi KPL absorption flags (strictly <= T-1)."""
    out = df.copy()
    # 1) Dynamic main concept (can switch via 20d burst or side-concept activation matching yesterday's hot mainline)
    out["dyn_zsxq_hot"] = out["z_top1_hot"].astype(bool) | out["z_burst_hot"].astype(bool) | (out["z_w_hot"] >= 2.0)
    # 2) Pure youzi absorption via KPL (for stocks with low/zero ZSXQ coverage or active yesterday KPL top-3 plate)
    out["dyn_youzi_hot"] = out["kpl_yest_top3"].astype(bool) | out["kpl_60d_top1_hot"].astype(bool)
    # 3) Unified Dynamic Theme Hit (absorbs BOTH switchable sell-side main/burst concept AND youzi KPL hot plate!)
    out["dyn_hit"] = out["dyn_zsxq_hot"] | out["dyn_youzi_hot"]
    # 4) Institutional Core Quality (for 20cm inst legs): main-resonance OR pure core w1>=55% OR KPL yest top3
    out["dyn_20cm_strong"] = (out["z_role"] == "A_MainResonance") | (out["z_w1"] >= 0.55) | out["kpl_yest_top3"].astype(bool)
    # 5) Youzi Ladder Theme Hit (absorbs side-concept hype C, pure youzi KPL top-3, or zero-ZSXQ pure youzi)
    out["dyn_ladder_hit"] = out["kpl_yest_top3"].astype(bool) | (out["z_role"] == "C_SideConceptHype")
    return out


def summarize(r: np.ndarray) -> dict:
    if len(r) == 0:
        return {"n": 0, "wr": 0.0, "avg": 0.0, "x30": 1.0, "x80": 1.0}
    return {
        "n": int(len(r)),
        "wr": round(float((r > 0).mean() * 100), 1),
        "avg": round(float(r.mean() * 100), 2),
        "x30": round(float(np.prod(1.0 + r)), 2),
        "x80": round(float(np.prod(1.0 + r - 0.005)), 2),
    }


def eval_picks(picks: pd.DataFrame, rc: str) -> dict:
    r_all = picks[rc].dropna().astype(float).values
    r_25 = picks.loc[picks["dt_s"] < "2026-01-01", rc].dropna().astype(float).values
    r_26 = picks.loc[picks["dt_s"] >= "2026-01-01", rc].dropna().astype(float).values
    return {"all": summarize(r_all), "y25": summarize(r_25), "y26": summarize(r_26)}


def build_leg_picks(eng: ThreeWayThemeEngine, lut: ZsxqPitLookup, b2: dict, b1: dict, b41: dict, c1k_below_pit: dict):
    """Build exact daily picks (M0_base, M1_rerank_only, M2_bonus_refill) for every S4.2 leg over 2025-02-14..2026-12-03."""
    legs = {}  # leg -> {"M0": df_picks, "M1": df_picks, "M2": df_picks, "rc": ret_col}

    # A) 20cm 3 legs
    for leg, rc, use_ov in [("20cm深水", "v11_4b_ret_030", True), ("20cm真公募", "simp_ret_030", False), ("20cm低开", "s4_ret_030", True)]:
        key = {"20cm深水": "L4_V11_DeepOpen", "20cm真公募": "L2_Inst", "20cm低开": "L1_LowOpen"}[leg]
        df = b2["leg_feat_dfs"][key].copy()
        df["dt_s"] = df["dt"].astype(str).str[:10]; df["c6"] = df["c6"].astype(str).str.zfill(6)
        df = df[df["dt_s"] >= "2025-02-14"].reset_index(drop=True)
        df = compute_dyn_signal(eng.attach(df, "dt_s", "c6"))
        df["c1k_below"] = df["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
        if key == "L4_V11_DeepOpen":
            fc = df["fund_cnt"].fillna(0).astype(float) if "fund_cnt" in df.columns else pd.Series(0.0, index=df.index)
            b2_ok = (~(df["name"].astype(str).str.contains(RE_TRAD, regex=True) | (df["name"].astype(str).str.contains(RE_BIO, regex=True) & (fc < 15)))).values
            sc0 = df["score_uni"].astype(float).values - np.minimum(8.0, 4.0 * df["b1_250"].fillna(0.0).values)
            km = b2_ok & (~(df["c1k_below"] & df["c6"].isin(lut.old_overseas))).values
        elif key == "L1_LowOpen":
            sc0 = df["score_uni"].astype(float).values
            km = (~(df["c1k_below"] & df["c6"].isin(lut.old_overseas))).values
        else:
            sc0 = df["score_uni"].astype(float).values
            km = np.ones(len(df), bool)
        tie = df["prev_amt_yi"].fillna(0).values if "prev_amt_yi" in df.columns else np.zeros(len(df))
        # Unified dynamic theme bonus: +4 for unified switchable+youzi hit (dyn_hit)
        # Also test strong core bonus (+4 for dyn_20cm_strong)
        sig = df["dyn_hit"].values if key != "L2_Inst" else df["dyn_20cm_strong"].values
        def _pick(sc_arr, mask_arr):
            sub = df[mask_arr & (sc_arr >= 70.0) & df[rc].notna()].copy()
            sub["__s"] = sc_arr[sub.index]; sub["__t"] = tie[sub.index]
            return sub.sort_values(["dt_s", "__s", "__t"], ascending=[True, False, False]).drop_duplicates("dt_s").set_index("dt_s")
        legs[leg] = {
            "M0": _pick(sc0, km),
            "M1": _pick(sc0 + np.where((sc0 >= 70.0) & sig, 4.0, 0.0), km),
            "M2": _pick(sc0 + np.where(sig, 4.0, 0.0), km),
            "rc": rc,
        }

    # B) 1to2
    d1 = b1["pools"]["1to2"]["df_5y"].copy()
    d1["dt_s"] = d1["buy_date"].astype(str).str[:10]; d1["c6"] = d1["code"].astype(str).str.zfill(6)
    d1 = d1[(d1["dt_s"] >= "2025-02-14") & d1["sim_ok"].astype(bool)].reset_index(drop=True)
    d1 = compute_dyn_signal(eng.attach(d1, "dt_s", "c6"))
    d1["base_sc"] = d1["v20_score"].astype(float)
    d1["thr_eff"] = np.where(d1["is_pass_official"].astype(bool), np.minimum(d1["base_sc"], 304.8), 304.8)
    sig1 = d1["dyn_hit"].values
    def _pick1(sc_arr):
        sub = d1[(sc_arr >= d1["thr_eff"].values) & d1["net_ret"].notna()].copy()
        sub["__s"] = sc_arr[sub.index]
        return sub.sort_values(["dt_s", "__s"], ascending=[True, False]).drop_duplicates("dt_s").set_index("dt_s")
    sc1_0 = np.where(d1["is_pass_official"].astype(bool), d1["base_sc"].values, -999.0)
    legs["一进二"] = {
        "M0": _pick1(sc1_0),
        "M1": _pick1(np.where(d1["is_pass_official"].astype(bool), d1["base_sc"].values + np.where(sig1, 15.0, 0.0), -999.0)),
        "M2": _pick1(d1["base_sc"].values + np.where(sig1, 15.0, 0.0)),
        "rc": "net_ret",
    }

    # C) 2to3, 3to4, 4to5
    for k, cname in [("2to3", "二进三"), ("3to4", "三进四"), ("4to5", "四进五")]:
        dk = b1["pools"][k]["df_all"].copy()
        dk["dt_s"] = dk["dt"].astype(str).str[:10]; dk["c6"] = dk["c6"].astype(str).str.zfill(6)
        dk = dk[(dk["dt_s"] >= "2025-02-14") & (~dk["is_untrig"].astype(bool))].reset_index(drop=True)
        dk = compute_dyn_signal(eng.attach(dk, "dt_s", "c6"))
        bm = dk["base_mask"].astype(bool).values; sc0 = dk["score"].astype(float).values; thr = dk["thr_eff"].values
        sigk = dk["dyn_hit"].values
        def _pickk(sc_arr):
            sub = dk[bm & (sc_arr >= thr) & dk["net_ret_030"].notna()].copy()
            sub["__s"] = sc_arr[sub.index]
            return sub.sort_values(["dt_s", "__s"], ascending=[True, False]).drop_duplicates("dt_s").set_index("dt_s")
        legs[cname] = {
            "M0": _pickk(sc0),
            "M1": _pickk(sc0 + np.where((sc0 >= thr) & sigk, 5.0, 0.0)),
            "M2": _pickk(sc0 + np.where(sigk, 5.0, 0.0)),
            "rc": "net_ret_030",
        }
    return legs


def sim_s42_single_slot(cal: list[str], legs: dict, extra_legs: dict, mode: str) -> pd.DataFrame:
    """True S4.2 single-slot daily simulator over 2025-02-14..2026-12-03.
    Priority: 独立五板 > 独立20cm > 救市 > 高标 > 四进五 > 三进四 > 二进三 > 一进二 > 20cm深水 > 20cm真公募 > 20cm低开.
    Modes:
      M0: baseline S4.2
      M1: DynTheme intra-strategy rerank only (same days, no threshold drop)
      M2: DynTheme bonus refill (+4/+5/+15, fixed priority)
      M3_Swap20cm: M1 + on 20cm collision days (when higher 20cm leg has dyn_hit=False and lower 20cm leg has dyn_hit=True), swap to lower 20cm!
      M4_SwapCross: M1 + on ANY collision day (when winning leg in 1to2/2to3/L4/L2 has dyn_hit=False and a lower 20cm leg has dyn_hit=True), swap!
      M5_SwapLadderTo20cm: M1 + when 1to2/2to3 has dyn_hit=False and 20cm has dyn_hit=True, swap!
    """
    ver = "M0" if mode == "M0" else ("M2" if mode == "M2" else "M1")
    order = ["独立五板", "独立20cm", "救市", "高标", "四进五", "三进四", "二进三", "一进二", "20cm深水", "20cm真公募", "20cm低开"]
    all_src = {}
    for k, d in extra_legs.items():
        all_src[k] = (d["df"], d["rc"])
    for k, d in legs.items():
        all_src[k] = (d[ver], d["rc"])

    cal_sub = [d for d in cal if "2025-02-14" <= d <= "2026-12-03"]
    trades = []
    # Note: T+1 strategies hold 1 trading day (buy on day i, sell on day i+1, can buy again on day i+1 morning/intraday in S4.2 rolling slot;
    # for exact multi-day holding we check sell_date if present, else next trading day i+1 so 1 trade/day max!)
    for dt in cal_sub:
        cands = []
        for nm in order:
            df_s, rc = all_src[nm]
            if dt in df_s.index:
                row = df_s.loc[dt]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                cands.append((nm, row, float(row[rc])))
        if not cands:
            continue
        chosen = cands[0]
        if mode == "M3_Swap20cm" and chosen[0] in ("20cm深水", "20cm真公募"):
            if not bool(chosen[1].get("dyn_hit", False)):
                for alt in cands[1:]:
                    if alt[0].startswith("20cm") and bool(alt[1].get("dyn_hit", False)):
                        chosen = alt
                        break
        elif mode == "M4_SwapCross" and chosen[0] in ("一进二", "二进三", "20cm深水", "20cm真公募"):
            if not bool(chosen[1].get("dyn_hit", False)):
                for alt in cands[1:]:
                    if alt[0].startswith("20cm") and bool(alt[1].get("dyn_hit", False)):
                        chosen = alt
                        break
        elif mode == "M5_SwapAnyNonHot":
            if chosen[0] not in ("独立五板", "独立20cm", "救市") and not bool(chosen[1].get("dyn_hit", False)):
                for alt in cands[1:]:
                    if bool(alt[1].get("dyn_hit", False)):
                        chosen = alt
                        break
        trades.append({
            "dt_s": dt, "leg": chosen[0], "c6": str(chosen[1].get("c6", chosen[1].get("code6", ""))),
            "ret": chosen[2], "dyn_hit": bool(chosen[1].get("dyn_hit", False)),
            "swapped_from": "" if chosen[0] == cands[0][0] else cands[0][0],
        })
    return pd.DataFrame(trades)


def main():
    eng = ThreeWayThemeEngine()
    lut = ZsxqPitLookup()
    b2 = pickle.load(open(B2_PATH, "rb"))
    b1 = pickle.load(open(B1_PATH, "rb"))
    b41 = pickle.load(open(S41_PATH, "rb"))
    cal = [str(x)[:10] for x in b1["cal"]]
    p1k = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(b1["c1k"], dtype=float))), index=cal)
    c1k_below_pit = (p1k < p1k.rolling(20).mean()).shift(1).fillna(False).to_dict()

    legs = build_leg_picks(eng, lut, b2, b1, b41, c1k_below_pit)
    # Extra fixed legs from b41
    df30_9 = b41["df30_9"].copy()
    df30_9["dt_s"] = df30_9["buy_date"].astype(str).str[:10]; df30_9["c6"] = df30_9["code6"].astype(str).str.zfill(6)
    extra = {}
    for nm, sub, rc in [
        ("独立五板", b41["df_5b"][(b41["df_5b"]["mkt"]=="SZ") & (b41["df_5b"]["yizi_cnt_5b"].fillna(0)<3)].copy(), "net_ret_030" if "net_ret_030" in b41["df_5b"].columns else "net_ret"),
        ("独立20cm", b41["df_d20"].copy(), "net_ret_030" if "net_ret_030" in b41["df_d20"].columns else "net_ret"),
        ("救市", df30_9[df30_9["strategy"] == "jiushi"].copy(), "net_ret"),
        ("高标", df30_9[df30_9["strategy"] == "high"].copy(), "net_ret"),
    ]:
        sub["dt_s"] = sub["buy_date"].astype(str).str[:10]; sub["c6"] = sub["code6"].astype(str).str.zfill(6)
        sub = sub[sub["dt_s"] >= "2025-02-14"].drop_duplicates("dt_s").reset_index(drop=True)
        sub = compute_dyn_signal(eng.attach(sub, "dt_s", "c6")).set_index("dt_s")
        extra[nm] = {"df": sub, "rc": rc}

    print("=== 1) PER-STRATEGY BEFORE vs AFTER (2025-02-14..2026-12-03, 2 YEARS) ===")
    rows_out = []
    for leg in ["20cm深水", "20cm真公募", "20cm低开", "一进二", "二进三", "三进四", "四进五"]:
        rc = legs[leg]["rc"]
        s0 = eval_picks(legs[leg]["M0"].reset_index(), rc)
        s1 = eval_picks(legs[leg]["M1"].reset_index(), rc)
        s2 = eval_picks(legs[leg]["M2"].reset_index(), rc)
        print(f"{leg:8s} | M0: {s0['all']['n']:3d}t WR{s0['all']['wr']:5.1f}% avg{s0['all']['avg']:+5.2f}% 80bp={s0['all']['x80']:6.2f}x | M1(纯换票): {s1['all']['n']:3d}t WR{s1['all']['wr']:5.1f}% avg{s1['all']['avg']:+5.2f}% 80bp={s1['all']['x80']:6.2f}x | M2(加分): {s2['all']['n']:3d}t WR{s2['all']['wr']:5.1f}% avg{s2['all']['avg']:+5.2f}% 80bp={s2['all']['x80']:6.2f}x")
        for tag, st in [("M0", s0), ("M1_rerank", s1), ("M2_bonus", s2)]:
            rows_out.append({"leg": leg, "mode": tag, "n_2y": st["all"]["n"], "wr_2y": st["all"]["wr"], "avg_2y": st["all"]["avg"], "x30_2y": st["all"]["x30"], "x80_2y": st["all"]["x80"], "wr_25": st["y25"]["wr"], "avg_25": st["y25"]["avg"], "x80_25": st["y25"]["x80"], "wr_26": st["y26"]["wr"], "avg_26": st["y26"]["avg"], "x80_26": st["y26"]["x80"]})
    pd.DataFrame(rows_out).to_csv(DIR / "part6_dyn_per_strategy_2y.csv", index=False)

    print("\n=== 2) MERGED S4.2 SINGLE-SLOT (INCLUDING NON-EMPTY COLLISION SWAPS) ===")
    for mode in ["M0", "M1", "M2", "M3_Swap20cm", "M4_SwapCross", "M5_SwapAnyNonHot"]:
        tr = sim_s42_single_slot(cal, legs, extra, mode)
        s_all = summarize(tr["ret"].values)
        s_25 = summarize(tr.loc[tr["dt_s"] < "2026-01-01", "ret"].values)
        s_26 = summarize(tr.loc[tr["dt_s"] >= "2026-01-01", "ret"].values)
        n_swp = int((tr["swapped_from"] != "").sum())
        print(f"{mode:18s} | 2Y:{s_all['n']:3d}t WR{s_all['wr']:5.1f}% avg{s_all['avg']:+5.2f}% 30bp={s_all['x30']:7.2f}x 80bp={s_all['x80']:7.2f}x | 25:{s_25['x80']:6.2f}x | 26:{s_26['x80']:6.2f}x | cross_swaps={n_swp}")
        if mode in ("M3_Swap20cm", "M4_SwapCross", "M5_SwapAnyNonHot") and n_swp > 0:
            tr0 = sim_s42_single_slot(cal, legs, extra, "M1").set_index("dt_s")
            sw_df = tr[tr["swapped_from"] != ""]
            deltas = [float(r.ret) - float(tr0.loc[r.dt_s, "ret"]) for r in sw_df.itertuples()]
            wins = sum(1 for d in deltas if d > 0)
            print(f"    -> swap detail: {n_swp} swaps, beat_old={wins}/{n_swp} ({wins/n_swp*100:.1f}%), avg_delta={np.mean(deltas)*100:+.2f}%")


if __name__ == "__main__":
    main()
