#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_fit_and_portfolio_ablation.py — IS->OOS score-mapping fit, S6.1 forward mirror, strip_luck, & duli20cm 2-slot ablation."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
RD_DIR = CUR.parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
FEAT_PQ = RD_DIR / "s61_overhead_features_all.parquet"
W4D = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
T4_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
GATE5_DIR = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"
WAVE5B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
S5_CACHE = W3_DIR / "s5_p13_baseline_cache.pkl"
S6_CACHE = SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl"
ABN_NOSW_PQ = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4c_switches_and_regimes/_cache/abn_combo_v3_nosw.parquet"

for _p in (GATE5_DIR, T4_DIR, W3_DIR, WAVE5B, W4D, CUR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _gate5_engine_helper import run_s6_forward_mirror, strip_luck_vs_ref  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
from _w3_stats_helper import calc_bucket_metrics  # noqa: E402

RANGLU_SIDS = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
T1_S_TIERS = {"3to4_S(>=102)", "high_S(>=96)"}
S45_PRIO = {
    "s_5ban": 0.1, "s_duli_20cm": 0.2,
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
    "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
}
S45_SUB = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}


def make_rank_fn() -> Callable[[dict[str, Any], str, Any], tuple]:
    def _fn(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", sid))
        tie_last = -float(r.get("tie_amt_bps", 0.0) or 0.0)
        p_val = float(S45_PRIO[sid])
        is_w = 1 if bool(r.get("is_wide", False)) else 0
        grp = 0.0 if p_val < 10.0 else p_val
        if sid in RANGLU_SIDS:
            base_mid = float(S45_SUB[sid])
            phase = 0
        elif sid in ("s_4to5", "s_fangong"):
            base_mid = p_val
            phase = 0
        else:
            base_mid = p_val
            phase = 0 if (bh == 925 or tier in T1_S_TIERS) else 1
        return (is_w, grp, phase, base_mid, -sc, bh, tie_last)
    return _fn


def _compute_perf(cal: np.ndarray, dr: np.ndarray, c3: np.ndarray, lo: str, hi: str) -> dict[str, Any]:
    cal_l = [str(d) for d in cal]
    idx = [i for i, d in enumerate(cal_l) if lo <= d <= hi]
    if not idx:
        return {"nav": 1.0, "mdd%": 0.0, "sharpe": 0.0, "calmar": 0.0, "c300_x": 1.0, "ex300_x": 1.0, "ex300_pp": 0.0}
    dw = np.asarray(dr, dtype=np.float64)[idx]
    cw = np.asarray(c3, dtype=np.float64)[idx]
    eq = np.cumprod(1.0 + dw)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    nav = float(eq[-1])
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    sd = float(np.std(dw, ddof=1)) if len(dw) > 1 else 0.0
    shp = float(np.mean(dw) / sd * np.sqrt(242.0)) if sd > 1e-12 else 0.0
    yrs = max(len(idx) / 242.0, 1e-6)
    cagr = (nav ** (1.0 / yrs) - 1.0) * 100.0 if nav > 0 else -100.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else 99.0
    c3x = float(np.prod(1.0 + cw))
    return {
        "nav": round(nav, 4), "mdd%": round(mdd, 2),
        "sharpe": round(shp, 2), "calmar": round(calmar, 2),
        "c300_x": round(c3x, 4), "ex300_x": round(nav / max(c3x, 1e-9), 4),
        "ex300_pp": round((nav - c3x) * 100.0, 2),
    }


def _dew_stats(v2: pd.DataFrame, v3: pd.DataFrame, t2: pd.DataFrame, lo: str, hi: str, fee_bps: float = 120.0) -> dict[str, Any]:
    f_mult = 1.0 - fee_bps / 10000.0
    parts = []
    for d in (v2, v3):
        sub = d[(~d["is_untrig"].astype(bool)) & (d["buy_date"] >= lo) & (d["buy_date"] <= hi)].copy()
        if not sub.empty:
            sub["r_net"] = (1.0 + sub["net_ret"].astype(float)) / 0.992 * f_mult - 1.0
            parts.append(sub[["buy_date", "r_net"]])
    if t2 is not None and not t2.empty:
        sub = t2[(t2["buy_date"] >= lo) & (t2["buy_date"] <= hi)].copy()
        if not sub.empty:
            sub["r_net"] = (1.0 + sub["gross_ret"].astype(float)) * f_mult - 1.0
            parts.append(sub[["buy_date", "r_net"]])
    if not parts:
        return {"dew_n": 0, "dew_avg%": 0.0, "dew_nav": 1.0}
    comb = pd.concat(parts, ignore_index=True)
    d_avg = comb.groupby("buy_date")["r_net"].mean()
    return {"dew_n": int(len(comb)), "dew_avg%": round(float(d_avg.mean() * 100.0), 3), "dew_nav": round(float(np.prod(1.0 + d_avg.to_numpy(float))), 2)}


def _attach_overhead_feats(df_pool: pd.DataFrame, fmap: dict[tuple[str, str, str], dict[str, Any]], mkt_amt_t: dict[str, float], prev_all: dict[str, str]) -> pd.DataFrame:
    d = df_pool.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(str(r.buy_date)[:10], ""), np.nan)) for r in d.itertuples()]
    fcols = [
        "dd20_hl", "dd30_hl", "dd60_hl", "dd250_hl", "overhead_amt_ratio_20d", "overhead_amt_ratio_60d",
        "overhead_turn_20d", "overhead_turn_60d", "days_since_peak_20d", "days_since_peak_60d", "prior_max_runup_20d", "orig_score",
    ]
    for c in fcols:
        d[c] = [fmap.get((str(r.sid), str(r.buy_date), str(r.code6)), {}).get(c, np.nan) for r in d.itertuples()]
    d["score_eff"] = d["orig_score"].fillna(d["score"]).astype(float)
    return d


def _apply_score_delta(d: pd.DataFrame, mask: pd.Series, delta: float) -> pd.DataFrame:
    out = d.copy()
    sc = out["score"].astype(float).copy()
    m = mask.fillna(False)
    sc[m] = sc[m] + float(delta)
    out["score"] = sc
    drop = m & (sc < 70.0)
    return out[~drop].copy().reset_index(drop=True)


def _make_variants() -> list[tuple[str, str, Callable[[pd.DataFrame], pd.DataFrame]]]:
    def _drop(d: pd.DataFrame, cond: pd.Series) -> pd.DataFrame:
        return d[~cond.fillna(False)].copy().reset_index(drop=True)

    return [
        ("P0_S61_Base", "S6.1基线(20cm无dd/套牢扣分)", lambda d: d.copy()),
        # --- L1 低开 (IS N=20, OOS N=34) ---
        ("L1_Days60gt20_Pen4", "L1:days_peak_60d>20扣4分", lambda d: _apply_score_delta(d, (d["sid"] == "s_20cm_l1_lowopen") & (d["days_since_peak_60d"] > 20), -4.0)),
        ("L1_Days60gt20_Veto", "L1:days_peak_60d>20硬滤", lambda d: _drop(d, (d["sid"] == "s_20cm_l1_lowopen") & (d["days_since_peak_60d"] > 20))),
        ("L1_Days60gt17_Veto", "L1扰动:days_peak_60d>17硬滤", lambda d: _drop(d, (d["sid"] == "s_20cm_l1_lowopen") & (d["days_since_peak_60d"] > 17))),
        ("L1_OhTurn20lt05_Pen3", "L1:ohturn_20d<0.5x扣3分", lambda d: _apply_score_delta(d, (d["sid"] == "s_20cm_l1_lowopen") & (d["overhead_turn_20d"] < 0.5), -3.0)),
        ("L1_OhTurn20lt05_Veto", "L1:ohturn_20d<0.5x硬滤", lambda d: _drop(d, (d["sid"] == "s_20cm_l1_lowopen") & (d["overhead_turn_20d"] < 0.5))),
        ("L1_Nonlin_Combo", "L1非线性:days60>20(-4)且ohturn20<0.5(-2.5)", lambda d: _apply_score_delta(_apply_score_delta(d, (d["sid"] == "s_20cm_l1_lowopen") & (d["days_since_peak_60d"] > 20), -4.0), (d["sid"] == "s_20cm_l1_lowopen") & (d["overhead_turn_20d"] < 0.5), -2.5)),
        # --- L2 真公募 (IS N=49, OOS N=94) ---
        ("L2_Oh60ge50_NoRun30_Pen6", "L2:oh60>=50%且runup20<30%扣6分", lambda d: _apply_score_delta(d, (d["sid"] == "s_20cm_l2_inst") & (d["overhead_amt_ratio_60d"] >= 0.50) & (d["prior_max_runup_20d"] < 0.30), -6.0)),
        ("L2_Oh60ge50_NoRun30_Veto", "L2:oh60>=50%且runup20<30%硬滤", lambda d: _drop(d, (d["sid"] == "s_20cm_l2_inst") & (d["overhead_amt_ratio_60d"] >= 0.50) & (d["prior_max_runup_20d"] < 0.30))),
        ("L2_DD250mid_Pen6", "L2:dd250 in(-45,-15]%扣6分", lambda d: _apply_score_delta(d, (d["sid"] == "s_20cm_l2_inst") & (d["dd250_hl"] <= -0.15) & (d["dd250_hl"] > -0.45), -6.0)),
        ("L2_DD250mid_Veto", "L2:dd250 in(-45,-15]%硬滤", lambda d: _drop(d, (d["sid"] == "s_20cm_l2_inst") & (d["dd250_hl"] <= -0.15) & (d["dd250_hl"] > -0.45))),
        ("L2_DD60mid_OOSonly_Veto", "L2对照:dd60 in(-45,-25]%硬滤(OOS现象)", lambda d: _drop(d, (d["sid"] == "s_20cm_l2_inst") & (d["dd60_hl"] <= -0.25) & (d["dd60_hl"] > -0.45))),
        ("L2_MktLt13_Run30_Veto", "L2已知基准:缩量<1.3T且runup20>=30%", lambda d: _drop(d, (d["sid"] == "s_20cm_l2_inst") & (d["mkt_t1_T"].fillna(1.5) < 1.3) & (d["prior_max_runup_20d"] >= 0.30))),
        # --- L4 深水 (IS N=109, OOS N=64) ---
        ("L4_NegCtrl_DD20gt12_Veto", "L4反例:IS拟合dd20>-12%硬滤(预期OOS崩)", lambda d: _drop(d, (d["sid"] == "s_20cm_l4_v11") & (d["dd20_hl"] > -0.12))),
        ("L4_OhTurn20lt05_Pen6", "L4:ohturn_20d<0.5x扣6分", lambda d: _apply_score_delta(d, (d["sid"] == "s_20cm_l4_v11") & (d["overhead_turn_20d"] < 0.5), -6.0)),
        ("L4_OhTurn60_Bonus3", "L4:ohturn_60d in[1.5,3.0)加3分", lambda d: _apply_score_delta(d, (d["sid"] == "s_20cm_l4_v11") & (d["overhead_turn_60d"] >= 1.5) & (d["overhead_turn_60d"] < 3.0), +3.0)),
        # --- Joint L1 + L2 ---
        ("Joint_L1D60_L2Oh60", "联合:L1(days60>20,-4)+L2(oh60>=50&run<30,-6)", lambda d: _apply_score_delta(_apply_score_delta(d, (d["sid"] == "s_20cm_l1_lowopen") & (d["days_since_peak_60d"] > 20), -4.0), (d["sid"] == "s_20cm_l2_inst") & (d["overhead_amt_ratio_60d"] >= 0.50) & (d["prior_max_runup_20d"] < 0.30), -6.0)),
    ]


def eval_duli20cm_subacct(feat_df: pd.DataFrame) -> list[dict[str, Any]]:
    t3_dir = RD_V3 / "track3_20cm_4b"
    if str(t3_dir) not in sys.path:
        sys.path.insert(0, str(t3_dir))
    import _lib_core as lc
    import _lib_eval as le

    d20 = pd.read_parquet(t3_dir / "duli20cm/opt_trades.parquet")
    d20 = d20[d20["l6b_on"] & (d20["t1_mkt_t"] >= 1.7)].copy()
    d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
    d20["code6"] = d20["code6"].astype(str).str.zfill(6)
    sub_f = feat_df[feat_df["strategy_id"] == "s_duli_20cm"].set_index(["buy_date", "code6"])
    for c in ("prior_max_runup_20d", "dd20_hl", "dd60_hl", "overhead_amt_ratio_60d"):
        mp = sub_f[c].to_dict()
        d20[c] = [mp.get((r.buy_date, r.code6), np.nan) for r in d20.itertuples()]

    ctx = lc.c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    rows = []
    variants = [
        ("D20_Active_Base", "基准(>=1.7T+L6b)", d20),
        ("D20_Runup30_Only", "禁前20日>=30%", d20[d20["prior_max_runup_20d"] < 0.30]),
        ("D20_DD20_le_15_Only", "仅留dd20<=-15%(深洗)", d20[d20["dd20_hl"] <= -0.15]),
        ("D20_Run30_AND_DD20_15", "互补:Runup<30%且dd20<=-15%", d20[(d20["prior_max_runup_20d"] < 0.30) & (d20["dd20_hl"] <= -0.15)]),
        ("D20_No_HighChase_Combo", "互补:禁(Runup>=30%且dd20>-15%)", d20[~((d20["prior_max_runup_20d"] >= 0.30) & (d20["dd20_hl"] > -0.15))]),
    ]
    for tag, desc, sub in variants:
        for wn, lo, hi in [("Active_2607+", "2026-07-01", "2026-12-14"), ("Ref_2026_BgOnly", "2026-01-01", "2026-12-14")]:
            m2 = le.eval_window(sub, cal, c3_ret, lo, hi, 2, run_rand=False)
            sub_w = le.norm_ledger(sub)
            sub_w = sub_w[(sub_w["buy_date"] >= lo) & (sub_w["buy_date"] <= hi)].copy()
            pk = le.w3s.pick_nslot_fifo(sub_w, n_slots=2, lock_same_stock=True)
            wr120 = round(float((pk["net_ret_120"] > 0).mean() * 100.0), 1) if not pk.empty else 0.0
            ex1, ex3 = 1.0, 1.0
            if not pk.empty:
                top_k = [(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in pk.nlargest(3, "net_ret_120").itertuples()]
                s_k = pd.Series(list(zip(sub_w["buy_date"], sub_w["code6"])), index=sub_w.index)
                ex1 = le.eval_window(sub_w[~s_k.isin(set(top_k[:1]))], cal, c3_ret, lo, hi, 2, run_rand=False)["nav_120x"]
                ex3 = le.eval_window(sub_w[~s_k.isin(set(top_k))], cal, c3_ret, lo, hi, 2, run_rand=False)["nav_120x"]
            rows.append({
                "scope": "Subacct_Duli20cm_2Slot", "variant": tag, "desc": desc, "window": wn,
                "n_tr": m2["exec_n"], "wr120%": wr120, "nav_80x": m2["nav_80x"], "nav_120x": m2["nav_120x"],
                "mdd_120%": m2["mdd_120%"], "sharpe120": np.nan, "calmar120": np.nan,
                "c300_x": m2["c300_x"], "ex300_120x": m2["ex300_120x"], "ex300_120pp": m2["ex300_120_pp"],
                "exTop1_120x": ex1, "exTop3_120x": ex3,
                "dew_n": m2["pool_n"], "dew_avg%": m2["dew_avg120%"], "dew_nav": m2["dew_nav_120x"],
            })
            print(f"[D20 {tag:22s} | {wn:15s}] n={m2['exec_n']:2d} wr={wr120:5.1f}% nav120={m2['nav_120x']:.4f}x mdd={m2['mdd_120%']:.2f}% ex1={ex1:.4f}x", flush=True)
    return rows


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(S5_CACHE, "rb"))
    s6 = pickle.load(open(S6_CACHE, "rb"))
    w4d = pickle.load(open(W4D / "w4d_s5_plus_cache.pkl", "rb"))
    cal_h, cal_l = s5["cal_h"], s5["cal_l"]
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    rk_fn = make_rank_fn()

    feat_cols = [
        "strategy_id", "buy_date", "code6", "dd20_hl", "dd30_hl", "dd60_hl", "dd250_hl",
        "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "overhead_turn_20d", "overhead_turn_60d",
        "days_since_peak_20d", "days_since_peak_60d", "prior_max_runup_20d", "orig_score",
    ]
    feat_df = pd.read_parquet(FEAT_PQ, columns=feat_cols)
    fmap = feat_df.set_index(["strategy_id", "buy_date", "code6"]).to_dict("index")

    v2_base = _attach_overhead_feats(w4d["v2_plus_a"], fmap, mkt_amt_t, prev_all)
    v3_base = _attach_overhead_feats(w4d["v3_plus_a"], fmap, mkt_amt_t, prev_all)
    v3_ext = _attach_overhead_feats(s6["v3_ext"], fmap, mkt_amt_t, prev_all)

    abn_raw = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_d4b = s6["t2_d4b"].copy()
    t2_ext = pd.concat([t2_abn, t2_d4b], ignore_index=True)

    all_codes = set(v2_base["code6"]) | set(v3_base["code6"]) | set(v3_ext["code6"]) | set(t2_ext["code6"].astype(str).str.zfill(6))
    for lj in pd.concat([v2_base["legs_json"], v3_base["legs_json"], v3_ext["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")

    r2_ref = run_s6_forward_mirror(v2_base, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_ref = run_s6_forward_mirror(v3_base, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    cal_26 = [str(d) for d in s6["cal_2026"]]
    re_ref = run_s6_forward_mirror(v3_ext, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    hi_l = str(cal_l[-1])
    print(f"Parity Base: M2={_compute_perf(r2_ref['cal'],r2_ref['dr'],r2_ref['c300'],'2021-11-16','2024-12-31')['nav']}x, M3={_compute_perf(r3_ref['cal'],r3_ref['dr'],r3_ref['c300'],'2025-02-13',hi_l)['nav']}x, Ext26={_compute_perf(re_ref['cal'],re_ref['dr'],re_ref['c300'],'2026-01-05',cal_26[-1])['nav']}x", flush=True)

    wins = [("M2_IS_21_24", "2021-11-16", "2024-12-31"), ("M3_OOS_25_26", "2025-02-13", hi_l), ("5Y_21_26", "2021-11-16", hi_l), ("2026_All", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l)]
    rows, diffs = [], []
    for tag, desc, fn in _make_variants():
        v2_f, v3_f, v3e_f = fn(v2_base), fn(v3_base), fn(v3_ext)
        r2_80 = run_s6_forward_mirror(v2_f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
        r3_80 = run_s6_forward_mirror(v3_f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        r2_120 = run_s6_forward_mirror(v2_f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3_120 = run_s6_forward_mirror(v3_f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re_120 = run_s6_forward_mirror(v3e_f, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

        cal5 = np.concatenate([r2_120["cal"], r3_120["cal"]])
        c3_5 = np.concatenate([r2_120["c300"], r3_120["c300"]])
        dr5_80, dr5_120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
        tdf_all = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)

        for wn, lo, hi in wins:
            p80, p120 = _compute_perf(cal5, dr5_80, c3_5, lo, hi), _compute_perf(cal5, dr5_120, c3_5, lo, hi)
            sub_t = tdf_all[(tdf_all["buy_date"] >= lo) & (tdf_all["buy_date"] <= hi)]
            wr120 = round(float((sub_t["net_ret"] > 0).mean() * 100.0), 1) if not sub_t.empty else 0.0
            dew = _dew_stats(v2_f, v3_f, t2_abn, lo, hi, 120.0)
            rows.append({
                "scope": "Main_S61_1Slot", "variant": tag, "desc": desc, "window": wn,
                "n_tr": int(len(sub_t)), "wr120%": wr120, "nav_80x": p80["nav"], "nav_120x": p120["nav"],
                "mdd_120%": p120["mdd%"], "sharpe120": p120["sharpe"], "calmar120": p120["calmar"],
                "c300_x": p120["c300_x"], "ex300_120x": p120["ex300_x"], "ex300_120pp": p120["ex300_pp"],
                "exTop1_120x": np.nan, "exTop3_120x": np.nan, **dew,
            })
        pe120 = _compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", cal_26[-1])
        rows.append({
            "scope": "Main_S61_Ext2026", "variant": tag, "desc": desc, "window": "2026_Ext1214",
            "n_tr": int(len(re_120["tdf"])), "wr120%": round(float((re_120["tdf"]["net_ret"] > 0).mean() * 100.0), 1),
            "nav_80x": np.nan, "nav_120x": pe120["nav"], "mdd_120%": pe120["mdd%"], "sharpe120": pe120["sharpe"],
            "calmar120": pe120["calmar"], "c300_x": pe120["c300_x"], "ex300_120x": pe120["ex300_x"], "ex300_120pp": pe120["ex300_pp"],
            "exTop1_120x": np.nan, "exTop3_120x": np.nan, "dew_n": 0, "dew_avg%": np.nan, "dew_nav": np.nan,
        })
        if tag != "P0_S61_Base":
            for ep, ref_d, ref_t, vf, rr, c_ep, lo_e, hi_e in [
                ("M2", v2_base, r2_ref["tdf"], v2_f, r2_120, cal_h, "2021-11-16", "2024-12-31"),
                ("M3", v3_base, r3_ref["tdf"], v3_f, r3_120, cal_l, "2025-02-13", hi_l),
            ]:
                lk = strip_luck_vs_ref(ref_d, ref_t, vf, t2_abn, rr, stk_map, rk_fn, c_ep, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=(ep == "M3"), mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
                c_p = _compute_perf(lk["res_casc"]["cal"], lk["res_casc"]["dr"], lk["res_casc"]["c300"], lo_e, hi_e)
                diffs.append({
                    "variant": tag, "epoch": ep, "drop_n": lk["drop_n"], "add_n": lk["add_n"],
                    "swap_n": lk["swap_n"], "unlock_n": lk["unlock_n"], "casc_n": lk["casc_n"],
                    "casc_nav_120x": c_p["nav"], "casc_mdd_120%": c_p["mdd%"],
                    "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][0]}:{lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]),
                    "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][0]}:{lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"]),
                })
        pm2 = next(r for r in rows if r["variant"] == tag and r["window"] == "M2_IS_21_24")
        pm3 = next(r for r in rows if r["variant"] == tag and r["window"] == "M3_OOS_25_26")
        ph2 = next(r for r in rows if r["variant"] == tag and r["window"] == "2026H2")
        print(f"[{tag:24s}] M2={pm2['nav_120x']:9.1f}x(mdd={pm2['mdd_120%']}%) | M3={pm3['nav_120x']:9.1f}x(mdd={pm3['mdd_120%']}%) | 26H2={ph2['nav_120x']:.2f}x | Ext26={pe120['nav']:.1f}x", flush=True)

    rows.extend(eval_duli20cm_subacct(feat_df))
    pd.DataFrame(rows).to_csv(CUR / "portfolio_ablation_w3.csv", index=False)
    pd.DataFrame(diffs).to_csv(CUR / "portfolio_ablation_diffs_w3.csv", index=False)
    print(f"[Step 2 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
