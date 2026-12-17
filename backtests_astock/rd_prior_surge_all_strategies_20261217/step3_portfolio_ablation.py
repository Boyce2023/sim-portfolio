#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_portfolio_ablation.py — S6.1 single-slot forward mirror & DEW portfolio ablations for prior-surge filters."""
from __future__ import annotations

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
SIM = Path("/Users/huaichuaibeimeng/claude-projects") / "sim-portfolio"
W4D = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
T4_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
GATE5_DIR = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"
WAVE5B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
S5_CACHE = W3_DIR / "s5_p13_baseline_cache.pkl"
S6_CACHE = SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl"

for _p in (GATE5_DIR, T4_DIR, W3_DIR, WAVE5B, W4D):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _gate5_engine_helper import compute_d15_window, run_s6_forward_mirror, strip_luck_vs_ref  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402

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
    return {
        "dew_n": int(len(comb)),
        "dew_avg%": round(float(d_avg.mean() * 100.0), 3),
        "dew_nav": round(float(np.prod(1.0 + d_avg.to_numpy(float))), 2),
    }


def _make_filters() -> list[tuple[str, str, Callable[[pd.DataFrame], pd.DataFrame]]]:
    def _drop(df: pd.DataFrame, cond: pd.Series) -> pd.DataFrame:
        return df[~cond].copy().reset_index(drop=True)

    return [
        ("P0_S61_Base", "S6.1基线无前置过滤", lambda d: d.copy()),
        ("F1_Global_NoRunup50", "全主仓(含T2)禁前20d暴涨>=50%", lambda d: _drop(d, d["prior_max_runup_20d"] >= 0.50)),
        ("F2_Global_NoRunup30", "全主仓(含T2)禁前20d大涨>=30%", lambda d: _drop(d, d["prior_max_runup_20d"] >= 0.30)),
        ("F3_Global_NoStreak2", "全主仓(含T2)禁前20d>=2连板", lambda d: _drop(d, d["prior_max_streak_20d"] >= 2)),
        ("T1_2to3_NoRunup30", "仅二进三禁前20d>=30%", lambda d: _drop(d, (d["sid"] == "s_2to3") & (d["prior_max_runup_20d"] >= 0.30))),
        ("T2_1to2_NoRunup50", "仅一进二禁前20d>=50%", lambda d: _drop(d, (d["sid"] == "s_1to2") & (d["prior_max_runup_20d"] >= 0.50))),
        ("T3_Abn12_NoStreak2", "仅控异动禁前20d>=2连板", lambda d: _drop(d, (d["sid"] == "tier2_fill") & (d["prior_max_streak_20d"] >= 2))),
        ("T4_3to4_No1Ban", "仅三进四禁前20d=1板陷阱(探索)", lambda d: _drop(d, (d["sid"] == "s_3to4") & (d["prior_max_streak_20d"] == 1))),
        ("T5_Combo_DragOnly", "精准剔拖累(2to3>=30%+1to2>=50%+abn>=2板)", lambda d: _drop(
            d,
            ((d["sid"] == "s_2to3") & (d["prior_max_runup_20d"] >= 0.30))
            | ((d["sid"] == "s_1to2") & (d["prior_max_runup_20d"] >= 0.50))
            | ((d["sid"] == "tier2_fill") & (d["prior_max_streak_20d"] >= 2)),
        )),
        ("T6_Combo_Plus4to5", "精准剔拖累+四进五>=30%", lambda d: _drop(
            d,
            ((d["sid"] == "s_2to3") & (d["prior_max_runup_20d"] >= 0.30))
            | ((d["sid"] == "s_1to2") & (d["prior_max_runup_20d"] >= 0.50))
            | ((d["sid"] == "s_4to5") & (d["prior_max_runup_20d"] >= 0.30))
            | ((d["sid"] == "tier2_fill") & (d["prior_max_streak_20d"] >= 2)),
        )),
        ("T7_20cm_NoRunup50", "对照:仅20cm三腿禁前20d>=50%", lambda d: _drop(
            d, d["sid"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]) & (d["prior_max_runup_20d"] >= 0.50)
        )),
        ("T8_L2_MktLt13_No30", "对照:仅20cmL2缩量(<1.3T)禁>=30%", lambda d: _drop(
            d, (d["sid"] == "s_20cm_l2_inst") & (d["prior_max_runup_20d"] >= 0.30) & (d["mkt_t1_T"].fillna(1.5) < 1.3)
        )),
    ]


def eval_duli20cm_subacct() -> list[dict[str, Any]]:
    t3_dir = RD_V3 / "track3_20cm_4b"
    if str(t3_dir) not in sys.path:
        sys.path.insert(0, str(t3_dir))
    import _lib_core as lc
    import _lib_eval as le

    d20 = pd.read_parquet(t3_dir / "duli20cm/opt_trades.parquet")
    df_feat = pd.read_parquet(CUR / "unified_trades_with_prior_surge.parquet")
    fmap = df_feat[df_feat["strategy_id"] == "s_duli_20cm"].set_index(["buy_date", "code6"])["prior_max_runup_20d"].to_dict()
    d20 = d20[d20["l6b_on"] & (d20["t1_mkt_t"] >= 1.7)].copy()
    d20["prior_max_runup_20d"] = [fmap.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), 0.0) for r in d20.itertuples()]
    ctx = lc.c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    rows = []
    for tag, sub in [
        ("D20_Active_Base(>=1.7T+L6b)", d20),
        ("D20_Filter_Runup30", d20[d20["prior_max_runup_20d"] < 0.30]),
        ("D20_Filter_Runup50", d20[d20["prior_max_runup_20d"] < 0.50]),
    ]:
        for wn, lo, hi in [("Active_2607+", "2026-07-01", "2026-12-14"), ("2026_Full_Ref", "2026-01-01", "2026-12-14")]:
            m2 = le.eval_window(sub, cal, c3_ret, lo, hi, 2, run_rand=False)
            sub_w = le.norm_ledger(sub)
            sub_w = sub_w[(sub_w["buy_date"] >= lo) & (sub_w["buy_date"] <= hi)].copy()
            pk = le.w3s.pick_nslot_fifo(sub_w, n_slots=2, lock_same_stock=True)
            wr120 = round(float((pk["net_ret_120"] > 0).mean() * 100.0), 1) if not pk.empty else 0.0
            if not pk.empty:
                top_k = [(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in pk.nlargest(3, "net_ret_120").itertuples()]
                s_k = pd.Series(list(zip(sub_w["buy_date"], sub_w["code6"])), index=sub_w.index)
                ex1 = le.eval_window(sub_w[~s_k.isin(set(top_k[:1]))], cal, c3_ret, lo, hi, 2, run_rand=False)["nav_120x"]
                ex3 = le.eval_window(sub_w[~s_k.isin(set(top_k))], cal, c3_ret, lo, hi, 2, run_rand=False)["nav_120x"]
            else:
                ex1, ex3 = 1.0, 1.0
            rows.append({
                "scope": "Subacct_Duli20cm_2Slot", "variant": tag, "desc": tag, "window": wn,
                "n_tr": m2["exec_n"], "wr120%": wr120, "nav_80x": m2["nav_80x"], "nav_120x": m2["nav_120x"],
                "mdd_120%": m2["mdd_120%"], "sharpe120": np.nan, "calmar120": np.nan,
                "c300_x": m2["c300_x"], "ex300_120x": m2["ex300_120x"], "ex300_120pp": m2["ex300_120_pp"],
                "exTop1_120x": ex1, "exTop3_120x": ex3,
                "dew_n": m2["pool_n"], "dew_avg%": m2["dew_avg120%"], "dew_nav": m2["dew_nav_120x"],
            })
            print(f"[{tag:28s} | {wn:13s}] n={m2['exec_n']:2d} wr120={wr120:5.1f}% nav120={m2['nav_120x']:.4f}x mdd120={m2['mdd_120%']:.2f}% ex300={m2['ex300_120_pp']:+.2f}pp ex1={ex1:.4f}x ex3={ex3:.4f}x", flush=True)
    return rows


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(S5_CACHE, "rb"))
    s6 = pickle.load(open(S6_CACHE, "rb"))
    pools = pickle.load(open(CUR / "portfolio_pools_enriched.pkl", "rb"))

    cal_h, cal_l = s5["cal_h"], s5["cal_l"]
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    rk_fn = make_rank_fn()

    v2_base = pools["v2_plus_a"].copy()
    v3_base = pools["v3_plus_a"].copy()
    for d in (v2_base, v3_base):
        d["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(str(r.buy_date)[:10], ""), np.nan)) for r in d.itertuples()]

    abn_raw = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    f_abn = pools["t2_abn_all"].set_index(["buy_date", "code6"])[
        ["prior_max_runup_20d", "prior_max_runup_15d", "prior_max_runup_10d", "prior_max_streak_20d", "prior_zt_cnt_20d", "prior_peak_dd_20d"]
    ].to_dict("index")
    for col in ("prior_max_runup_20d", "prior_max_runup_15d", "prior_max_runup_10d", "prior_max_streak_20d", "prior_zt_cnt_20d", "prior_peak_dd_20d"):
        t2_abn[col] = [f_abn.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), {}).get(col, 0.0) for r in t2_abn.itertuples()]
    t2_abn["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(str(r.buy_date)[:10], ""), np.nan)) for r in t2_abn.itertuples()]

    v3_ext = pools["v3_ext"].copy()
    v3_ext["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(str(r.buy_date)[:10], ""), np.nan)) for r in v3_ext.itertuples()]
    t2_d4b = pools["t2_d4b_26"].copy()
    t2_d4b["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(str(r.buy_date)[:10], ""), np.nan)) for r in t2_d4b.itertuples()]
    t2_ext = pd.concat([t2_abn, t2_d4b], ignore_index=True)

    all_codes = (
        set(v2_base["code6"].astype(str).str.zfill(6))
        | set(v3_base["code6"].astype(str).str.zfill(6))
        | set(v3_ext["code6"].astype(str).str.zfill(6))
        | set(t2_ext["code6"].astype(str).str.zfill(6))
    )
    import json
    for lj in pd.concat([v2_base["legs_json"], v3_base["legs_json"], v3_ext["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")

    r2_ref = run_s6_forward_mirror(v2_base, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_ref = run_s6_forward_mirror(v3_base, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    cal_26 = [str(d) for d in s6["cal_2026"]]
    rext_ref = run_s6_forward_mirror(v3_ext, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    print(f"Parity Check P0_S61_Base: M2_120={_compute_perf(r2_ref['cal'],r2_ref['dr'],r2_ref['c300'],'2021-11-16','2024-12-31')['nav']}x, M3_120={_compute_perf(r3_ref['cal'],r3_ref['dr'],r3_ref['c300'],'2025-02-13',cal_l[-1])['nav']}x, Ext26_120={_compute_perf(rext_ref['cal'],rext_ref['dr'],rext_ref['c300'],'2026-01-05',cal_26[-1])['nav']}x", flush=True)

    hi_l = str(cal_l[-1])
    wins = [
        ("5Y_21_26", "2021-11-16", hi_l),
        ("3Y_24_26", "2024-01-01", hi_l),
        ("2026_All", "2026-01-01", hi_l),
        ("2026H2", "2026-07-01", hi_l),
    ]

    def _ex_top_nav(v2f: pd.DataFrame, v3f: pd.DataFrame, t2f: pd.DataFrame, tdf_all: pd.DataFrame, lo: str, hi: str) -> tuple[float, float]:
        sw = tdf_all[(tdf_all["buy_date"] >= lo) & (tdf_all["buy_date"] <= hi)]
        if sw.empty:
            return 1.0, 1.0
        tk = [(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in sw.nlargest(3, "net_ret").itertuples()]
        out = []
        for blk in (set(tk[:1]), set(tk)):
            r3x = run_s6_forward_mirror(v3f, t2f, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, blocked_keys=blk)
            if lo < "2025-02-13":
                r2x = run_s6_forward_mirror(v2f, t2f, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A", blocked_keys=blk)
                cx, dx, c3x = np.concatenate([r2x["cal"], r3x["cal"]]), np.concatenate([r2x["dr"], r3x["dr"]]), np.concatenate([r2x["c300"], r3x["c300"]])
            else:
                cx, dx, c3x = r3x["cal"], r3x["dr"], r3x["c300"]
            out.append(_compute_perf(cx, dx, c3x, lo, hi)["nav"])
        return out[0], out[1]

    rows: list[dict[str, Any]] = []
    diffs: list[dict[str, Any]] = []
    for tag, desc, fn in _make_filters():
        v2_f, v3_f, t2_f = fn(v2_base), fn(v3_base), fn(t2_abn)
        v3e_f, t2e_f = fn(v3_ext), fn(t2_ext)
        r2_80 = run_s6_forward_mirror(v2_f, t2_f, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
        r3_80 = run_s6_forward_mirror(v3_f, t2_f, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        r2_120 = run_s6_forward_mirror(v2_f, t2_f, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3_120 = run_s6_forward_mirror(v3_f, t2_f, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re_80 = run_s6_forward_mirror(v3e_f, t2e_f, stk_map, rk_fn, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re_120 = run_s6_forward_mirror(v3e_f, t2e_f, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

        cal5 = np.concatenate([r2_120["cal"], r3_120["cal"]])
        c3_5 = np.concatenate([r2_120["c300"], r3_120["c300"]])
        dr5_80, dr5_120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
        tdf_all = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)

        for wn, lo, hi in wins:
            p80, p120 = _compute_perf(cal5, dr5_80, c3_5, lo, hi), _compute_perf(cal5, dr5_120, c3_5, lo, hi)
            sub_t = tdf_all[(tdf_all["buy_date"] >= lo) & (tdf_all["buy_date"] <= hi)]
            wr120 = round(float((sub_t["net_ret"] > 0).mean() * 100.0), 1) if not sub_t.empty else 0.0
            dew = _dew_stats(v2_f, v3_f, t2_f, lo, hi, 120.0)
            ex1, ex3 = _ex_top_nav(v2_f, v3_f, t2_f, tdf_all, lo, hi)
            rows.append({
                "scope": "Main_S61_1Slot", "variant": tag, "desc": desc, "window": wn,
                "n_tr": int(len(sub_t)), "wr120%": wr120,
                "nav_80x": p80["nav"], "nav_120x": p120["nav"], "mdd_120%": p120["mdd%"],
                "sharpe120": p120["sharpe"], "calmar120": p120["calmar"],
                "c300_x": p120["c300_x"], "ex300_120x": p120["ex300_x"], "ex300_120pp": p120["ex300_pp"],
                "exTop1_120x": ex1, "exTop3_120x": ex3, **dew,
            })

        pe80 = _compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", cal_26[-1])
        pe120 = _compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", cal_26[-1])
        t_e = re_120["tdf"]
        wr_e = round(float((t_e["net_ret"] > 0).mean() * 100.0), 1) if not t_e.empty else 0.0
        dew_e = _dew_stats(v2_f, v3e_f, t2e_f, "2026-01-05", cal_26[-1], 120.0)
        rows.append({
            "scope": "Main_S61_Ext2026_1214", "variant": tag, "desc": desc, "window": "2026_Ext1214",
            "n_tr": int(len(t_e)), "wr120%": wr_e,
            "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "mdd_120%": pe120["mdd%"],
            "sharpe120": pe120["sharpe"], "calmar120": pe120["calmar"],
            "c300_x": pe120["c300_x"], "ex300_120x": pe120["ex300_x"], "ex300_120pp": pe120["ex300_pp"],
            "exTop1_120x": np.nan, "exTop3_120x": np.nan, **dew_e,
        })

        if tag != "P0_S61_Base":
            for ep, ref_d, ref_t, vf, tf, rr, c_ep, lo_e, hi_e in [
                ("M2", v2_base, r2_ref["tdf"], v2_f, r2_120, r2_120, cal_h, "2021-11-16", "2024-12-31"),
                ("M3", v3_base, r3_ref["tdf"], v3_f, r3_120, r3_120, cal_l, "2025-02-13", hi_l),
            ]:
                lk = strip_luck_vs_ref(ref_d, ref_t, vf, t2_f, rr, stk_map, rk_fn, c_ep, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=(ep == "M3"), mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
                rc = lk["res_casc"]
                c_p = _compute_perf(rc["cal"], rc["dr"], rc["c300"], lo_e, hi_e)
                diffs.append({
                    "variant": tag, "epoch": ep, "drop_n": lk["drop_n"], "add_n": lk["add_n"],
                    "swap_n": lk["swap_n"], "unlock_n": lk["unlock_n"], "casc_n": lk["casc_n"],
                    "casc_nav_120x": c_p["nav"], "casc_mdd_120%": c_p["mdd%"],
                    "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][0]}:{lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]),
                    "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][0]}:{lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"]),
                })
        p3y = next(r for r in rows if r["scope"] == "Main_S61_1Slot" and r["variant"] == tag and r["window"] == "3Y_24_26")
        p5y = next(r for r in rows if r["scope"] == "Main_S61_1Slot" and r["variant"] == tag and r["window"] == "5Y_21_26")
        p26 = next(r for r in rows if r["scope"] == "Main_S61_1Slot" and r["variant"] == tag and r["window"] == "2026_All")
        print(f"[{tag:22s}] 5Y={p5y['nav_120x']:.2e}(ex1={p5y['exTop1_120x']:.2e},mdd={p5y['mdd_120%']}%) | 3Y={p3y['nav_120x']:9.1f}x(ex1={p3y['exTop1_120x']:8.1f}x,mdd={p3y['mdd_120%']}%) | 26={p26['nav_120x']:6.1f}x(Ext={pe120['nav']:6.1f}x,mdd={p26['mdd_120%']}%) | DEW5={p5y['dew_avg%']:+.3f}%", flush=True)

    rows.extend(eval_duli20cm_subacct())
    pd.DataFrame(rows).to_csv(CUR / "portfolio_ablation.csv", index=False)
    pd.DataFrame(diffs).to_csv(CUR / "portfolio_ablation_trade_diffs.csv", index=False)
    print(f"[Step 3 DONE in {time.time()-t0:.1f}s] -> {CUR / 'portfolio_ablation.csv'}")


if __name__ == "__main__":
    main()
