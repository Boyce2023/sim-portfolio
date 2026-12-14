import os, sys; assert "yfinance" not in sys.modules
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import importlib.util
import json
import subprocess
import time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = ROOT / "backtests_astock2/rd065_l3_beta_gate_l53_20261214"
V3_DIR = ROOT / "backtests_astock/v3_long_term_strategy"
MM_DIR = ROOT / "data/mainline_master"

sys.path.insert(0, str(ROOT / "backtests_astock2/rd062_mainline_master_l52_20261214"))
sys.path.insert(0, str(ROOT / "l51_factor_lab"))
sys.path.insert(0, str(ROOT / "l51_factor_lab/track3_replacement"))

import stage2_small_reassembly_and_new_branches as s2

_w04_spec = importlib.util.spec_from_file_location("w04", ROOT / "backtests_astock2/rd064_wave_leader_engine_20261214/04_wave_elo_strategy_backtest.py")
w04 = importlib.util.module_from_spec(_w04_spec)
_w04_spec.loader.exec_module(w04)

TRUNC_CUT = "2024-12-31"
DEV_CUT = "2025-12-31"
FULL_END = "2026-12-02"
IS_LO = "2021-01-04"
NEAR3Y_LO = "2023-12-01"
OOS26_LO = "2026-01-01"
WINDOWS = [
    ("DEV25", IS_LO, DEV_CUT),
    ("NEAR3Y", NEAR3Y_LO, FULL_END),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26_07", "2026-07-01", "2026-07-31"),
    ("26_0812", "2026-08-01", FULL_END),
    ("OOS26", OOS26_LO, FULL_END),
    ("FULL", IS_LO, FULL_END),
]


def load_l53_live_context(cutoff: str) -> dict[str, Any]:
    """Load strictly causal Wave-Elo & market-amount lookup tables for L5.3 live staging gate."""
    elo = pd.read_parquet(
        ROOT / "backtests_astock2/rd064_wave_leader_engine_20261214/stock_wave_elo_pit_5y.parquet",
        columns=["as_of_date", "code6", "miss_streak", "defected_flag", "wave_elo_score", "lead_cnt"],
    )
    elo["as_of_date"] = elo["as_of_date"].astype(str).str[:10]
    elo = elo[elo["as_of_date"] <= cutoff].copy()
    elo["code6"] = elo["code6"].astype(str).str.zfill(6)
    elo = elo.sort_values(["code6", "as_of_date"])
    mr = pd.read_parquet(ROOT / "data/feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date", "mkt_amt_yi"]).drop_duplicates("trade_date")
    amt_map = dict(zip(mr["trade_date"].astype(str).str[:10], mr["mkt_amt_yi"].astype(float)))
    return {"elo": elo, "amt_map": amt_map}


def score_l53_live_date(
    env: dict[str, Any], target_date: str, l46_mod: Any, l48_mod: Any,
    l53_ctx: dict[str, Any], apply_t1_open_filter: bool = False,
) -> dict[str, Any]:
    """Staging L5.3 wrapper around live FROZEN_L52_SPEC + NB_MISS2_GE13T_NONPOL (zero v3 file edits)."""
    aux = l46_mod.build_l46_aux_ctx(env, target_date)
    l48_ctx = l48_mod.build_l48_ctx(target_date)
    spec_l53 = {
        **l46_mod.FROZEN_L52_SPEC,
        "strategy_version": "L5.3_STAGING",
        "model_id": "L53_NB_MISS2_GE13T_NONPOL",
        "l53_miss_ge": 2,
        "l53_mkt_amt_ge": 13000.0,
    }
    res = l46_mod.score_l46_date(
        env, target_date, apply_t1_open_filter=apply_t1_open_filter, aux=aux,
        spec=l46_mod.FROZEN_L52_SPEC, overlay_pq=l46_mod.ZSXQ_THEME_OVERLAY_PQ, l48_ctx=l48_ctx,
    )
    res["l53_spec"] = spec_l53
    res["l53_veto"] = False
    res["l53_veto_reason"] = None
    res["l53_top1_miss_streak"] = None
    res["l53_mkt_amt_yi"] = float(l53_ctx["amt_map"].get(target_date, np.nan))
    passed = res.get("passed", [])
    if passed:
        top1 = passed[0]
        c6 = str(top1["code"]).zfill(6)
        sub_e = l53_ctx["elo"]
        row_e = sub_e[(sub_e["code6"] == c6) & (sub_e["as_of_date"] <= target_date)]
        miss_s = int(row_e["miss_streak"].iloc[-1]) if len(row_e) else 0
        res["l53_top1_miss_streak"] = miss_s
        mkt_yi = res["l53_mkt_amt_yi"]
        if str(top1.get("branch", "")) != "POL" and np.isfinite(mkt_yi) and mkt_yi >= 13000.0 and miss_s >= 2:
            res["l53_veto"] = True
            res["l53_veto_reason"] = f"NB_MISS2_GE13T_NONPOL({c6},br={top1.get('branch')},mkt={mkt_yi:.0f},miss={miss_s})"
            res["l52_shadow_top1"] = {k: top1[k] for k in ("code", "name", "branch", "score", "tier") if k in top1}
            res["passed"] = []
            res["n_passed"] = 0
    return res


def run_live_smoke_only() -> dict[str, Any]:
    """Isolated live L5.3 staging smoke test verifying <1,800 MB RSS & <15s latency on 2026-12-11."""
    sys.path.insert(0, str(V3_DIR))
    import l41_live_engine as l41
    import l46_rules as l46
    import l48_attention_rules as l48

    t0 = time.perf_counter()
    env = l41.build_l41_env(as_of_date="2026-12-11", eval_dates=["2026-12-02", "2026-12-11"], allow_live_fetch=False)
    l53_ctx = load_l53_live_context("2026-12-11")
    r_1211 = score_l53_live_date(env, "2026-12-11", l46, l48, l53_ctx)
    t_1211 = time.perf_counter() - t0
    rss_mb = float(os.popen(f"ps -o rss= -p {os.getpid()}").read().strip()) / 1024.0
    r_1202 = score_l53_live_date(env, "2026-12-02", l46, l48, l53_ctx)
    t_total = time.perf_counter() - t0
    p0_02 = r_1202["passed"][0] if r_1202["passed"] else None
    out = {
        "as_of_date": "2026-12-11",
        "t_to_20261211_s": round(t_1211, 2),
        "t_total_2dates_s": round(t_total, 2),
        "rss_mb": round(rss_mb, 1),
        "live_20261211_n_passed": int(r_1211["n_passed"]),
        "live_20261211_veto": bool(r_1211["l53_veto"]),
        "live_20261202_n_passed": int(r_1202["n_passed"]),
        "live_20261202_top1": {k: p0_02[k] for k in ("code", "name", "branch", "score", "tier") if p0_02 and k in p0_02},
        "live_20261202_veto": bool(r_1202["l53_veto"]),
        "mem_under_1800mb": rss_mb < 1800.0,
        "time_under_15s": t_1211 < 15.0,
    }
    assert out["mem_under_1800mb"] and out["time_under_15s"], f"Live smoke SLA failed: {out}"
    print(f"[LIVE_SMOKE_JSON]{json.dumps(out, ensure_ascii=False)}")
    return out


def _eval_l5_sleeve(
    name: str, df: pd.DataFrame, px: dict[str, Any], sc: np.ndarray, hd: np.ndarray,
    tr: np.ndarray, tie: np.ndarray, br: np.ndarray, i1_cut: int, i0_full: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    hf = np.ones(len(dates), dtype=np.float64)
    top1, _, sig_ti, _, _, hd_v, jj = s2.ref._pick_and_sort_pool(df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, None, i1_cut)
    cb30, cs30 = s2.core.calc_fee_rates(30.0)
    cb80, cs80 = s2.core.calc_fee_rates(80.0)
    cb120, cs120 = s2.core.calc_fee_rates(120.0)
    d30, d80, d120 = [[] for _ in range(i1_cut + 1)], [[] for _ in range(i1_cut + 1)], [[] for _ in range(i1_cut + 1)]
    tr30, tr80, tr120, trows = {}, {}, {}, []
    for et in sorted(top1):
        if s2.ref.CUTOFF_924_LO <= str(dates[et]) <= s2.ref.CUTOFF_924_HI:
            continue
        r0 = top1[et]
        m = int(jj[r0])
        px_in = float(px["ao"][et, m])
        e30, r30, n30 = s2.ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, cb30, cs30)
        e80, r80, n80 = s2.ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, cb80, cs80)
        e12, r12, n12 = s2.ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, cb120, cs120)
        tr30[et] = (e30, r30, n30, int(sig_ti[r0]))
        tr80[et] = (e80, r80, n80, int(sig_ti[r0]))
        tr120[et] = (e12, r12, n12, int(sig_ti[r0]))
        trows.append({"et": et, "entry_date": str(dates[et]), "exit_date": str(dates[min(e80, i1_cut)]), "ret": float(n80), "branch": str(br[r0]), "code6": str(df["code6"].iloc[r0])})
        for si, rv in enumerate(r30):
            if et + si <= i1_cut: d30[et + si].append(float(rv))
        for si, rv in enumerate(r80):
            if et + si <= i1_cut: d80[et + si].append(float(rv))
        for si, rv in enumerate(r12):
            if et + si <= i1_cut: d120[et + si].append(float(rv))
    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in d30], dtype=np.float64)
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in d80], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in d120], dtype=np.float64)
    tdf = pd.DataFrame(trows)
    row: dict[str, Any] = {"Table": "L53_SLEEVES", "Spec": name, "nTrades": len(tdf)}
    for w_nm, w_lo, w_hi in WINDOWS:
        m30 = s2.ref._slice_metrics(dates, p30, hf, c300, tdf, w_lo, w_hi)
        m80 = s2.ref._slice_metrics(dates, p80, hf, c300, tdf, w_lo, w_hi)
        m12 = s2.ref._slice_metrics(dates, p120, hf, c300, pd.DataFrame(), w_lo, w_hi)
        row[f"{w_nm}_EW30"] = m30["mult"]
        row[f"{w_nm}_EW80"] = m80["mult"]
        row[f"{w_nm}_EW120"] = m12["mult"]
        row[f"{w_nm}_Ex300_80"] = m80["ex300_pct"]
        row[f"{w_nm}_WR80"] = m80["wr_pct"]
    a30 = s2.ref._replay_single_slot(tr30, dates, c300, i0_full, i1_cut, 0)
    a80 = s2.ref._replay_single_slot(tr80, dates, c300, i0_full, i1_cut, 0)
    a12 = s2.ref._replay_single_slot(tr120, dates, c300, i0_full, i1_cut, 0)
    row.update({"FULL_1S30": a30["mult"], "FULL_1S80": a80["mult"], "FULL_1S120": a12["mult"], "FULL_1S80_Ex3": a80["ex3_mult"], "FULL_1S80_MDD": a80["mdd_pct"]})

    act1s_80 = np.zeros(i1_cut + 1, dtype=np.float64)
    act_br: list[str] = [""] * (i1_cut + 1)
    act_trades: list[dict[str, Any]] = []
    t = i0_full
    while t < i1_cut:
        tri = tr80.get(t)
        if tri is None or tri[3] < i0_full:
            t += 1
            continue
        dur = min(len(tri[1]), i1_cut - t + 1)
        act1s_80[t : t + dur] = tri[1][:dur]
        br_t = str(br[top1[t]])
        for si in range(dur):
            act_br[t + si] = br_t
        act_trades.append({"entry_date": str(dates[t]), "branch": br_t, "ret80": float(tri[2]), "code6": str(df["code6"].iloc[top1[t]])})
        t = tri[0] + 1
    return row, {"p30": p30, "p80": p80, "act1s_80": act1s_80, "act_br": np.array(act_br)}, act_trades


def run_l53_pit_and_truncation(amt_map: dict[str, float]) -> dict[str, Any]:
    """Run L5.2 -> L5.3 5Y PIT backtest, verify 2024-12-31 zero drift, and return L5.3 80bps traces."""
    df, _ = s2.build_and_cache_step0(force=False)
    px = s2.ref._get_px(FULL_END)
    assert not any(str(t).endswith(".BJ") for t in px["tickers"]), "ZERO .BJ VIOLATION"
    i1_cut = int(np.searchsorted(px["dates"], FULL_END, side="right")) - 1
    i0_full = int(np.searchsorted(px["dates"], IS_LO, side="left"))

    b52_fu = w04.exp_lib.build_exact_l52_base(df, px, FULL_END)
    par = w04.verify_l52_parity(df, b52_fu, px)
    print(f"[L52_PARITY_OK] {par}")

    elo_f, awh_f, _ = w04.load_pit_upstream(FULL_END)
    ta_f = w04.build_track_a_features(df, elo_f, awh_f, amt_map)
    veto_f = (ta_f["mkt"] >= 13000.0) & (ta_f["miss_s"] >= 2.0)
    sc53_fu = w04.exp_lib.apply_l52_variant(df, b52_fu, veto_mask=veto_f, branch_target="NONPOL", mode="non_bumping")

    # 2024-12-31 physical truncation zero-drift check on L5.3
    m_tr = df["date"].astype(str).str[:10].to_numpy() <= TRUNC_CUT
    df_tr = df.loc[m_tr].reset_index(drop=True)
    px_tr = s2.ref._get_px(TRUNC_CUT)
    b52_tr = w04.exp_lib.build_exact_l52_base(df_tr, px_tr, TRUNC_CUT)
    elo_t, awh_t, _ = w04.load_pit_upstream(TRUNC_CUT)
    ta_t = w04.build_track_a_features(df_tr, elo_t, awh_t, amt_map)
    veto_t = (ta_t["mkt"] >= 13000.0) & (ta_t["miss_s"] >= 2.0)
    sc53_tr = w04.exp_lib.apply_l52_variant(df_tr, b52_tr, veto_mask=veto_t, branch_target="NONPOL", mode="non_bumping")
    drift_l53 = float(np.max(np.abs(np.where(sc53_fu[m_tr] > -1e8, sc53_fu[m_tr], -999.0) - np.where(sc53_tr > -1e8, sc53_tr, -999.0))))
    assert drift_l53 == 0.0, f"L5.3 2024 truncation drift: {drift_l53}"
    print(f"[L53_TRUNC_2024_ZERO_DRIFT_PASS] max_abs_diff={drift_l53:.1e}")
    del df_tr, px_tr, b52_tr, elo_t, awh_t, ta_t

    veto_events = []
    for et, r0 in sorted(b52_fu["orig_top1"].items()):
        if b52_fu["br"][r0] != "POL" and veto_f[r0]:
            veto_events.append({"entry_date": str(px["dates"][et]), "code6": str(df["code6"].iloc[r0]), "name": str(df["name"].iloc[r0]), "branch": str(b52_fu["br"][r0]), "mkt": float(ta_f["mkt"][r0]), "miss_s": int(ta_f["miss_s"][r0])})
    print(f"[L53_VETO_COUNT] total={len(veto_events)}, dev25={sum(1 for x in veto_events if x['entry_date'] <= DEV_CUT)}, oos26={sum(1 for x in veto_events if x['entry_date'] >= OOS26_LO)}")
    for ev in [x for x in veto_events if x["entry_date"] >= OOS26_LO]:
        print("  OOS26 veto:", ev)

    br = b52_fu["br"]
    hd, tr, tie = b52_fu["hd"], b52_fu["tr"], b52_fu["tie"]
    sleeves = [
        ("L5.2_BASE", b52_fu["sc_l52"]),
        ("L5.3_TOTAL", sc53_fu),
        ("L5.3_POL_ONLY", np.where(br == "POL", sc53_fu, -1e9)),
        ("L5.3_NONPOL_SG_PB_US", np.where((br != "POL") & (br != "NONE") & (br != "ROT"), sc53_fu, -1e9)),
    ]
    rows, trcs, act_trades_map = [], {}, {}
    for nm, sc_u in sleeves:
        r, trc, act_tr = _eval_l5_sleeve(nm, df, px, sc_u, hd, tr, tie, br, i1_cut, i0_full)
        rows.append(r)
        trcs[nm] = trc
        act_trades_map[nm] = act_tr
        print(f"[L53_SLEEVE] {nm:22s} | DEV_80={r['DEV25_EW80']:4.2f}x H1={r['26H1_EW80']:4.2f}x JUL={r['26_07_EW80']:4.2f}x A12={r['26_0812_EW80']:4.2f}x O26={r['OOS26_EW80']:4.2f}x(Ex300={r['OOS26_Ex300_80']:+5.1f}%) | FU_80={r['FULL_EW80']:5.2f}x 1S80={r['FULL_1S80']:5.2f}x(Ex3={r['FULL_1S80_Ex3']:5.2f}x MDD={r['FULL_1S80_MDD']:6.2f}%)")

    # Attribution of actual L5.3 1S80 trades by branch
    t_53 = pd.DataFrame(act_trades_map["L5.3_TOTAL"])
    for b_nm in ("POL", "SG", "PB", "US"):
        sub = t_53[t_53["branch"] == b_nm]
        print(f"  [L5.3 Act1S Branch {b_nm:3s}] n={len(sub):3d} WR80={(sub['ret80']>0).mean()*100 if len(sub) else 0:5.1f}% Mean80={sub['ret80'].mean()*100 if len(sub) else 0:+6.2f}% Sum={sub['ret80'].sum()*100:+6.1f}%")

    dates_f = px["dates"][: i1_cut + 1].copy()
    c300_f = px["c300_c"][: i1_cut + 1].copy()
    del df, px, b52_fu, elo_f, awh_f, ta_f
    gc.collect()
    return {"rows": rows, "trcs": trcs, "dates": dates_f, "c300": c300_f, "veto_events": veto_events, "drift_l53": drift_l53, "parity": par}


def _calc_regime_stats(sub: pd.DataFrame, col: str, c300_col: str = "c300_ret") -> dict[str, Any]:
    """Compute compounding mult, cumulative %, MDD %, active-day WR %, and CSI300 excess on slice `sub`."""
    r = sub[col].dropna().to_numpy(np.float64)
    if len(r) == 0:
        return {"nDays": 0, "mult": 1.0, "ret_pct": 0.0, "ex300_pct": 0.0, "mdd_pct": 0.0, "act_days": 0, "act_wr_pct": 0.0}
    c3 = sub.loc[sub[col].notna(), c300_col].fillna(0.0).to_numpy(np.float64)
    nav = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    mult = float(nav[-1])
    cm = float(np.prod(1.0 + c3))
    act = r[r != 0.0]
    return {
        "nDays": int(len(r)),
        "mult": round(mult, 2),
        "ret_pct": round((mult - 1.0) * 100.0, 2),
        "ex300_pct": round(((mult - 1.0) - (cm - 1.0)) * 100.0, 2),
        "mdd_pct": round(mdd, 2),
        "act_days": int(len(act)),
        "act_wr_pct": round(float((act > 0).mean() * 100.0), 1) if len(act) else 0.0,
    }


def build_regime_map_and_save(l53_res: dict[str, Any], live_smoke: dict[str, Any]) -> None:
    """Align L5.3 + T2_L2PB_V2 + astock S4.5+F061 at 80bps and emit full Beta vs Alpha Regime Map."""
    sys.path.insert(0, str(ROOT / "backtests_astock/rd_era_divergence_2025_2026_20261214/gate5_critic"))
    import _era_gate5_lib as eg5

    t2z = np.load("/tmp/rd065_t2_v2_traces.npz", allow_pickle=True)
    dates = np.array([str(x) for x in l53_res["dates"]])
    assert np.array_equal(dates, np.array([str(x) for x in t2z["dates"]])), "Date grid mismatch"
    c300 = l53_res["c300"].astype(np.float64)
    c300_ret = np.zeros(len(c300), dtype=np.float64)
    c300_ret[1:] = c300[1:] / np.maximum(c300[:-1], 1e-9) - 1.0

    eg = eg5.init_era_gate5()
    base = eg["ctx"]["base"]
    cal_h = [str(d)[:10] for d in base["cal_h"]]
    cal_l = [str(d)[:10] for d in base["cal_l"]]
    assert len(eg["rb2"]["dr"]) == len(cal_h) and len(eg["rb3"]["dr"]) == len(cal_l), "S4.5 calendar len mismatch"
    s45_map = {d: float(v) for d, v in zip(cal_h, eg["rb2"]["dr"])}
    s45_map.update({d: float(v) for d, v in zip(cal_l, eg["rb3"]["dr"])})

    trcs = l53_res["trcs"]
    panel = pd.DataFrame({
        "date": dates,
        "c300_ret": c300_ret,
        "ew_dd20": t2z["ew_dd20_day"].astype(np.float64),
        "ew_r5": t2z["ew_r5_day"].astype(np.float64),
        "ew_abv20": t2z["ew_abv20_day"].astype(np.float64),
        "mkt_amt": t2z["mkt_amt_day"].astype(np.float64),
        "L52_EW80": trcs["L5.2_BASE"]["p80"],
        "L53_EW80": trcs["L5.3_TOTAL"]["p80"],
        "L53_1S80": trcs["L5.3_TOTAL"]["act1s_80"],
        "L53_POL_EW80": trcs["L5.3_POL_ONLY"]["p80"],
        "L53_NONPOL_EW80": trcs["L5.3_NONPOL_SG_PB_US"]["p80"],
        "T2_BASE_EW80": t2z["T2_L2PB_BASE_17T_5D_p80"],
        "T2_DD6R5_EW80": t2z["T2_V2_DD6R5_17T_5D_p80"],
        "T2_DD6R5_1S80": t2z["T2_V2_DD6R5_17T_5D_act1s_80"],
        "T2_DD6_EW80": t2z["T2_V2_DD6_17T_5D_p80"],
        "S45_ALPHA_80": np.array([s45_map.get(d, np.nan) for d in dates], dtype=np.float64),
    })
    panel = panel[~((panel["date"] >= s2.ref.CUTOFF_924_LO) & (panel["date"] <= s2.ref.CUTOFF_924_HI))].reset_index(drop=True)
    panel["BETA_50_50_EW80"] = 0.5 * panel["L53_EW80"] + 0.5 * panel["T2_DD6R5_EW80"]
    panel["BETA_50_50_1S80"] = 0.5 * panel["L53_1S80"] + 0.5 * panel["T2_DD6R5_1S80"]
    panel["JOINT_50A_50B_80"] = np.where(panel["S45_ALPHA_80"].notna(), 0.5 * panel["S45_ALPHA_80"] + 0.25 * panel["L53_1S80"] + 0.25 * panel["T2_DD6R5_EW80"], np.nan)

    is_tw = (panel["ew_dd20"] > -0.06) & (panel["ew_r5"] >= 0.0) & (panel["mkt_amt"] >= 13000.0)
    is_cr = panel["ew_dd20"] <= -0.06
    is_cr8 = panel["ew_dd20"] <= -0.08
    is_ch = (panel["ew_dd20"] > -0.06) & (~is_tw)

    slices = [
        ("ALL_FULL_5Y", panel["date"] >= IS_LO),
        ("ALL_DEV25", (panel["date"] >= IS_LO) & (panel["date"] <= DEV_CUT)),
        ("ALL_26H1", (panel["date"] >= "2026-01-01") & (panel["date"] <= "2026-06-30")),
        ("ALL_26_07", (panel["date"] >= "2026-07-01") & (panel["date"] <= "2026-07-31")),
        ("ALL_26_0812", (panel["date"] >= "2026-08-01") & (panel["date"] <= FULL_END)),
        ("ALL_OOS26", panel["date"] >= OOS26_LO),
        ("REG_BETA_TAILWIND", is_tw),
        ("REG_BETA_CHOP", is_ch),
        ("REG_BETA_CRASH_DD6", is_cr),
        ("REG_BETA_CRASH_DD8", is_cr8),
        ("OOS26_TAILWIND", (panel["date"] >= OOS26_LO) & is_tw),
        ("OOS26_CHOP", (panel["date"] >= OOS26_LO) & is_ch),
        ("OOS26_CRASH_DD6", (panel["date"] >= OOS26_LO) & is_cr),
        ("S45_ACTIVE_ALL", panel["S45_ALPHA_80"].notna()),
        ("S45_ACTIVE_TAILWIND", panel["S45_ALPHA_80"].notna() & is_tw),
        ("S45_ACTIVE_CHOP", panel["S45_ALPHA_80"].notna() & is_ch),
        ("S45_ACTIVE_CRASH_DD6", panel["S45_ALPHA_80"].notna() & is_cr),
    ]
    strat_cols = ["S45_ALPHA_80", "L53_1S80", "L53_EW80", "L53_POL_EW80", "L53_NONPOL_EW80", "T2_BASE_EW80", "T2_DD6R5_EW80", "T2_DD6R5_1S80", "BETA_50_50_EW80", "JOINT_50A_50B_80"]
    reg_rows = []
    for sl_nm, sl_m in slices:
        sub = panel.loc[sl_m]
        for sc_col in strat_cols:
            if sl_nm in ("ALL_FULL_5Y", "ALL_DEV25") and sc_col in ("S45_ALPHA_80", "JOINT_50A_50B_80"):
                continue
            st = _calc_regime_stats(sub, sc_col)
            reg_rows.append({"Table": "REGIME_MAP_80BPS", "Slice": sl_nm, "Strategy": sc_col, **st})

    s45_sub = panel.loc[panel["S45_ALPHA_80"].notna(), ["S45_ALPHA_80", "L53_1S80", "L53_EW80", "T2_DD6R5_EW80", "BETA_50_50_EW80"]]
    corr_mat = s45_sub.corr().round(4)
    print("\n=== CORRELATION MATRIX (80bps daily returns on S4.5 active days, n={}) ===".format(len(s45_sub)))
    print(corr_mat.to_string())
    for sl_nm in ("S45_ACTIVE_ALL", "S45_ACTIVE_TAILWIND", "S45_ACTIVE_CHOP", "S45_ACTIVE_CRASH_DD6", "ALL_26H1", "ALL_26_07", "ALL_26_0812", "ALL_OOS26", "REG_BETA_CRASH_DD6"):
        sub_r = [r for r in reg_rows if r["Slice"] == sl_nm and r["Strategy"] in ("S45_ALPHA_80", "L53_1S80", "L53_POL_EW80", "L53_NONPOL_EW80", "T2_DD6R5_EW80", "T2_BASE_EW80", "BETA_50_50_EW80", "JOINT_50A_50B_80")]
        line = " | ".join(f"{r['Strategy'].replace('_EW80','').replace('_80','')}:{r['mult']:.2f}x({r['ret_pct']:+.1f}%)" for r in sub_r)
        print(f"  [{sl_nm:20s} nD={sub_r[0]['nDays']:3d}] {line}")

    out_csv = pd.concat([pd.DataFrame(l53_res["rows"]), pd.DataFrame(reg_rows)], ignore_index=True)
    out_csv.to_csv(OUT_DIR / "rd065_l53_and_regime_map.csv", index=False, encoding="utf-8-sig")
    audit = {
        "live_smoke": live_smoke,
        "l52_parity": l53_res["parity"],
        "l53_trunc_2024_drift": l53_res["drift_l53"],
        "l53_veto_events": l53_res["veto_events"],
        "corr_matrix": corr_mat.to_dict(),
    }
    (OUT_DIR / "rd065_l53_staging_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {OUT_DIR / 'rd065_l53_and_regime_map.csv'} & rd065_l53_staging_audit.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "live"], default="full")
    args = ap.parse_args()
    if args.mode == "live":
        run_live_smoke_only()
        return
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", "live"], capture_output=True, text=True, check=True)
    print(proc.stdout.strip())
    live_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("[LIVE_SMOKE_JSON]")][0]
    live_smoke = json.loads(live_line.replace("[LIVE_SMOKE_JSON]", ""))

    mr = pd.read_parquet(ROOT / "data/feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date", "mkt_amt_yi"]).drop_duplicates("trade_date")
    amt_map = dict(zip(mr["trade_date"].astype(str).str[:10], mr["mkt_amt_yi"].astype(float)))
    l53_res = run_l53_pit_and_truncation(amt_map)
    build_regime_map_and_save(l53_res, live_smoke)


if __name__ == "__main__":
    main()
