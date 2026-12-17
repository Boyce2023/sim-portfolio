#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_gate_lib.py — Shared S6.1 simulator, 20cm exit parity, BH-FDR, and Top-2 trim helpers for W3."""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")
OUT_DIR = Path(__file__).resolve().parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AUTH_PQ = SIM / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"

RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
RD_OH = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
W4_QA = RD_OH / "w4_portfolio_ablation_and_qa"
GATE5_DIR = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"
T4_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
WAVE5B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
W4D = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
PB20_DIR = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"
W2B_EXIT = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2b_main_exit_and_switch"
WAVE3C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave3c_exit_and_interaction_audit"

for _p in (RD_PREV, W4_QA, GATE5_DIR, T4_DIR, W3_DIR, WAVE5B, W4D, YF_DIR, PB20_DIR, W2B_EXIT, WAVE3C, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import fast_20cm_ranglu_today as f20  # noqa: E402
import s44_rules_engine as eng  # noqa: E402
from _qa_s61_variants import _adj, _r_3to4, _r_l1  # noqa: E402

SD_L4 = 6.324420882616706
SD_L2 = 5.979453827899261
SD_L1 = 6.102494720850167
THR_L1 = 20.21573693817147

RANGLU_SIDS = ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen")


def pwl(x: Any, xp: list[float], fp: list[float]) -> Any:
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


def fee80_to_120(r80: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + np.asarray(r80, dtype=float)) / 0.992 * 0.988 - 1.0


def apply_f_joint(df_pool: pd.DataFrame, fmap: dict[tuple[str, str, str], dict[str, Any]]) -> pd.DataFrame:
    """Apply exact W4-approved OH3 F_Joint penalties onto P0 pool."""
    d = df_pool.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    fcols = ["dd20_hl", "dd60_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"]
    for c in fcols:
        if c not in d.columns or d[c].isna().any():
            vals = [fmap.get((str(r.sid), str(r.buy_date), str(r.code6)), {}).get(c, np.nan) for r in d.itertuples(index=False)]
            d[c] = d[c].fillna(pd.Series(vals, index=d.index)) if c in d.columns else vals
    m_qs = (d["dd20_hl"] < -0.35) | ((d["dd20_hl"] < -0.25) & (d["runup_20d_hl"] >= 0.25) & (d["overhead_amt_ratio_20d"] >= 0.85))
    d = _adj(d, "s_1to2", m_qs, -45.0, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")
    d = _r_3to4(d, "pos20_cc")
    d = _r_l1(d, "pen4")
    return d.reset_index(drop=True)


def compute_days_since_peak_60d_pit(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
    """Strictly causal (ws_date < sig_date) days_since_peak_60d matching s61_overhead_features_all.parquet."""
    if not pairs:
        return {}
    need_c6 = sorted({str(c6).zfill(6) for _, c6 in pairs})
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "high", "qfq_factor"],
        filters=[("code6", "in", need_c6)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort")
    by_c6: dict[str, tuple[list[str], dict[str, int], np.ndarray]] = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        hi_adj = (g["high"].to_numpy(float) / np.where(g["qfq_factor"].to_numpy(float) > 0, g["qfq_factor"].to_numpy(float), 1.0))
        by_c6[c6] = (dts, {d: i for i, d in enumerate(dts)}, hi_adj)
    out: dict[tuple[str, str], float] = {}
    for sd, c6 in pairs:
        rec = by_c6.get(str(c6).zfill(6))
        if not rec:
            continue
        dts, d2i, hi = rec
        pos = d2i.get(str(sd)[:10])
        if pos is None or pos < 1:
            continue
        # Strictly ws_date < sig_date (up to pos-1)
        lo = max(0, pos - 60)
        win = hi[lo:pos]
        if len(win) == 0:
            continue
        pk_idx = int(np.argmax(win))
        out[(str(sd)[:10], str(c6).zfill(6))] = float((len(win) - 1) - pk_idx)
    return out


def build_d20_and_risk_5y() -> tuple[dict[str, dict[str, Any]], dict[str, bool], dict[tuple[str, str], float], list[str], dict[str, float]]:
    """Build complete 20cm daily dict (from daily_idx20_full + SFC_PQ extension to 2026-12-16) and causal risk maps."""
    didx = pickle.load(open(QUAR / "rd_20cm_sector_playbooks_20261204/_cache/daily_idx20_full.pkl", "rb"))
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "adj_close", "is_zt", "is_dt", "is_yizi", "lhb_inst_net_yi", "amt_yi"],
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"])],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    ns = sfc[~sfc["is_st"].eq(True)]
    m20_dt = ns[(ns["mkt"] == "20cm") & ns["is_dt"].eq(True)].groupby("date").size().to_dict()
    m10_dt = ns[(ns["mkt"] != "20cm") & ns["is_dt"].eq(True)].groupby("date").size().to_dict()
    all_dts = sorted(sfc["date"].unique().tolist())
    mr = {d: (m20_dt.get(d, 0) >= 3 or m10_dt.get(d, 0) >= 20) for d in all_dts}
    si = {(r.date, r.code6): float(r.lhb_inst_net_yi) for r in ns[ns["lhb_inst_net_yi"].notna()][["date", "code6", "lhb_inst_net_yi"]].itertuples(index=False)}
    mkt_amt_t = (ns.groupby("date")["amt_yi"].sum() / 10000.0).to_dict()

    # Build/extend d20 from SFC_PQ; prefer exact didx up to 2026-12-03, append >2026-12-03 or missing codes
    s20 = sfc[sfc["mkt"] == "20cm"].copy()
    d20: dict[str, dict[str, Any]] = {}
    for c6, g in s20.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        pc = g["pre_close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        adjf = np.where(cl > 0, ac / cl, 1.0)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        dt_px = np.round(pc * 0.80, 2)
        is_dt_ex = is_dt | ((cl > 0) & (pc > 0) & (cl <= dt_px + 1e-6))
        is_yz_dt = is_dt_ex & (hi <= lo + 1e-6)
        base_dc = didx.get(c6)
        if base_dc is not None and dts and base_dc["dates"][-1] < dts[-1]:
            last_d = base_dc["dates"][-1]
            ext_i = [i for i, d in enumerate(dts) if d > last_d]
            if ext_i:
                sl = slice(ext_i[0], len(dts))
                n_dts = base_dc["dates"] + dts[sl]
                d20[c6] = {
                    "dates": n_dts,
                    "d2i": {d: i for i, d in enumerate(n_dts)},
                    "open": np.concatenate([base_dc["open"], op[sl]]),
                    "high": np.concatenate([base_dc["high"], hi[sl]]),
                    "low": np.concatenate([base_dc["low"], lo[sl]]),
                    "close": np.concatenate([base_dc["close"], cl[sl]]),
                    "adjf": np.concatenate([base_dc["adjf"], adjf[sl]]),
                    "ao": np.concatenate([base_dc["ao"], (op * adjf)[sl]]),
                    "ac": np.concatenate([base_dc["ac"], ac[sl]]),
                    "is_zt": np.concatenate([base_dc["is_zt"], is_zt[sl]]),
                    "is_dt_exact": np.concatenate([base_dc["is_dt_exact"], is_dt_ex[sl]]),
                    "is_yizi_dt": np.concatenate([base_dc["is_yizi_dt"], is_yz_dt[sl]]),
                    "dt_px": np.round(np.concatenate([np.concatenate([[cl[0]], base_dc["close"][:-1]]), pc[sl]]) * 0.80, 2),
                }
            else:
                d20[c6] = {**base_dc, "dt_px": np.round(np.concatenate([[base_dc["close"][0]], base_dc["close"][:-1]]) * 0.80, 2)}
        elif base_dc is not None:
            d20[c6] = {**base_dc, "dt_px": np.round(np.concatenate([[base_dc["close"][0]], base_dc["close"][:-1]]) * 0.80, 2)}
        else:
            d20[c6] = {
                "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
                "open": op, "high": hi, "low": lo, "close": cl, "adjf": adjf,
                "ao": op * adjf, "ac": ac, "is_zt": is_zt,
                "is_dt_exact": is_dt_ex, "is_yizi_dt": is_yz_dt, "dt_px": dt_px,
            }
    return d20, mr, si, all_dts, {k: float(v) for k, v in mkt_amt_t.items()}


def sim_20cm_exit_row(
    d20: dict[str, dict[str, Any]], mr: dict[str, bool], si: dict[tuple[str, str], float],
    c6: str, bd: str, sid: str, open_ret: float, cal_set: set[str], apply_m30: bool = True,
) -> dict[str, Any] | None:
    """Simulate exact 80bps exit (V1.1 4-branch for L4/L1-deep, Simple2/M30 for L2/L1) returning exit fields."""
    dc = d20.get(c6)
    if dc is None or bd not in dc["d2i"]:
        return None
    b0 = dc["d2i"][bd]
    if sid == "s_20cm_l4_v11" or (sid == "s_20cm_l1_lowopen" and -0.10 - 1e-9 <= open_ret <= -0.03 + 1e-9):
        ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=0.0080)
        br, is_b2 = ex["branch"], ex["is_b2"]
    else:
        ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=0.0080, entry_type="open")
        br, is_b2 = "Simple2", False
    if not np.isfinite(ex["net_ret"]):
        return None
    res = {
        "exit_date": str(ex["exit_date"])[:10],
        "exit_hhmm": int(ex["exit_hhmm"]),
        "net_ret": float(ex["net_ret"]),
        "mtm_pairs_json": json.dumps(ex["mtm"]),
        "v11_branch": br,
        "is_b2_multiday": bool(is_b2),
        "d1_is_zt": bool(dc["is_zt"][b0]),
    }
    if sid == "s_20cm_l2_inst" and apply_m30:
        res_m = apply_l2_m30_on_dict({**res, "buy_date": bd, "buy_hhmm": 925, "code6": c6}, dc, cal_set)
        return {**res, **{k: res_m[k] for k in ("exit_date", "exit_hhmm", "net_ret", "mtm_pairs_json")}}
    return res


def _pre_c_dc(dc: dict[str, Any], k: int) -> float:
    if k <= 0:
        return float(dc["open"][0])
    return float(dc["ac"][k - 1]) / float(dc["adjf"][k])


def _build_mtm_dc(dc: dict[str, Any], b0: int, buy_adj: float, ex_k: int, ex_px_raw: float, fee: float, cal_set: set[str]) -> tuple[float, list[list[Any]]]:
    ex_adj = float(ex_px_raw) * float(dc["adjf"][ex_k])
    nr = (ex_adj / buy_adj) * (1.0 - fee) - 1.0
    pairs: list[list[Any]] = []
    prev_adj = buy_adj
    for tk in range(b0, ex_k + 1):
        ds_s = dc["dates"][tk]
        if tk < ex_k:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            m = ac_t / prev_adj
            prev_adj = ac_t
        else:
            m = (ex_adj * (1.0 - fee)) / prev_adj
        if ds_s in cal_set:
            pairs.append([ds_s, float(m)])
    return float(nr), pairs


def apply_l2_m30_on_dict(row: dict[str, Any], dc: dict[str, Any] | None, cal_set: set[str], thr: float = -0.03) -> dict[str, Any]:
    """Exact S6.0 L2_WEAK_OPEN_M30 (-3.0% auction cut on D+1 if D0 non-ZT)."""
    bd, ed_nat = str(row["buy_date"])[:10], str(row["exit_date"])[:10]
    segs = json.loads(row["mtm_pairs_json"]) if isinstance(row["mtm_pairs_json"], str) else list(row["mtm_pairs_json"])
    if dc is None or bd not in dc["d2i"] or ed_nat not in dc["d2i"] or not segs:
        return row
    b0, e_nat = dc["d2i"][bd], dc["d2i"][ed_nat]
    if bool(dc["is_zt"][b0]) or b0 + 1 > e_nat:
        return row
    k1 = b0 + 1
    pc1 = _pre_c_dc(dc, k1)
    o1 = float(dc["open"][k1])
    dt1 = float(dc["dt_px"][k1]) if "dt_px" in dc else round(pc1 * 0.80, 2)
    if pc1 > 0 and (o1 / pc1 - 1.0) < thr and o1 > dt1 + 0.005:
        buy_adj = float(dc["ao"][b0]) if int(row.get("buy_hhmm", 925)) <= 925 else float(dc["ac"][b0]) / float(segs[0][1])
        nr, pairs = _build_mtm_dc(dc, b0, buy_adj, k1, o1, 0.0080, cal_set)
        return {**row, "exit_date": dc["dates"][k1], "exit_hhmm": 925, "net_ret": float(nr), "mtm_pairs_json": json.dumps(pairs)}
    return row


def eval_standalone_leg(
    df: pd.DataFrame, cal: list[str], hs300_map: dict[str, float],
    lo: str, hi: str, n_slots: int = 1,
) -> dict[str, Any]:
    """Evaluate single-strategy 1-slot MTM NAV (80 & 120bps), DEW, CSI300 excess, L8%, Top-2 win trim."""
    if df.empty:
        return {"n": 0, "pool_n": 0, "wr80%": 0.0, "wr120%": 0.0, "avg80%": 0.0, "avg120%": 0.0, "med120%": 0.0,
                "l8_120%": 0.0, "nav80x": 1.0, "nav120x": 1.0, "mdd120%": 0.0, "cal120": 0.0, "c300_x": 1.0,
                "ex300_120pp": 0.0, "dew120%": 0.0, "dew_nav120x": 1.0, "top2trim_120x": 1.0, "top2trim_avg120%": 0.0}
    sub = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
    if sub.empty:
        return {"n": 0, "pool_n": 0, "wr80%": 0.0, "wr120%": 0.0, "avg80%": 0.0, "avg120%": 0.0, "med120%": 0.0,
                "l8_120%": 0.0, "nav80x": 1.0, "nav120x": 1.0, "mdd120%": 0.0, "cal120": 0.0, "c300_x": 1.0,
                "ex300_120pp": 0.0, "dew120%": 0.0, "dew_nav120x": 1.0, "top2trim_120x": 1.0, "top2trim_avg120%": 0.0}

    # 1-slot FIFO MTM simulation using tie-break score -> tie_amt_bps
    sort_sc = sub["score"].astype(float) + (sub["l2_tiebreak_bonus"].fillna(0.0).astype(float) if "l2_tiebreak_bonus" in sub else 0.0)
    sub = sub.assign(_sc=sort_sc).sort_values(["buy_date", "_sc", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")

    cal_w = [d for d in cal if lo <= d <= hi]
    d2i = {d: i for i, d in enumerate(cal_w)}
    c3_arr = np.array([float(hs300_map.get(d, 0.0)) for d in cal_w], dtype=float)
    c3_x = float(np.prod(1.0 + c3_arr)) if len(c3_arr) else 1.0

    # FIFO slot selection
    taken = []
    cur_ed, cur_eh = "", 0
    for r in sub.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        bh = int(getattr(r, "buy_hhmm", 925))
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
            taken.append(r)
            cur_ed = str(r.exit_date)[:10]
            cur_eh = int(getattr(r, "exit_hhmm", 1500))

    dm80 = np.ones(len(cal_w), dtype=float)
    dm120 = np.ones(len(cal_w), dtype=float)
    r80_list, r120_list = [], []
    scale120 = 0.988 / 0.992
    for r in taken:
        r80 = float(r.net_ret)
        r120 = float(fee80_to_120(r80))
        r80_list.append(r80)
        r120_list.append(r120)
        segs = json.loads(r.mtm_pairs_json) if isinstance(r.mtm_pairs_json, str) else list(r.mtm_pairs_json)
        ed = str(r.exit_date)[:10]
        if segs:
            for d_s, mult in segs:
                ti = d2i.get(str(d_s)[:10])
                if ti is not None:
                    dm80[ti] *= float(mult)
                    dm120[ti] *= float(mult)
            ei = d2i.get(ed)
            if ei is not None:
                dm120[ei] *= scale120
        else:
            ei = d2i.get(ed)
            if ei is not None:
                dm80[ei] *= (1.0 + r80)
                dm120[ei] *= (1.0 + r120)

    eq80 = np.cumprod(dm80)
    eq120 = np.cumprod(dm120)
    nav80 = float(eq80[-1]) if len(eq80) else 1.0
    nav120 = float(eq120[-1]) if len(eq120) else 1.0
    pk120 = np.maximum.accumulate(np.concatenate([[1.0], eq120]))[1:] if len(eq120) else np.array([1.0])
    mdd120 = float(np.min(eq120 / pk120 - 1.0) * 100.0) if len(eq120) else 0.0
    yrs = max(len(cal_w) / 242.0, 1e-6)
    cagr120 = (nav120 ** (1.0 / yrs) - 1.0) * 100.0 if nav120 > 0 else -100.0
    cal120 = float(cagr120 / abs(mdd120)) if mdd120 < -1e-6 else 99.0

    r80_a = np.asarray(r80_list, dtype=float)
    r120_a = np.asarray(r120_list, dtype=float)
    sub["r120"] = fee80_to_120(sub["net_ret"].to_numpy(float))
    dew_s = sub.groupby("buy_date")["r120"].mean()
    sr120 = np.sort(r120_a)
    t2_trim_arr = sr120[:-2] if len(sr120) > 2 else sr120
    top2_nav120 = float(np.prod(1.0 + t2_trim_arr)) if len(t2_trim_arr) else 1.0

    return {
        "n": int(len(r80_a)),
        "pool_n": int(len(sub)),
        "wr80%": round(float((r80_a > 0).mean() * 100.0), 1) if len(r80_a) else 0.0,
        "wr120%": round(float((r120_a > 0).mean() * 100.0), 1) if len(r120_a) else 0.0,
        "avg80%": round(float(r80_a.mean() * 100.0), 2) if len(r80_a) else 0.0,
        "avg120%": round(float(r120_a.mean() * 100.0), 2) if len(r120_a) else 0.0,
        "med120%": round(float(np.median(r120_a) * 100.0), 2) if len(r120_a) else 0.0,
        "l8_120%": round(float((r120_a < -0.08).mean() * 100.0), 1) if len(r120_a) else 0.0,
        "nav80x": round(nav80, 4),
        "nav120x": round(nav120, 4),
        "mdd120%": round(mdd120, 2),
        "cal120": round(cal120, 2),
        "c300_x": round(c3_x, 4),
        "ex300_120pp": round((nav120 - c3_x) * 100.0, 2),
        "dew120%": round(float(dew_s.mean() * 100.0), 2) if len(dew_s) else 0.0,
        "dew_nav120x": round(float(np.prod(1.0 + dew_s.to_numpy(float))), 4) if len(dew_s) else 1.0,
        "top2trim_120x": round(top2_nav120, 4),
        "top2trim_avg120%": round(float(t2_trim_arr.mean() * 100.0), 2) if len(t2_trim_arr) else 0.0,
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjustment preserving NaNs."""
    n = len(pvals)
    arr = np.asarray(pvals, dtype=float)
    valid = np.flatnonzero(np.isfinite(arr))
    out = np.full(n, np.nan, dtype=float)
    if len(valid) == 0:
        return out.tolist()
    m = len(valid)
    order = valid[np.argsort(arr[valid])]
    adj = np.empty(m, dtype=float)
    for k, idx in enumerate(order, 1):
        adj[k - 1] = arr[idx] * m / k
    for k in range(m - 2, -1, -1):
        adj[k] = min(adj[k], adj[k + 1])
    adj = np.clip(adj, 0.0, 1.0)
    for k, idx in enumerate(order):
        out[idx] = round(float(adj[k]), 6)
    return out.tolist()
