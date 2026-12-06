#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l47_common.py — Read-only adapter, fast parity-checked sim/queue & L4.1 subfactor ablator."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
POL_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_pol_rerank_and_t2_branch_entry_20261204")
FINAL_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204")
for _p in (str(THIS_DIR), str(POL_DIR), str(FINAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pol_t2_common import (  # noqa: E402
    B1_SPEC, E0_EXIT, FROZEN_FINAL_SPECS, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    apply_pol_fix_scheme, build_final_context, build_l45_queue, build_policy_ctx,
    calc_fee_rates, eval_paired_top1_with_veto, perturb_final_spec, pwl, rss_mb,
    run_pol_t2_sim, sample_mc_world, score_l41_scheme, slice_d15_metrics,
)
from part1_pol_fixes import build_pf_specs, make_veto_fn  # noqa: E402
from l43_sim_engine import _eval_exit_l43  # noqa: E402
from w10_sim_engine import _compute_mae  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def build_fast_queue_static(ctx: dict[str, Any], end_cutoff: str) -> dict[str, Any]:
    """Precompute row arrays for ultra-fast causal queue construction."""
    b = ctx["b"]
    df, px = b["df"], b["px"]
    d2i, c2m, T = px["d2i"], px["c2m"], int(px["T"])
    ds_arr = df["date"].astype(str).to_numpy()
    c6_arr = df["code6"].astype(str).str.zfill(6).to_numpy()
    nm_arr = df["name"].astype(str).to_numpy() if "name" in df.columns else c6_arr
    sw_arr = df["sw2"].astype(str).to_numpy() if "sw2" in df.columns else np.full(len(df), "未知", dtype=object)

    sig_ti = np.array([d2i.get(str(d), -1) for d in ds_arr], dtype=np.int32)
    ent_ti = sig_ti + 1
    m_arr = np.array([c2m.get(str(c), -1) for c in c6_arr], dtype=np.int32)

    valid_row = (ds_arr <= end_cutoff) & (sig_ti >= 0) & (ent_ti < T - 1) & (m_arr >= 0)
    ht, bo, ao, pac = px["ht"], px["buyable_open"], px["ao"], px["pac"]

    buy_ok = np.zeros(len(df), dtype=bool)
    p_in = np.zeros(len(df), dtype=np.float64)
    gap_pct = np.zeros(len(df), dtype=np.float64)
    vr = np.flatnonzero(valid_row)
    et_v, m_v = ent_ti[vr], m_arr[vr]
    ok_px = ht[et_v, m_v] & bo[et_v, m_v] & np.isfinite(ao[et_v, m_v]) & (ao[et_v, m_v] > 0)
    vr_ok = vr[ok_px]
    et_ok, m_ok = ent_ti[vr_ok], m_arr[vr_ok]
    p_v = ao[et_ok, m_ok].astype(np.float64)
    pp_v = pac[et_ok, m_ok].astype(np.float64)
    buy_ok[vr_ok] = True
    p_in[vr_ok] = p_v
    gap_pct[vr_ok] = np.where(np.isfinite(pp_v) & (pp_v > 0), np.round((p_v / pp_v - 1.0) * 100.0, 2), 0.0)

    return {
        "ds": ds_arr, "c6": c6_arr, "name": nm_arr, "sw2": sw_arr,
        "sig_ti": sig_ti, "ent_ti": ent_ti, "m": m_arr,
        "buy_ok": buy_ok, "p_in": p_in, "gap_pct": gap_pct,
        "tie": np.nan_to_num(b["feat"]["tie_ortho"].astype(np.float64), nan=0.0),
    }


def build_queue_fast(
    qs: dict[str, Any], sc: np.ndarray, tier: np.ndarray, br: np.ndarray,
    hd: np.ndarray, rc: np.ndarray, thr: float = 95.0,
    tie_arr: np.ndarray | None = None, top_k: int = 999,
) -> dict[int, list[dict[str, Any]]]:
    """Build exact parity candidate queue in ~2ms using numpy lexsort."""
    m_ok = np.isfinite(sc) & (sc >= float(thr)) & qs["buy_ok"]
    idxs = np.flatnonzero(m_ok)
    if not len(idxs):
        return {}
    tie_v = qs["tie"][idxs] if tie_arr is None else np.nan_to_num(tie_arr[idxs].astype(np.float64), nan=0.0)
    et_v = qs["ent_ti"][idxs]
    tr_v = tier[idxs]
    sc_v = sc[idxs]
    c6_v = qs["c6"][idxs]

    # Sort order: ent_ti asc, tier desc, sc desc, tie desc, code6 asc
    order = np.lexsort((c6_v, -tie_v, -sc_v, -tr_v, et_v))
    idxs = idxs[order]
    et_s = qs["ent_ti"][idxs]
    tr_s = tier[idxs]
    sc_s = sc[idxs]
    tie_s = tie_v[order]

    q: dict[int, list[dict[str, Any]]] = {}
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(idxs)]])
    for s, e in zip(starts, ends):
        e_cap = min(e, s + top_k)
        lst: list[dict[str, Any]] = []
        for k_pos, idx_row in enumerate(idxs[s:e_cap]):
            rk = k_pos + 1
            tied = False
            if s + k_pos + 1 < e_cap:
                nxt = s + k_pos + 1
                if tr_s[s + k_pos] == tr_s[nxt] and abs(sc_s[s + k_pos] - sc_s[nxt]) <= 1e-9 and abs(tie_s[s + k_pos] - tie_s[nxt]) <= 1e-9:
                    tied = True
            lst.append({
                "m": int(qs["m"][idx_row]), "code": str(qs["c6"][idx_row]),
                "sig_t": int(qs["sig_ti"][idx_row]), "ent_t": int(et_s[s + k_pos]),
                "branch": str(br[idx_row]), "score": float(sc_s[s + k_pos]),
                "tie": float(tie_s[s + k_pos]), "tier": int(tr_s[s + k_pos]),
                "res_cnt": int(rc[idx_row]), "rank": rk,
                "p_in": float(qs["p_in"][idx_row]), "gap_pct": float(qs["gap_pct"][idx_row]),
                "hold_days": int(hd[idx_row]), "name": str(qs["name"][idx_row]),
                "sw2": str(qs["sw2"][idx_row]), "tied_code6": tied,
            })
        q[int(et_s[s])] = lst
    return q


def run_l47_sim(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    exclude_924: bool = True, min_gap_pct: float = -2.0, max_gap_pct: float = 4.5,
    veto_fn: Callable[[dict[str, Any]], bool] | None = None,
    exit_cfg: dict[str, Any] | None = None, cooldown_days: int = 1,
    compute_mae_flag: bool = True,
) -> dict[str, Any]:
    """Causal single-slot simulator supporting custom exit_cfg, gap bounds & cooldown."""
    b = ctx["b"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    ecfg = E0_EXIT if exit_cfg is None else exit_cfg
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    cash, pos, last_exit_t = 1.0, None, -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    n_code6_ties = 0

    def _pick(t: int) -> dict[str, Any] | None:
        if exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10"):
            return None
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < float(thr):
                continue
            if exclude_924 and ("2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10"):
                continue
            if cand["gap_pct"] > max_gap_pct or cand["gap_pct"] < min_gap_pct:
                continue
            if veto_fn is not None and veto_fn(cand):
                return None
            return cand
        return None

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else (pos["sh"] * pos["last_ac"]))

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                ex_px = float(px["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                mae_l, mae_c = _compute_mae(px, pos["ent_t"], t, m, pos["px_in"]) if compute_mae_flag else (0.0, 0.0)
                trades.append({
                    "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
                    "name": pos["name"], "sw2": pos["sw2"],
                    "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": str(dates[t]), "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]), "res_cnt": int(pos["res_cnt"]),
                    "pick_rank": int(pos["rank"]), "open_gap_pct": float(pos["gap"]),
                    "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": pos["reason"],
                })
                cash = proc; pos = None; last_exit_t = t

        if t < i1 and pos is None and (t - last_exit_t >= cooldown_days):
            c = _pick(t)
            if c is not None:
                if c.get("tied_code6", False):
                    n_code6_ties += 1
                px_e = float(c["p_in"])
                pos = {
                    "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
                    "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": int(c["hold_days"]),
                }
                cash = 0.0

        if pos is not None:
            m = pos["m"]
            held_vec[wt] = 1.0
            ht_t = bool(px["ht"][t, m])
            cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(px["ah"][t, m]) if (ht_t and np.isfinite(px["ah"][t, m]) and px["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if not pos["pending"]:
                trig, rsn = _eval_exit_l43(pos, t, px, ma5, ctx43, max_sc, ecfg)
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn
        else:
            end_eq = cash
        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        m = pos["m"]
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        mae_l, mae_c = _compute_mae(px, pos["ent_t"], i1, m, pos["px_in"]) if compute_mae_flag else (0.0, 0.0)
        trades.append({
            "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
            "name": pos["name"], "sw2": pos["sw2"],
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
            "exit_date": str(dates[i1]), "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]), "res_cnt": int(pos["res_cnt"]),
            "pick_rank": int(pos["rank"]), "open_gap_pct": float(pos["gap"]),
            "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec,
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1], "n_code6_ties": n_code6_ties,
    }


def eval_variant_metrics(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
    vf: Callable[[dict[str, Any]], bool] | None = None,
    exit_cfg: dict[str, Any] | None = None,
    min_gap: float = -2.0, max_gap: float = 4.5, cooldown: int = 1, thr: float = 95.0,
) -> dict[str, Any]:
    """Run full 30bps + 120bps simulation and return comprehensive D15 metrics."""
    r30 = run_l47_sim(ctx, qd, IS_LO, VLT_HI, 30.0, thr, True, min_gap, max_gap, vf, exit_cfg, cooldown, True)
    r120 = run_l47_sim(ctx, qd, IS_LO, VLT_HI, 120.0, thr, True, min_gap, max_gap, vf, exit_cfg, cooldown, False)
    mf = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
    mi = slice_d15_metrics(r30, IS_LO, IS_HI, False)
    mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
    mvl = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
    m120_f = slice_d15_metrics(r120, IS_LO, VLT_HI, True)
    m120_v = slice_d15_metrics(r120, VLT_LO, VLT_HI, True)
    return {
        "full_30_mult": mf["mult"], "full_120_mult": m120_f["mult"],
        "full_ex3": mf["ex3_mult"], "full_ex5": mf["ex5_mult"],
        "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"],
        "full_n": mf["n"], "full_wr_pct": mf["wr_pct"], "full_pnl_ratio": mf["pnl_ratio"],
        "full_util_pct": mf["util_pct"], "full_c300_excess_pct": mf["csi300_excess_pct"],
        "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
        "vlt_30_mult": mvl["mult"], "vlt_120_mult": m120_v["mult"], "vlt_ex3": mvl["ex3_mult"],
        "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"], "vlt_n": mvl["n"],
        "vlt_wr_pct": mvl["wr_pct"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
        "trades": r30["trades"], "r30": r30,
    }


def build_crn_worlds_l47(ctx: dict[str, Any], n_mc: int = 50) -> list[dict[str, Any]]:
    """Build 50 deterministic CRN MC worlds matching run_all.py seed 202612043 + cached b_rk."""
    from l44_common import compute_best_comp_rk
    b = ctx["b"]
    rng = np.random.default_rng(202612043)
    all_dates = np.unique(b["feat"]["ds"])
    pf_keys = ("t4_th", "sw_th", "pen_val", "pm_bon1", "pm_bon3", "fc_th", "bench_th", "up_th", "ew_th")
    ds_all = b["feat"]["ds"]
    worlds = []
    for _ in range(n_mc):
        world = sample_mc_world(rng, all_dates)
        pf_mults = {k: float(rng.uniform(0.9, 1.1)) for k in pf_keys}
        _ = {k: float(rng.uniform(-0.005, 0.005)) for k in ("dip_th", "str_th")}
        _ = float(-0.04 * rng.uniform(0.9, 1.1))
        scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, world["mc_w"])
        thm = float(B1_SPEC["thr"]) + world["dt"]
        kd_mask = np.array([d in world["keep_d"] for d in ds_all], dtype=bool)
        scm_bd = np.where(kd_mask, scm_b, -1e9)
        pm = world["param_mults"]
        b_rk = compute_best_comp_rk(b["ctx44"], b["rf"], 0.40 * pm["w_op"], 0.30 * pm["w_zt"], 0.30 * pm["w_t4"])
        worlds.append({
            "world": world, "kd_mask": kd_mask, "scm_bd": scm_bd,
            "brm_b": brm_b, "rcm_b": rcm_b, "trm_b": trm_b, "hdm_b": hdm_b,
            "thm": thm, "pf_mults": pf_mults, "b_rk": b_rk,
        })
    return worlds


def build_l41_subterms(ctx: dict[str, Any]) -> dict[str, Any]:
    """Decompose L4.1 (B1) into exact individual atomic subterms for surgical LOO ablation."""
    b, w2 = ctx["b"], ctx["w2"]
    df, feat = b["df"], b["feat"]
    c8 = feat["comp8"]

    def _a(col: str, default: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(default))

    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    ret, r20, r60 = _a("ret"), _a("ret_20d"), _a("ret_60d")
    d20, d60 = _a("dist_ma20"), _a("dist_ma60")
    pos60, b180 = _a("prev_pos_60d_box", 0.5), _a("brk_180d")
    is_zt, is20 = _a("is_zt"), _a("is_20cm")
    abps, lasa, lasa5 = _a("stk_amt_mkt_bps"), _a("lhb_lasa_buy_pct"), _a("lhb_lasa_5d_max")
    fc, fyl = _a("fund_cnt"), _a("fund_yoy_log")
    rt20 = _a("real_turn_20d", 99.0)
    sw_r20, sw_dd, c3_dd, ew_dd = _a("sw2_pct_r20", 0.5), _a("sw2_dd120"), _a("csi300_dd120"), _a("ew_dd20")
    inst1, inst10 = _a("stk_lhb_inst_to_amt"), _a("stk_lhb_inst_10d_to_amt20")
    t4, ext_zt, mkt_zt20 = _a("t2_dual_t4", 40.0), _a("t2_bsub_ext_zt_sh"), _a("mkt_zt20_cnt")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))

    demine_lasa = pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0]) + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
    demine_clx = _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    inst_bonus = pwl(inst1, [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(inst10, [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])

    # ROT subterms (separate reg_dual, sw2, fyl, ew_dd20)
    reg_d = w2["reg_dual"][w2["ti"]]
    rot_elig_noreg = safe & (is_zt == 0) & (_a("listed_days") >= 60.0) & (abps >= 2.0) & (abps <= 40.0) & (d20 >= -0.01) & (d60 <= 0.22) & (b180 >= 0.84) & (rt20 <= 7.5) & (ret >= -0.025) & (ret <= 0.085)
    rot_sw2_t = pwl(sw_r20, [0.20, 0.60, 0.88, 1.00], [0.0, 8.0, 11.0, 8.0]) + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.24], [0.0, 6.0, 12.0, 15.0])
    rot_fyl_t = pwl(fyl, [-0.3, 0.0, 0.4, 1.2], [-2.0, 2.0, 6.0, 8.0])
    rot_ewdd_t = pwl(ew_dd, [-0.06, -0.025, 0.0], [-4.0, 6.0, 2.0])
    rot_core_t = pwl(b180, [0.84, 0.90, 0.96, 1.00], [0.0, 8.0, 16.0, 22.0]) + pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0]) + pwl(d60, [-0.04, 0.06, 0.14, 0.22], [16.0, 14.0, 6.0, -2.0]) + pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0]) + pwl(-c3_dd, [0.0, 0.06, 0.14], [0.0, 8.0, 14.0])

    # Branch specific subterms
    sg_t4_t = pwl(t4, [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0])
    pb_t4_t = pwl(t4, [15.0, 40.0, 60.0, 80.0], [-10.0, 2.0, 10.0, 16.0])
    sg_ext_t = pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 15.0])
    pb_ext_t = pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 14.0])
    sg_mktzt_t = pwl(mkt_zt20, [4.0, 12.0, 24.0], [0.0, 4.0, 8.0])
    pol_fc_t = pwl(fc, [8.0, 30.0, 90.0], [5.0, 11.0, 17.0])
    rturn = _a("real_turn")
    sg_overheat_neg = np.minimum(0.0, pwl(d60, [0.10, 0.28, 0.45, 0.65], [12.0, 12.0, 4.0, -8.0])) + np.minimum(0.0, pwl(rturn, [4.0, 10.0, 17.0, 25.0], [10.0, 10.0, 0.0, -10.0]))
    rot_overheat_neg = np.minimum(0.0, pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0])) + np.minimum(0.0, pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0]))

    return {
        "n": len(df), "in_w8": feat["in_w8"], "b180": b180, "rt20": rt20, "is20": is20,
        "sw_r20": sw_r20, "t2_dual": t4, "lasa": lasa, "inst1": inst1, "inst10": inst10, "fyl": fyl,
        "raw_pol": c8["sc_pol"].astype(np.float64), "raw_us": c8["sc_us"].astype(np.float64),
        "raw_sg": c8["sc_sg"].astype(np.float64), "raw_pb": c8["sc_pb"].astype(np.float64),
        "reg_d": reg_d, "rot_elig_noreg": rot_elig_noreg,
        "rot_sw2_t": rot_sw2_t, "rot_fyl_t": rot_fyl_t, "rot_ewdd_t": rot_ewdd_t,
        "rot_core_t": rot_core_t, "demine_lasa": demine_lasa, "demine_clx": demine_clx,
        "inst_bonus": inst_bonus, "sg_t4_t": sg_t4_t, "pb_t4_t": pb_t4_t,
        "sg_ext_t": sg_ext_t, "pb_ext_t": pb_ext_t, "sg_mktzt_t": sg_mktzt_t, "pol_fc_t": pol_fc_t,
        "sg_overheat_neg": sg_overheat_neg, "rot_overheat_neg": rot_overheat_neg,
    }


def score_l41_ablate(
    sub: dict[str, Any], spec: dict[str, Any], mc: dict[str, float] | None = None,
    abl: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recompute L4.1 score/branch/hold/res_cnt with clean atomic subfactor ablations."""
    mc = mc or {}
    abl = abl or {}
    fp = float(mc.get("f_pol", 1.0)) * (0.0 if abl.get("zero_pol_off") else 1.0)
    fu = float(mc.get("f_us", 1.0)) * (0.0 if abl.get("zero_us_off") else 1.0)
    fb = float(mc.get("f_pb", 1.0)) * (0.0 if abl.get("zero_pb_off") else 1.0)
    fr = float(mc.get("f_rot", 1.0)) * (0.0 if abl.get("zero_rot_off") else 1.0)
    frs = float(mc.get("f_res", 1.0)) * (0.0 if abl.get("drop_res_all") else 1.0)

    d_dem = (sub["demine_lasa"] if abl.get("drop_demine_lasa") or abl.get("drop_demine_all") else 0.0) + (sub["demine_clx"] if abl.get("drop_demine_clx") or abl.get("drop_demine_all") else 0.0)
    d_inst = sub["inst_bonus"] if abl.get("drop_inst_bonus") else 0.0
    d_is20 = sub["is20"] if abl.get("drop_is20") else 0.0

    iw = sub["in_w8"]
    sc_pol = np.where(iw & (sub["raw_pol"] > -1e8) & (not abl.get("drop_pol")), sub["raw_pol"] + float(spec["pol_off"]) * fp - d_dem - 0.5 * d_inst - 10.0 * d_is20 - (sub["pol_fc_t"] if abl.get("drop_pol_fc") else 0.0), -1e9)
    sc_us = np.where(iw & (sub["raw_us"] > -1e8) & (not abl.get("drop_us")), sub["raw_us"] + float(spec["us_off"]) * fu - d_dem - 0.5 * d_inst - 10.0 * d_is20, -1e9)
    sc_sg = np.where(iw & (sub["raw_sg"] > -1e8) & (not abl.get("drop_sg")), sub["raw_sg"] + float(spec["sg_off"]) - d_dem - 0.6 * d_inst - 15.0 * d_is20 - (sub["sg_t4_t"] if abl.get("drop_wave_t4") else 0.0) - (sub["sg_ext_t"] if abl.get("drop_wave_extzt") else 0.0) - (sub["sg_mktzt_t"] if abl.get("drop_sg_mktzt20") else 0.0) - (sub["sg_overheat_neg"] if abl.get("drop_sg_overheat") else 0.0), -1e9)
    sc_pb = np.where(iw & (sub["raw_pb"] > -1e8) & (not abl.get("drop_pb")), sub["raw_pb"] + float(spec["pb_off"]) * fb - d_dem - 0.5 * d_inst - 16.0 * d_is20 - (sub["pb_t4_t"] if abl.get("drop_wave_t4") else 0.0) - (sub["pb_ext_t"] if abl.get("drop_wave_extzt") else 0.0), -1e9)

    rot_elig = (sub["rot_elig_noreg"] & (True if abl.get("drop_rot_reg") else sub["reg_d"])) if (not abl.get("drop_rot")) else np.zeros(sub["n"], dtype=bool)
    rot_raw = (sub["rot_core_t"] + (0.0 if abl.get("drop_rot_sw2") else sub["rot_sw2_t"]) + (0.0 if abl.get("drop_rot_fyl") else sub["rot_fyl_t"]) + (0.0 if abl.get("drop_rot_ewdd") else sub["rot_ewdd_t"]) - (sub["rot_overheat_neg"] if abl.get("drop_rot_overheat") else 0.0) + (0.0 if abl.get("drop_inst_bonus") else 0.7 * sub["inst_bonus"]) + (0.0 if abl.get("drop_demine_all") else ((0.0 if abl.get("drop_demine_lasa") else sub["demine_lasa"]) + (0.0 if abl.get("drop_demine_clx") else sub["demine_clx"]))))
    sc_rot = np.where(rot_elig, rot_raw + float(spec["rot_off"]) * fr, -1e9)

    stk = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot])
    names = np.array(["POL", "US", "SG", "PB", "ROT"], dtype=object)
    holds = np.array([15, 20, 10, 10, 8], dtype=np.int16)
    idx = np.argmax(stk, axis=0)
    sc_base = stk[idx, np.arange(sub["n"])]
    br_arr = names[idx]
    h_arr = holds[idx]

    dim1 = np.zeros(sub["n"], dtype=np.int16) if abl.get("drop_dim1") else ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    dim2 = np.zeros(sub["n"], dtype=np.int16) if abl.get("drop_dim2") else ((sub["t2_dual"] >= 58.0) | (sub["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = np.zeros(sub["n"], dtype=np.int16) if abl.get("drop_dim3") else ((sub["b180"] >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    if abl.get("drop_dim4"):
        dim4 = np.zeros(sub["n"], dtype=np.int16)
    else:
        fyl_ok = False if abl.get("drop_rot_fyl") else (sub["fyl"] >= 0.30)
        dim4 = ((sub["lasa"] <= 12.0) & ((sub["inst1"] >= 0.02) | (sub["inst10"] >= 0.05) | fyl_ok)).astype(np.int16)
    rcnt = (dim1 + dim2 + dim3 + dim4).astype(np.int16)

    b2 = float(spec.get("res_b2", 3.0)) * frs
    b3 = float(spec.get("res_b3", 6.0)) * frs
    bonus = np.where((sc_base >= 92.0) & (rcnt >= 3), b3, np.where((sc_base >= 92.0) & (rcnt == 2), b2, 0.0))
    sc_out = np.where(sc_base > -1e8, sc_base + bonus, -1e9)
    return sc_out, h_arr, br_arr, rcnt, np.zeros(sub["n"], dtype=np.int32)


def apply_l47_scheme(
    ctx: dict[str, Any], pctx: dict[str, Any], sp: dict[str, Any], pf_cfg: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None, hd_in: np.ndarray | None = None,
    abl: dict[str, Any] | None = None, b_rk_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Unified L4.6.1 scheme with exact surgical LOO ablation flags (100% parity when abl={})."""
    abl = abl or {}
    b, w2, w4a, w45 = ctx["b"], ctx["w2"], ctx["w4a"], ctx["w45"]
    rf, feat, ctx43, ctx44 = b["rf"], b["feat"], b["ctx43"], b["ctx44"]
    cfg = sp["cfg"]

    sc_0 = (b["sc0"] if sc_in is None else sc_in).astype(np.float64, copy=True)
    br_0 = (b["br0"] if br_in is None else br_in).copy()
    rc_0 = (b["rc0"] if rc_in is None else rc_in).copy()
    hd_0 = (b["hd0"] if hd_in is None else hd_in).copy()

    # 1. W5C (SG t4 blink floor)
    if (not abl.get("drop_w5c")) and str(cfg.get("w5c_mode", "none")) == "sg_t4":
        sw_th = float(cfg.get("w5c_sw_th", 0.12))
        t4_fl = float(cfg.get("w5c_t4_fl", 2.0))
        t4_pwl = pwl(w45["t4"], [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0])
        m_t4 = (br_0 == "SG") & (sc_0 >= 88.0) & (sc_0 < 95.0) & (rc_0 >= 3) & (w45["sw_r20"] >= sw_th) & (w45["t4"] < 40.0)
        adj_t4 = np.where(m_t4, np.maximum(0.0, t4_fl - t4_pwl), 0.0)
        cross = (sc_0 < 92.0) & (sc_0 + adj_t4 >= 92.0)
        sc_0 = np.where(sc_0 > -1e8, sc_0 + adj_t4 + np.where(cross, 6.0, 0.0), -1e9)

    # 2. L4.5 (M1 + A1c + ROT_AvoidDead)
    sc = sc_0
    br = br_0
    hd = hd_0
    is_pol = br == "POL"
    is_nonpol = ~is_pol
    if not abl.get("drop_l45_m1"):
        mkt_str = ((ctx43["t4"] >= float(cfg["m1_mk_t4"])) & (ctx43["t2"] >= float(cfg["m1_mk_t2"]))).any(axis=1)[rf["sig_ti"]]
        ok_pol = (rf["row_sw2_t4"] >= float(cfg["m1_t4"])) | (feat["sw_r20"] >= float(cfg["m1_sw"])) | (rc_0 >= 1)
        sc = np.where(is_pol & mkt_str & (~ok_pol), np.float64(-1e9), sc)

    if abl.get("drop_l45_a1c_all"):
        a1c_flag = np.zeros(len(sc), dtype=bool)
    elif abl.get("drop_l45_a1c_equal"):
        a1c_flag = np.ones(len(sc), dtype=bool)
    else:
        w_op = 0.0 if abl.get("drop_a1c_wop") else float(cfg["w_op"])
        w_zt = 0.0 if abl.get("drop_a1c_wzt") else float(cfg["w_zt"])
        w_t4 = 0.0 if abl.get("drop_a1c_wt4") else float(cfg["w_t4"])
        if b_rk_pre is not None and not (abl.get("drop_a1c_wop") or abl.get("drop_a1c_wzt") or abl.get("drop_a1c_wt4")):
            b_rk = b_rk_pre
        elif abs(w_op - 0.40) < 1e-9 and abs(w_zt - 0.30) < 1e-9 and abs(w_t4 - 0.30) < 1e-9:
            b_rk = b["def_rk"]
        else:
            from l44_common import compute_best_comp_rk
            b_rk = compute_best_comp_rk(ctx44, rf, w_op, w_zt, w_t4)
        a1c_flag = ((b_rk >= float(cfg["a1_top_rk"])) & is_nonpol) | is_pol

    if abl.get("drop_l45_rot_dead"):
        non_dead = np.ones(len(sc), dtype=bool)
    else:
        gr = b["greeks"]
        dead_rot = (br == "ROT") & ((gr["amp20"] < float(cfg["rot_amp_min"])) | (gr["beta"] < float(cfg["rot_beta_min"])))
        non_dead = ~dead_rot

    if abl.get("drop_l45_all_tiers"):
        tier = np.zeros(len(sc), dtype=np.int32)
    else:
        tier = 2 * a1c_flag.astype(np.int32) + non_dead.astype(np.int32)

    # 2b. W2C
    if not abl.get("drop_w2c"):
        w_lag = float(cfg.get("w2c_w_lag", 0.0))
        if w_lag > 0.0:
            w2_lag_cont = (
                is_nonpol
                * np.clip((w2["prior_wave_amp"] - 0.25) / 0.30, 0.0, 1.0)
                * np.clip((-w2["dd_pk60"] - 0.03) / 0.12, 0.0, 1.0)
                * np.clip((0.90 - w2["rk20"]) / 0.25, 0.0, 1.0)
            )
            sc = np.where(sc >= 95.0, sc - w_lag * w2_lag_cont, sc)

    # 2.5 PF7b Counterattack Gate on pm1==0 POL
    if (not abl.get("drop_pf7b")) and str(pf_cfg.get("pf_mode", "none")) == "counter_pm0_drop":
        ti = w45["ti"]
        gate = pctx["has_p2_5td"][ti] | (pctx["bench_ret_t"][ti] >= float(pf_cfg.get("bench_th", 0.015))) | (pctx["up_ratio_t"][ti] >= float(pf_cfg.get("up_th", 0.80))) | (pctx["ew20_row"] <= float(pf_cfg.get("ew_th", -0.12)))
        sc = np.where(is_pol & (w45["pm1_cnt"] == 0) & (~gate), np.float64(-1e9), sc)

    # 3. W4A_Spread
    w_fine = float(cfg.get("w4_w_fine", 0.0))
    if (not abl.get("drop_w4a")) and str(cfg.get("w4_fine_mode", "none")) != "none" and w_fine > 0.0:
        elig = sc >= 95.0
        adj_f = np.where(is_nonpol, w_fine * (w4a["fine_sub_buw"] - 0.5) * 2.0, 0.0)
        adj_f = np.where(w4a["b2_bad"], np.minimum(adj_f, 0.0), adj_f)
        sc = np.where(elig, np.maximum(sc + adj_f, 95.01), sc)

    # 4. W5B
    if (not abl.get("drop_w5b")) and str(cfg.get("w5b_mode", "none")) == "fresh2_al":
        T = int(w45["T"]); ti = w45["ti"]; ux = w45["us_sc"]
        dd60_th = float(cfg.get("w5b_dd60_th", -0.12))
        us_f1 = (((ux["nv_dd60_p"] <= dd60_th) & (ux["nv_r1"] >= -0.01) & (((ux["nv_r3"] >= 0.07) & (ux["nv_r5"] >= 0.04)) | (ux["nv_r1"] >= 0.07))) | ((ux["sx_dd60_p"] <= dd60_th) & (ux["sx_r1"] >= -0.01) & (((ux["sx_r3"] >= 0.06) & (ux["sx_r5"] >= 0.03)) | (ux["sx_r1"] >= 0.06))))
        us_ok = (pd.Series(us_f1.astype(int)).rolling(2, min_periods=1).max().to_numpy() > 0) & (ux["nv_r1"] >= -0.015) & (ux["sx_r1"] >= -0.015)
        has_day = np.zeros(T, dtype=bool)
        m95 = sc >= 95.0
        if m95.any():
            has_day[ti[m95]] = True
        tox_ok = (~w45["has_fatal"]) & (~w45["has_hard_p"]) & ((~w45["tox_raw"]) | (w45["has_alert"] & (~w45["has_red"])))
        m_5b = ((sc < 95.0) & w45["clean_base"] & tox_ok & w45["is_overseas"] & us_ok[ti] & (w45["dd20"] <= float(cfg.get("w5b_dd20_th", -0.12))) & (w45["r20"] <= float(cfg.get("w5b_r20_hi", -0.05))) & (w45["ret"] >= 0.04) & (w45["abps"] >= float(cfg.get("w5b_abps_th", 12.0))) & (w45["avm20"] >= 0.90) & (w45["ov_day_cnt"] >= int(cfg.get("w5b_ov_cnt", 2))) & (w45["pm1_cnt"] >= 1) & (~has_day[ti]))
        sc_5b = (90.0 + pwl(-w45["dd20"], [0.12, 0.22, 0.35], [0.0, 5.0, 9.0]) + pwl(w45["ret"], [0.04, 0.08, 0.15], [0.0, 4.0, 8.0]) + pwl(w45["abps"], [10.0, 25.0, 60.0], [0.0, 4.0, 7.0]) + pwl(w45["pm1_cnt"], [1.0, 4.0, 10.0], [0.0, 3.0, 6.0]))
        sc = np.where(m_5b, np.maximum(sc_5b, 95.01), sc)
        tier = np.where(m_5b, np.int32(0), tier)
        br = np.where(m_5b, "US", br)
        hd = np.where(m_5b, np.int16(10), hd)

    return sc, tier, int(cfg.get("top_k", 999)), br, hd
