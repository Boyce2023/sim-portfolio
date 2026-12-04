#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_critic_common.py — Shared independent data loader, scorers, and simulator helpers."""
from __future__ import annotations

import gzip
import pickle
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

CRITIC_DIR = Path(__file__).resolve().parent
COEV_DIR = CRITIC_DIR.parent
W5_DIR = COEV_DIR / "wave5_single_relaxed_merged_strict"
W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"
SIM_DIR = COEV_DIR.parent.parent
TMP_DIR = CRITIC_DIR / "_tmp"

for _p in (str(W5_DIR), str(W4A_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w5_sim_engine as sim_e  # noqa: E402
import w5_r8_r9_synthesis_and_lock as r89  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from step1_decomposition_atlas import query_daily_t2_state  # noqa: E402

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VLT_LO, VLT_HI = "2025-07-01", "2026-12-02"
THRS0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
HOLDS0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "ERBO": 4, "CM20": 3}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_critic_env(mode: str = "full") -> tuple[dict[str, Any], dict[str, Any], dict[str, pd.DataFrame], dict[tuple[int, int], bool], dict[str, Any]]:
    cutoff = "2026-12-02" if mode == "full" else "2024-12-31"
    hub, siphon = eng.load_w3b_hub_and_siphon(cutoff)
    with gzip.open(TMP_DIR / f"slim_t2_{mode}.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(TMP_DIR / f"{mode}_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    if mode == "full":
        dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tags = eng.load_mapped_tags(hub, dfs)
    return hub, siphon, dfs, tags, slim_ctx


def compute_scores(
    dfs: dict[str, pd.DataFrame],
    use_s3_ps4: bool = True,
    use_s4_dm: bool = True,
    wm_new: float = 1.0,
    wm_2b: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute S1..S4 score arrays with explicit control over both Wave5 DM weights and Wave2B R9 weights."""
    specs = r89.get_wave5_term_specs()
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    sc_s1 = sim_e.gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    sc_s2 = harn.score_from_terms(dfs["S2"], "sc_orig", s2_t, wm_2b)

    sc_s3_base = sim_e.gcol(dfs["S3"], "score", np.nan)
    if use_s3_ps4:
        tmp3 = dfs["S3"].copy()
        tmp3["sc_orig"] = sc_s3_base
        sc_s3 = sim_e.apply_pure_demine(tmp3, "sc_orig", specs["S3_DM_PureSafe4"]["terms"], w_mult=wm_new)
    else:
        sc_s3 = sc_s3_base

    sc_s4_base = harn.score_from_terms(dfs["S4"], "orig_sc", s4_t, wm_2b)
    if use_s4_dm:
        tmp4 = dfs["S4"].copy()
        tmp4["sc_2b"] = sc_s4_base
        sc_s4 = sim_e.apply_pure_demine(tmp4, "sc_2b", specs["S4_DM_Poison"]["terms"], w_mult=wm_new)
    else:
        sc_s4 = sc_s4_base

    return {"S1": sc_s1, "S2": sc_s2, "S3": sc_s3, "S4": sc_s4}


def build_queues(
    dfs: dict[str, pd.DataFrame],
    hub: dict[str, Any],
    scores: dict[str, np.ndarray],
    thrs: dict[str, float] | None = None,
    end_cutoff: str | None = None,
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    thrs = thrs or THRS0
    qq: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for f in ("S1", "S2", "S3", "S4"):
        keep_c = [c for c in ("date", "ticker", "name", "sw2", "buyable_next", "gap_pct", "pol_sc", "r1", "amt20_yi", "j", "tie_orig", "orig_pass_gate") if c in dfs[f].columns]
        tdf = dfs[f][keep_c].copy()
        tdf["sc_eval"] = scores[f]
        qq[f] = sim_e.build_fam_queue_w5(tdf, f, hub, "sc_eval", thrs[f], end_cutoff=end_cutoff)
    return qq


def calc_csi300_excess(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> float:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= eng.VAL_924_LO) & (dates <= eng.VAL_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return 0.0
    port_mult = float(np.prod(1.0 + res["daily_ret"][idx]))
    c300 = res["c300"]
    i_prev = max(0, int(idx[0]) - 1)
    c300_mult = float(c300[idx[-1]] / max(c300[i_prev], 1e-9)) if len(c300) else 1.0
    return round(((port_mult - 1.0) - (c300_mult - 1.0)) * 100.0, 2)


def run_param_harv_sim(
    hub: dict[str, Any],
    siphon: dict[str, Any],
    qq: dict[str, dict[int, list[dict[str, Any]]]],
    tags: dict[tuple[int, int], bool],
    slim_ctx: dict[str, Any],
    start_date: str = IS_LO,
    end_date: str = VLT_HI,
    rt_bps: float = 30.0,
    thrs: dict[str, float] | None = None,
    use_harv: bool = True,
    age_min: int = 4,
    pk_thr: float = 0.15,
    dd_thr: float = 0.06,
    ma5_tol: float = 0.998,
    require_layer_a_only: bool = False,
    log_triggers: bool = False,
) -> dict[str, Any]:
    """Independent clean single-slot causal simulator with parameterized W5_T2_HARV_ONLY & full trigger trace."""
    thrs = thrs or THRS0
    dates = hub["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = w3e.calc_fee_rates(rt_bps, fee_mode="fusion")

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_exit_t = -999
    last_s1_sig = -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    trigger_logs: list[dict[str, Any]] = []

    def _try_v3(t: int, fam: str) -> tuple | None:
        ts = t - 1
        if ts < i0:
            return None
        if fam == "S1" and (ts - last_s1_sig < 8):
            return None
        raw = qq.get(fam, {}).get(ts, [])
        if not raw:
            return None
        thr = thrs[fam]
        if fam in ("S1", "S2", "S3"):
            cands = [c for c in raw if float(c["score"]) >= thr and not tags.get((ts, c["m"]), False)]
        else:
            cands = [c for c in raw if float(c["score"]) >= thr]
        if not cands:
            return None
        if fam == "S2":
            bc = [c for c in cands if bool(hub["ht"][t, c["m"]] and hub["buyable_v3"][t, c["m"]] and np.isfinite(hub["ao"][t, c["m"]]) and hub["ao"][t, c["m"]] > 0)]
            for rk_i, c in enumerate(bc[:3], 1):
                if c["buyable_next"]:
                    return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts
        return None

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if hub["ht"][t, m] and hub["sellable_open_v3"][t, m] and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                ex_px = float(hub["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                mae_l, mae_c = w3e._compute_mae(hub, pos["ent_t"], t, m, pos["px_in"], inc_ex=False)
                trades.append({
                    "strat": pos["strat"], "ticker": str(hub["tickers"][m]), "code": str(hub["codes"][m]),
                    "name": pos["name"], "sw2": pos["sw2"],
                    "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": str(dates[t]), "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]), "pick_rank": int(pos["rank"]),
                    "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2), "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": pos["reason"],
                    "trig_t": pos.get("trig_t"), "trig_date": str(dates[pos["trig_t"]]) if pos.get("trig_t") is not None else None,
                })
                cash = proc
                pos = None
                last_exit_t = t

        if t < i1 and pos is None and (t - last_exit_t >= 1):
            for fam in ("S1", "S3", "S2", "S4"):
                v = _try_v3(t, fam)
                if v is not None:
                    c, px_e, gap_v, rk_i, ts = v
                    m = int(c["m"])
                    if fam == "S1":
                        last_s1_sig = ts
                    pos = {
                        "strat": fam, "m": m, "sig_t": ts, "ent_t": t, "px_in": px_e,
                        "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                        "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "",
                        "sc": float(c["score"]), "rank": rk_i, "gap": gap_v,
                        "name": c["name"], "sw2": c["sw2"], "H_base": HOLDS0[fam], "trig_t": None,
                    }
                    cash = 0.0
                    break

        if pos is not None:
            m = pos["m"]
            held_vec[wt] = 1.0
            ht_t = bool(hub["ht"][t, m])
            cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(hub["ah"][t, m]) if (ht_t and np.isfinite(hub["ah"][t, m]) and hub["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if not pos["pending"]:
                age = t - pos["ent_t"] + 1
                hb = pos["H_base"]
                cr = cur_ac / pos["px_in"] - 1.0
                pos["peak_close"] = max(pos["peak_close"], cr)
                pk = pos["peak_close"]
                is_zt = bool(hub["is_zt"][t, m])
                ac5 = hub["ac_ff"][max(0, t - 4) : t + 1, m]
                ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
                below_ma5 = cur_ac < ma5 * ma5_tol
                trig, rsn = False, ""
                if use_harv and (not is_zt):
                    st = query_daily_t2_state(slim_ctx, str(dates[t]), str(hub["codes"][m])[:6])
                    if st is not None:
                        t2_cond = (st["brk"] > 0.5) if require_layer_a_only else (st["brk"] > 0.5 or st["deg_q1_q34"] > 0.5)
                        if age >= age_min and pk >= pk_thr and cr < pk - dd_thr and below_ma5 and t2_cond:
                            trig, rsn = True, "W5_HARV_BRK"
                            if log_triggers:
                                trigger_logs.append({
                                    "strat": pos["strat"], "ticker": str(hub["tickers"][m]), "code": str(hub["codes"][m]),
                                    "name": pos["name"], "entry_date": str(dates[pos["ent_t"]]),
                                    "trig_date": str(dates[t]), "age": age, "hb": hb,
                                    "pk_close_pct": round(pk * 100.0, 2), "cr_pct": round(cr * 100.0, 2),
                                    "dd_from_pk_pp": round((pk - cr) * 100.0, 2),
                                    "cur_ac": round(cur_ac, 4), "ma5": round(ma5, 4),
                                    "brk": float(st["brk"]), "deg_q1_q34": float(st["deg_q1_q34"]), "qc": float(st["qc"]),
                                    "ent_t": int(pos["ent_t"]), "trig_t": int(t), "m": int(m), "px_in": float(pos["px_in"]),
                                })
                if not trig and age >= hb:
                    trig, rsn = True, f"TIME_EXIT_{hb}D"
                if trig:
                    pos["pending"] = True
                    pos["reason"] = rsn
                    pos["trig_t"] = t
        else:
            end_eq = cash

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        mae_l, mae_c = w3e._compute_mae(hub, pos["ent_t"], i1, pos["m"], pos["px_in"], inc_ex=False)
        trades.append({
            "strat": pos["strat"], "ticker": str(hub["tickers"][pos["m"]]), "code": str(hub["codes"][pos["m"]]),
            "name": pos["name"], "sw2": pos["sw2"],
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
            "exit_date": str(dates[i1]), "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]), "pick_rank": int(pos["rank"]),
            "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2), "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
            "trig_t": None, "trig_date": None,
        })

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec,
        "trades": pd.DataFrame(trades), "c300": hub["c300_c"][i0 : i1 + 1],
        "trigger_logs": trigger_logs,
    }
