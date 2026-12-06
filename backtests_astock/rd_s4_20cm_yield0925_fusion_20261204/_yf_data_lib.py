#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_yf_data_lib.py — Strictly PIT loader for S4 + 20cm (L1/L2/L4) 09:25 Yield Fusion."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEV_LO, DEV_HI = "2025-02-13", "2025-12-31"
OOS_LO, OOS_HI = "2026-01-01", "2026-12-03"

U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
PB20_DIR = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"
V25_RED_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
V25_SORT_DIR = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
ATLAS_DIR = SIM / "backtests_astock/rd_zsxq_deep_wave1_strategy_atlas_20261204"

for _p in (OUT_DIR, U31_DIR, W2_DIR, PB20_DIR, V25_RED_DIR, V25_SORT_DIR, TEN_DIR, DEEP_DIR, ATLAS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _u31_data_lib as pdl  # noqa: E402
import _u31_pillar_lib as pb  # noqa: E402
import _u31_scorers as sc31  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _w2_data_lib as w2  # noqa: E402
import step2_s4_wave2_backtest as s2w2  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402

FINAL_4_ACT = {"P1_short", "P2_cross", "P3a_L2", "P4_v11"}


def sim_v11_4branch_exact(
    dc: dict[str, Any],
    bd: str,
    mkt_risk_by_dt: dict[str, bool],
    stk_inst_by_dt_c6: dict[tuple[str, str], float],
    c6: str,
    fee: float = 0.0030,
    tp_buf: float = 0.0030,
) -> dict[str, Any]:
    """Exact causal V1.1 4-branch exit returning exit_date, exit_hhmm, net_ret, mtm_pairs, branch."""
    if dc is None or bd not in dc["d2i"]:
        return {"exit_date": bd, "exit_hhmm": 1500, "net_ret": np.nan, "mtm": [], "branch": "na", "is_b2": False}
    b0 = dc["d2i"][bd]
    n = len(dc["dates"])
    b_px = float(dc["ao"][b0])
    if not np.isfinite(b_px) or b_px <= 0:
        return {"exit_date": bd, "exit_hhmm": 1500, "net_ret": np.nan, "mtm": [], "branch": "na", "is_b2": False}
    if b0 + 1 >= n:
        ex_adj = float(dc["ac"][b0])
        nr = (ex_adj / b_px) * (1.0 - fee) - 1.0
        return {"exit_date": bd, "exit_hhmm": 1500, "net_ret": float(nr), "mtm": [[bd, float(1.0 + nr)]], "branch": "eod_end", "is_b2": False}

    f1_ac = float(dc["ac"][b0])
    f1_ah = float(dc["high"][b0]) * float(dc["adjf"][b0])
    f1_al = float(dc["low"][b0]) * float(dc["adjf"][b0])
    f1_body = f1_ac / b_px - 1.0
    f1_clv = (f1_ac - f1_al) / (f1_ah - f1_al) if f1_ah > f1_al else 0.5
    prev_ac = float(dc["ac"][b0 - 1]) if b0 > 0 else b_px
    f1_opct = b_px / prev_ac - 1.0 if prev_ac > 0 else 0.0
    risk_hit = mkt_risk_by_dt.get(bd, False) or (stk_inst_by_dt_c6.get((bd, c6), 0.0) < -0.20)

    def _try_tp(k: int, tp_r: float, ref_px: float) -> tuple[bool, float, int]:
        if k >= n:
            return False, np.nan, 1500
        ao = float(dc["ao"][k])
        ah = float(dc["high"][k]) * float(dc["adjf"][k])
        prev_c = float(dc["close"][k - 1]) if k > 0 else float(dc["close"][k])
        dt_px = round(prev_c * 0.80, 2)
        op_raw = float(dc["open"][k])
        if not np.isfinite(ao) or not np.isfinite(ah) or bool(dc["is_yizi_dt"][k]):
            return False, np.nan, 1500
        tp_px = ref_px * (1.0 + tp_r)
        if ao >= tp_px and not bool(dc["is_dt_exact"][k]) and op_raw > dt_px + 1e-6:
            return True, ao, 925
        pac_k = float(dc["ac"][k - 1]) if k > 0 else ref_px
        need_ah = min(tp_px * (1.0 + tp_buf), pac_k * 1.20 * 0.999)
        if ah >= need_ah:
            return True, tp_px, 1430
        return False, np.nan, 1500

    sell_k, s_px, s_hhmm, branch, is_b2_flag = min(b0 + 1, n - 1), np.nan, 1500, "B3", False
    if bool(dc["is_zt"][b0]):
        branch = "B1_ZT"
        k = b0 + 1
        while k < n - 1 and (k - b0) < 10:
            if bool(dc["is_zt"][k]):
                k += 1
                continue
            break
        sell_k = min(k, n - 1)
    else:
        is_b4 = (f1_body <= -0.05) or bool(dc["is_dt_exact"][b0])
        is_b2 = (not is_b4) and (f1_body >= 0.06) and (f1_clv >= 0.65)
        is_b2_flag = bool(is_b2)
        if is_b4:
            branch = "B4_Weak"
            sell_k = min(b0 + 1, n - 1)
        elif is_b2:
            branch = "B2_Strong"
            tp2 = 0.07 if risk_hit else 0.12
            hit, px_h, hh_h = _try_tp(b0 + 1, tp2, f1_ac)
            if hit:
                sell_k, s_px, s_hhmm = b0 + 1, px_h, hh_h
            elif (not risk_hit) and (b0 + 2 < n):
                if bool(dc["is_zt"][b0 + 1]):
                    k = b0 + 2
                    while k < n - 1 and (k - b0) < 10 and bool(dc["is_zt"][k]):
                        k += 1
                    sell_k = min(k, n - 1)
                else:
                    hit3, px3, hh3 = _try_tp(b0 + 2, tp2, float(dc["ac"][b0 + 1]))
                    sell_k = b0 + 2
                    if hit3:
                        s_px, s_hhmm = px3, hh3
            else:
                sell_k = min(b0 + 1, n - 1)
        else:
            branch = "B3_Normal"
            tp3 = max(0.06, min(0.15, abs(f1_opct) * 1.5))
            if risk_hit:
                tp3 = min(tp3, 0.07)
            hit, px_h, hh_h = _try_tp(b0 + 1, tp3, f1_ac)
            if hit:
                sell_k, s_px, s_hhmm = b0 + 1, px_h, hh_h
            else:
                sell_k = min(b0 + 1, n - 1)

    if np.isnan(s_px):
        kd = sell_k
        while kd < n - 1 and bool(dc["is_dt_exact"][kd]):
            kd += 1
        if kd > sell_k and not bool(dc["is_yizi_dt"][kd]):
            s_px, s_hhmm = float(dc["ao"][kd]), 925
        else:
            s_px, s_hhmm = float(dc["ac"][kd]), 1500
        sell_k = kd

    pairs: list[list[Any]] = []
    prev_adj = b_px
    for tk in range(b0, sell_k + 1):
        dt_s = dc["dates"][tk]
        if tk < sell_k:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((s_px * (1.0 - fee)) / prev_adj)])
    net_ret = (s_px / b_px) * (1.0 - fee) - 1.0
    return {
        "exit_date": dc["dates"][sell_k], "exit_hhmm": int(s_hhmm),
        "net_ret": float(net_ret), "mtm": pairs, "branch": branch, "is_b2": is_b2_flag,
    }


def is_20cm_sellable_0925(dc: dict[str, Any], dt: str) -> bool:
    """Check strictly at 09:25 whether 20cm stock can be sold (not limit-down locked at open)."""
    if dc is None or dt not in dc["d2i"]:
        return False
    k = dc["d2i"][dt]
    if bool(dc["is_yizi_dt"][k]):
        return False
    op = float(dc["open"][k])
    ao = float(dc["ao"][k])
    if not (np.isfinite(op) and op > 0 and np.isfinite(ao) and ao > 0):
        return False
    if k > 0:
        prev_c = float(dc["close"][k - 1])
        dt_px = round(prev_c * 0.80, 2)
        if op <= dt_px + 1e-6:
            return False
    return True


def build_20cm_morning_records(
    d_cache: dict[str, Any],
    d20: dict[str, dict[str, Any]],
    mkt_risk: dict[str, bool],
    stk_inst: dict[tuple[str, str], float],
    legs: set[str],
    exit_mode: str = "v11_4b_hybrid",
    p_mult: np.ndarray | None = None,
    thr_uni: float = 70.0,
    strat_fn: Any = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build 030 & 080 S4-compatible candidate records for morning 20cm legs with exact MTM."""
    ns = sc31.compute_dev_norm_stats(d_cache)
    u = sc31.build_unified_candidates(
        d_cache, ns, {"thr_uni": thr_uni}, FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True, p_mult=p_mult,
    )
    u = u[u["leg"].isin(legs)].copy().reset_index(drop=True)
    out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        recs = []
        for r in u.itertuples(index=False):
            bd, c6, leg = str(r.dt)[:10], str(r.c6).zfill(6), str(r.leg)
            dc = d20.get(c6)
            if dc is None or bd not in dc["d2i"]:
                continue
            b0 = dc["d2i"][bd]
            if exit_mode == "t1_close":
                ex = sel.sim_20cm_exit(dc, bd, mode="t1_close", fee=fee, entry_type="open")
                br, is_b2 = "T1_Close", False
            elif exit_mode == "v11_4b_hybrid":
                if leg == "L4_V11_DeepOpen":
                    ex = sim_v11_4branch_exact(dc, bd, mkt_risk, stk_inst, c6, fee=fee)
                    br, is_b2 = ex["branch"], ex["is_b2"]
                elif leg == "L1_LowOpen":
                    prev_c = float(dc["close"][b0 - 1]) if b0 > 0 else float(dc["open"][b0])
                    op_r = float(dc["open"][b0]) / prev_c - 1.0 if prev_c > 0 else 0.0
                    if -0.10 <= op_r <= -0.03:
                        ex = sim_v11_4branch_exact(dc, bd, mkt_risk, stk_inst, c6, fee=fee)
                        br, is_b2 = ex["branch"], ex["is_b2"]
                    else:
                        ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                        br, is_b2 = "Simple2", False
                else:
                    ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                    br, is_b2 = "Simple2", False
            else:
                ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                br, is_b2 = "Simple2", False
            if not np.isfinite(ex["net_ret"]):
                continue
            st_name = strat_fn(leg) if strat_fn else "20cm_tail"
            recs.append({
                "buy_date": bd, "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
                "exit_hhmm": int(ex["exit_hhmm"]), "code6": c6, "name": str(r.name),
                "strategy": st_name, "tier": leg, "leg": leg, "score": float(r.score),
                "net_ret": float(ex["net_ret"]), "is_untrig": False,
                "mtm_pairs_json": json.dumps(ex["mtm"]),
                "tie_amt_bps": float(r.tie_amt_bps) if hasattr(r, "tie_amt_bps") else float(r.tie_bps),
                "v11_branch": br, "is_b2_multiday": bool(is_b2),
                "d1_is_zt": bool(dc["is_zt"][b0]),
            })
        out[fm] = recs
    return out


def load_all_assets() -> dict[str, Any]:
    with open(U31_DIR / "_cache/unified_cache_full.pkl", "rb") as f:
        u_full = pickle.load(f)
    with open(U31_DIR / "_cache/unified_cache_trunc2025.pkl", "rb") as f:
        u_trunc = pickle.load(f)
    with open(PB20_DIR / "_cache/daily_idx20_full.pkl", "rb") as f:
        d20 = pickle.load(f)
    with open(w2.REBUILD_FULL_PKL, "rb") as f:
        ra_full = pickle.load(f)
    with open(w2.TRIB_PRE_PKL, "rb") as f:
        P = pickle.load(f)
    with open(w2.CACHE_DIR / "w2_prepared_data.pkl", "rb") as f:
        prep = pickle.load(f)
    audit_tf = json.loads(w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_base_030 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_base_080 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0080)
    bps_lu = s2w2.build_bps_lookup(ra_full, prep["cand_20cm"], prep["raw_1to2"], prep["raw_2to3"])
    cal_full = [d for d in ra_full["cal_5y"] if d >= DEV_LO and d <= "2026-11-11"] + [
        d for d in P["tf_data_full"]["cal_w"] if d >= "2026-11-12"
    ]
    _, mkt_risk_full, stk_inst_full = pb.build_cross_board_pit(cal_full, OOS_HI)
    _, mkt_risk_tr, stk_inst_tr = pb.build_cross_board_pit([d for d in cal_full if d <= DEV_HI], DEV_HI)
    return {
        "u_full": u_full, "u_trunc": u_trunc, "d20": d20,
        "ra_full": ra_full, "P": P, "tf_base_030": tf_base_030, "tf_base_080": tf_base_080,
        "bps_lu": bps_lu, "cal_full": cal_full,
        "mkt_risk_full": mkt_risk_full, "stk_inst_full": stk_inst_full,
        "mkt_risk_tr": mkt_risk_tr, "stk_inst_tr": stk_inst_tr,
    }
