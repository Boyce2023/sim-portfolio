#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_redteam_and_frontsight_r2.py — Round 2 Red-Team (+-20% Perturbations, 15-Pillar LOO Ablation, Exit/CD Grid),
V23 Empty-Slot Fusion (w/ 20d Cooldown) & Single-Strategy Complete Front-Sight-Glass Exporters.
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

R2_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/e2_human_r2")
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from _scorecard_human import compute_sc_human
from _exits_and_cooldown_r2 import _is_cooldown_trigger, eval_d15_r2, simulate_mtm_daily_cd
from run_e2_500vec import calc_nav_mdd_sharpe


def red_team_r2(df_base: pd.DataFrame, d: dict[str, Any], rule: str = "TP16_F8_D7", thr: float = 82.0, cd: int = 20) -> dict[str, Any]:
    """Run +-20% feature threshold perturbations, 15-pillar LOO ablation, and exit/cooldown grid."""
    wins = {
        "IS_20_23": ("2020-08-24", "2023-12-31", None),
        "VAL_EX924": ("2024-01-01", "2025-06-30", "short"),
        "VAULT": ("2025-07-01", "2026-12-01", None),
        "FULL_MODERN": ("2020-08-24", "2026-12-01", None),
    }
    sub = df_base.copy().reset_index(drop=True)
    dates, csi = d["dates"], d["csi300_c"]

    def _run(sc_ser: pd.Series) -> dict[str, Any]:
        sub["sc_tmp"] = sc_ser
        ev = eval_d15_r2(sub[sub["sc_tmp"] >= thr], f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_tmp", dates, csi, wins, costs_bps=(30,), cooldown_days=cd)
        return {k: ev[k]["costs"]["30bps"]["s1"] for k in wins}

    base_r = _run(sub["sc_human"])
    perturb_specs = [
        ("BASE", {}),
        ("ALL_0.8x", {k: 0.8 for k in ("rturn", "vpk", "amp", "hr", "pos", "zb", "rz")}),
        ("ALL_1.2x", {k: 1.2 for k in ("rturn", "vpk", "amp", "hr", "pos", "zb", "rz")}),
        ("rturn_0.8x", {"rturn": 0.8}), ("rturn_1.2x", {"rturn": 1.2}),
        ("vpk_0.8x", {"vpk": 0.8}), ("vpk_1.2x", {"vpk": 1.2}),
        ("amp_0.8x", {"amp": 0.8}), ("amp_1.2x", {"amp": 1.2}),
        ("hr_0.8x", {"hr": 0.8}), ("hr_1.2x", {"hr": 1.2}),
        ("zb_0.8x", {"zb": 0.8}), ("zb_1.2x", {"zb": 1.2}),
        ("rz_0.8x", {"rz": 0.8}), ("rz_1.2x", {"rz": 1.2}),
    ]
    perturb_rows = []
    for nm, pt in perturb_specs:
        r = _run(compute_sc_human(sub, perturb=pt)[0])
        perturb_rows.append({
            "perturb": nm,
            "is_n": r["IS_20_23"]["n"], "is_wr": r["IS_20_23"]["wr_pct"], "is_mult": r["IS_20_23"]["mult"],
            "val_n": r["VAL_EX924"]["n"], "val_wr": r["VAL_EX924"]["wr_pct"], "val_mult": r["VAL_EX924"]["mult"],
            "vault_n": r["VAULT"]["n"], "vault_wr": r["VAULT"]["wr_pct"], "vault_mult": r["VAULT"]["mult"],
            "full_n": r["FULL_MODERN"]["n"], "full_wr": r["FULL_MODERN"]["wr_pct"], "full_mean": r["FULL_MODERN"]["mean_pct"], "full_mult": r["FULL_MODERN"]["mult"], "full_ex3": r["FULL_MODERN"]["ex3_mult"], "full_mdd": r["FULL_MODERN"]["mdd_pct"],
        })

    loo_rows = []
    for k in range(1, 16):
        r = _run(compute_sc_human(sub, drop_pillar=f"h{k}")[0])
        loo_rows.append({
            "drop": f"h{k}",
            "is_mult": r["IS_20_23"]["mult"], "val_mult": r["VAL_EX924"]["mult"], "vault_mult": r["VAULT"]["mult"],
            "full_n": r["FULL_MODERN"]["n"], "full_wr": r["FULL_MODERN"]["wr_pct"], "full_mult": r["FULL_MODERN"]["mult"],
            "delta_full_mult": round(r["FULL_MODERN"]["mult"] - base_r["FULL_MODERN"]["mult"], 2),
        })

    exit_grid_rows = []
    sub_ge = sub[sub["sc_human"] >= thr]
    for er in ("TP16_F7_D7", "TP16_F8_D7", "TP16_F9_D7", "TP16_F10_D7", "TP15_F8_D7", "TP18_F8_D7", "TP16_F8_D8", "TP16_F8_NO_STALL", "TP20_F8_D7", "TP16_D7_3DLOW"):
        ev = eval_d15_r2(sub_ge, f"{er}_ret", f"{er}_ex", f"{er}_rsn", "sc_human", dates, csi, wins, costs_bps=(30,), cooldown_days=cd)
        exit_grid_rows.append({
            "exit_rule": er, "cd": cd,
            "is_wr": ev["IS_20_23"]["costs"]["30bps"]["s1"]["wr_pct"], "is_mult": ev["IS_20_23"]["costs"]["30bps"]["s1"]["mult"],
            "val_wr": ev["VAL_EX924"]["costs"]["30bps"]["s1"]["wr_pct"], "val_mult": ev["VAL_EX924"]["costs"]["30bps"]["s1"]["mult"],
            "vault_wr": ev["VAULT"]["costs"]["30bps"]["s1"]["wr_pct"], "vault_mult": ev["VAULT"]["costs"]["30bps"]["s1"]["mult"],
            "full_n": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["n"], "full_wr": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["wr_pct"],
            "full_mean": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["mean_pct"], "full_mult": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["mult"],
            "full_ex3": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["ex3_mult"], "full_mdd": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["mdd_pct"],
        })

    cd_grid_rows = []
    for cdd in (0, 5, 10, 15, 20, 25, 30):
        ev = eval_d15_r2(sub_ge, f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_human", dates, csi, wins, costs_bps=(30,), cooldown_days=cdd)
        cd_grid_rows.append({
            "cooldown_days": cdd,
            "is_mult": ev["IS_20_23"]["costs"]["30bps"]["s1"]["mult"], "val_mult": ev["VAL_EX924"]["costs"]["30bps"]["s1"]["mult"],
            "vault_mult": ev["VAULT"]["costs"]["30bps"]["s1"]["mult"],
            "full_n": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["n"], "full_wr": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["wr_pct"],
            "full_mult": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["mult"], "full_ex3": ev["FULL_MODERN"]["costs"]["30bps"]["s1"]["ex3_mult"],
            "s2_n": ev["FULL_MODERN"]["costs"]["30bps"]["s2"]["n"], "s2_mult": ev["FULL_MODERN"]["costs"]["30bps"]["s2"]["mult"],
            "is_s2": ev["IS_20_23"]["costs"]["30bps"]["s2"]["mult"], "val_s2": ev["VAL_EX924"]["costs"]["30bps"]["s2"]["mult"],
            "vault_s2": ev["VAULT"]["costs"]["30bps"]["s2"]["mult"],
        })

    return {"perturbations": perturb_rows, "loo_ablation": loo_rows, "exit_neighborhood": exit_grid_rows, "cooldown_neighborhood": cd_grid_rows}


def simulate_v23_eod_fusion_cd(
    df_sub: pd.DataFrame, d: dict[str, Any], sh: dict[str, Any], v23: dict[str, Any],
    ret_col: str, ex_col: str, rsn_col: str, rank_col: str, tie_col: str = "amt_t_yi",
    rt_bps: float = 30.0, preempt_extra_bps: float = 20.0, cooldown_days: int = 20,
) -> dict[str, Any]:
    T5, nf_map, cal5, cal_arr = v23["T5"], v23["nf_map"], v23["cal5"], v23["cal_arr"]
    st_by_buy = v23["st_by_buy"]
    ao, ac, ht = d["adj_open"], d["adj_close"], d["has_trade"]
    so, sc = sh["sellable_open"], sh["sellable_close"]

    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0]
    picks_by_t5: dict[int, list[Any]] = {}
    for dt_s, grp in sub.groupby("date"):
        t5 = v23["d2i5"].get(str(dt_s))
        if t5 is not None:
            picks_by_t5[t5] = list(grp.sort_values([rank_col, tie_col, "code"], ascending=[False, False, False]).itertuples(index=False))

    c_half, c_pre_ex = rt_bps / 20000.0, preempt_extra_bps / 10000.0
    cash, st_pos, st_eq, ad_pos = 1.0, None, 0.0, None
    daily_ret = np.zeros(T5, dtype=float)
    cd_until: dict[str, int] = {}
    st_taken, st_missed, ad_trades = 0, [], []

    for t in range(T5):
        prev_eq = st_eq if st_pos is not None else ((ad_pos["sh"] * ad_pos["last_px"]) if ad_pos is not None else cash)
        st_exited_today, ad_exited_at_open = False, False
        if st_pos is not None:
            st_eq *= st_pos["seg_map"].get(t, 1.0)
            if t == st_pos["ei"]:
                peh, pst = st_pos["exit_hhmm"], st_pos["strategy"]
                cash, st_eq, st_pos, st_exited_today = st_eq, 0.0, None, True
                st_taken += 1
                cands = [r for r in st_by_buy.get(t, []) if (r["buy_hhmm"] >= peh if pst == "jiushi" else r["buy_hhmm"] > peh)]
                if cands:
                    r = cands[0]
                    st_eq, cash = cash * r["seg_map"].get(t, 1.0), 0.0
                    if t == r["ei"]:
                        st_taken += 1
                        cash, st_eq = st_eq, 0.0
                    else:
                        st_pos, st_exited_today = r, False

        tr_list = st_by_buy.get(t, []) if (st_pos is None and not st_exited_today) else []
        tr_today = tr_list[0] if tr_list else None
        nf_t = int(nf_map[t])

        if ad_pos is not None and t > ad_pos["ent_t"]:
            if (tr_today is not None) or v23["intra_arr"][t] or v23["waits_arr"][t]:
                j = ad_pos["j"]
                if so[nf_t, j]:
                    proc = ad_pos["sh"] * float(ao[nf_t, j]) * (1.0 - c_half - c_pre_ex)
                    nr = float(proc / ad_pos["cb"] - 1.0)
                    if cooldown_days > 0 and nr <= -0.05:
                        cd_until[ad_pos["code"]] = max(cd_until.get(ad_pos["code"], -9999), nf_t + cooldown_days)
                    ad_trades.append({"entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t], "code": ad_pos["code"], "hold_days": int(t - ad_pos["ent_t"]), "ret": nr, "preempted": True})
                    cash, ad_pos, ad_exited_at_open = proc, None, True
                else:
                    ad_pos["pending_pre"] = True

        if tr_today is not None:
            if ad_pos is None:
                st_eq, cash = cash * tr_today["seg_map"].get(t, 1.0), 0.0
                if t == tr_today["ei"]:
                    st_taken += 1
                    cash, st_eq, st_exited_today = st_eq, 0.0, True
                else:
                    st_pos = tr_today
            else:
                st_missed.append((cal5[t], tr_today["strategy"], tr_today["code6"]))

        e2_elig = (ad_pos is None) and (st_pos is None) and (not ad_exited_at_open) and (not v23["intra_arr"][t]) and (not v23["waits_arr"][t])
        if e2_elig and t < T5 - 1 and t in picks_by_t5:
            for r in picks_by_t5[t]:
                c_str = str(r.code)
                if cooldown_days > 0 and nf_t <= cd_until.get(c_str, -9999):
                    continue
                j = int(r.j_hub)
                p_in, ex_nf, g_ret = float(ac[nf_t, j]), int(getattr(r, ex_col)), float(getattr(r, ret_col))
                if np.isfinite(p_in) and p_in > 0 and ex_nf > nf_t:
                    sh_qty = (cash / (1.0 + c_half)) / p_in
                    ex_t5 = v23["d2i5"].get(str(d["dates"][ex_nf]), T5 - 1)
                    ad_pos = {"ent_t": t, "j": j, "sh": sh_qty, "cb": cash, "p_in": p_in, "last_px": p_in, "tgt_ex_t5": int(min(ex_t5, T5 - 1)), "tgt_px": p_in * (1.0 + g_ret), "gross_ret": g_ret, "rsn": str(getattr(r, rsn_col)), "code": c_str, "pending_pre": False}
                    cash = 0.0
                    break

        if st_pos is not None:
            end_eq = st_eq
        elif ad_pos is not None:
            j = ad_pos["j"]
            cur_ac = float(ac[nf_t, j]) if (ht[nf_t, j] and np.isfinite(ac[nf_t, j]) and ac[nf_t, j] > 0) else ad_pos["last_px"]
            if t > ad_pos["ent_t"] and (t >= ad_pos["tgt_ex_t5"] or ad_pos["pending_pre"]):
                if t == ad_pos["tgt_ex_t5"] and not ad_pos["pending_pre"]:
                    proc = ad_pos["sh"] * ad_pos["tgt_px"] * (1.0 - c_half)
                    if cooldown_days > 0 and _is_cooldown_trigger(ad_pos["rsn"], ad_pos["gross_ret"], "stop_or_stall"):
                        cd_until[ad_pos["code"]] = max(cd_until.get(ad_pos["code"], -9999), nf_t + cooldown_days)
                    ad_trades.append({"entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t], "code": ad_pos["code"], "hold_days": int(t - ad_pos["ent_t"]), "ret": float(proc / ad_pos["cb"] - 1.0), "preempted": False})
                    cash, ad_pos, end_eq = proc, None, proc
                elif sc[nf_t, j]:
                    proc = ad_pos["sh"] * cur_ac * (1.0 - c_half)
                    ad_trades.append({"entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t], "code": ad_pos["code"], "hold_days": int(t - ad_pos["ent_t"]), "ret": float(proc / ad_pos["cb"] - 1.0), "preempted": True})
                    cash, ad_pos, end_eq = proc, None, proc
                else:
                    ad_pos["last_px"] = cur_ac
                    end_eq = ad_pos["sh"] * cur_ac
            else:
                ad_pos["last_px"] = cur_ac
                end_eq = ad_pos["sh"] * cur_ac
        else:
            end_eq = cash
        daily_ret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    dr_b = v23["dr_v23"]
    wins = [("FULL_5Y", cal_arr >= "2021-11-16"), ("VAL_EX924", (cal_arr >= "2024-01-01") & (cal_arr <= "2025-06-30") & ((cal_arr < "2024-09-24") | (cal_arr > "2024-10-10"))), ("VAULT_5Y", cal_arr >= "2025-07-01"), ("OOS_24H2_26", cal_arr >= "2024-07-01")]
    tdf = pd.DataFrame(ad_trades)
    w_out = {}
    for wn, m in wins:
        st_s, st_b = calc_nav_mdd_sharpe(daily_ret[m]), calc_nav_mdd_sharpe(dr_b[m])
        sub_t = tdf[(tdf["entry_date"] >= cal_arr[m][0]) & (tdf["entry_date"] <= cal_arr[m][-1])] if not tdf.empty else tdf
        n_ad = int(len(sub_t))
        ra = np.sort(sub_t["ret"].to_numpy(float)) if n_ad else np.array([])
        top3 = float(np.prod(1.0 + np.maximum(ra[-min(3, n_ad):], 0.0))) if n_ad else 1.0
        w_out[wn] = {
            "v23_mult": st_b["mult"], "fused_mult": st_s["mult"], "ratio_vs_v23": round(st_s["mult"] / st_b["mult"], 4),
            "ratio_ex3": round((st_s["mult"] / st_b["mult"]) / max(top3, 1e-12), 4),
            "mdd_pct": st_s["mdd_pct"], "delta_mdd_pp": round(st_s["mdd_pct"] - st_b["mdd_pct"], 2),
            "sharpe": st_s["sharpe"], "calmar": st_s["calmar"], "n_ad": n_ad,
            "ad_wr": round(float((ra > 0).mean() * 100), 1) if n_ad else 0.0,
            "ad_mean": round(float(ra.mean() * 100), 2) if n_ad else 0.0,
        }
    return {"st_taken": st_taken, "n_missed": len(st_missed), "windows": w_out}
