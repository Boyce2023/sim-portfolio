#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l45_queue_ops.py — Close-tie D1D2/Greeks queue switcher & exact queue-aligned paired diff builder."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from l43_sim_engine import build_l41_queue


def build_row_maps(bundle: dict[str, Any], sc_elig_mask: np.ndarray) -> dict[str, dict[tuple[int, int], float]]:
    """Build causal lookup maps indexed by (sig_t, stock_j) for close-tie breaker."""
    df, proj, gr = bundle["df"], bundle["proj"], bundle["greeks"]
    ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    T = int(bundle["px"]["T"])
    d1_m, d2_m, q3_m, ovh_m = {}, {}, {}, {}
    bg_m, beta_m, vega_m, gamma_m, alpha_m = {}, {}, {}, {}, {}
    d1, d2 = proj["d1_inst_dual"], proj["d2_breadth_dual"]
    q3, ovh = proj["is_q3_pri"], proj["ovh_f_max"]
    beta, vega, gamma, alpha = gr["beta"], gr["vega"], gr["gamma"], gr["alpha"]
    for i in np.flatnonzero(sc_elig_mask):
        if 0 <= ti[i] < T:
            k = (int(ti[i]), int(jj[i]))
            d1_m[k] = float(d1[i])
            d2_m[k] = float(d2[i])
            q3_m[k] = float(q3[i])
            ovh_m[k] = float(ovh[i])
            beta_m[k] = float(beta[i])
            vega_m[k] = float(vega[i])
            gamma_m[k] = float(gamma[i])
            alpha_m[k] = float(alpha[i])
    return {
        "d1": d1_m, "d2": d2_m, "q3": q3_m, "ovh": ovh_m,
        "beta": beta_m, "vega": vega_m, "gamma": gamma_m, "alpha": alpha_m,
    }


def apply_close_tie_queue(
    base_qd: dict[int, list[dict[str, Any]]], rmaps: dict[str, dict[tuple[int, int], float]],
    cfg: dict[str, Any],
) -> dict[int, list[dict[str, Any]]]:
    """Close-tie D1+D2 or Branch-Greek breaker inside small score gap (never overrides big lead)."""
    ct_mode = str(cfg.get("ct_mode", "none"))
    if ct_mode == "none":
        return base_qd
    max_gap = float(cfg.get("ct_gap", 3.0))
    d1_th = float(cfg.get("ct_d1", 35.0))
    d2_th = float(cfg.get("ct_d2", 48.0))
    same_tier = bool(cfg.get("ct_same_tier", True))
    skip_pol = bool(cfg.get("ct_skip_pol", True))

    d1_m, d2_m, q3_m = rmaps["d1"], rmaps["d2"], rmaps["q3"]
    beta_m, vega_m, gamma_m, alpha_m = rmaps["beta"], rmaps["vega"], rmaps["gamma"], rmaps["alpha"]

    def _is_clean_d1d2(k: tuple[int, int]) -> bool:
        return (d1_m.get(k, 0.0) >= d1_th) and (d2_m.get(k, 0.0) >= d2_th) and (q3_m.get(k, 0.0) < 0.5)

    def _is_good_bg(c: dict[str, Any], k: tuple[int, int]) -> bool:
        br = str(c["branch"])
        if br == "POL":
            return (vega_m.get(k, 1.0) >= 1.05) and (beta_m.get(k, 1.0) >= 0.70)
        if br == "SG":
            return (gamma_m.get(k, 0.0) > 0.0) and (beta_m.get(k, 1.0) >= 0.70)
        if br == "PB":
            return alpha_m.get(k, 0.0) > 0.0
        return True

    out: dict[int, list[dict[str, Any]]] = {}
    for ent_t, cands in base_qd.items():
        if len(cands) < 2:
            out[ent_t] = cands
            continue
        lst = list(cands)
        c0 = lst[0]
        k0 = (int(c0["sig_t"]), int(c0["m"]))
        if skip_pol and str(c0["branch"]) == "POL":
            out[ent_t] = lst
            continue

        if ct_mode == "d1d2":
            if not _is_clean_d1d2(k0):
                for j in range(1, min(4, len(lst))):
                    cj = lst[j]
                    if same_tier and int(cj["tier"]) != int(c0["tier"]):
                        continue
                    if float(c0["score"]) - float(cj["score"]) <= max_gap:
                        kj = (int(cj["sig_t"]), int(cj["m"]))
                        if _is_clean_d1d2(kj):
                            lst[0], lst[j] = lst[j], lst[0]
                            break
        elif ct_mode == "bg":
            if not _is_good_bg(c0, k0):
                for j in range(1, min(4, len(lst))):
                    cj = lst[j]
                    if same_tier and int(cj["tier"]) != int(c0["tier"]):
                        continue
                    if float(c0["score"]) - float(cj["score"]) <= max_gap:
                        kj = (int(cj["sig_t"]), int(cj["m"]))
                        if _is_good_bg(cj, kj):
                            lst[0], lst[j] = lst[j], lst[0]
                            break
        elif ct_mode == "d1d2_or_bg":
            ok0 = _is_clean_d1d2(k0) and _is_good_bg(c0, k0)
            if not ok0:
                for j in range(1, min(4, len(lst))):
                    cj = lst[j]
                    if same_tier and int(cj["tier"]) != int(c0["tier"]):
                        continue
                    if float(c0["score"]) - float(cj["score"]) <= max_gap:
                        kj = (int(cj["sig_t"]), int(cj["m"]))
                        if _is_clean_d1d2(kj) and _is_good_bg(cj, kj):
                            lst[0], lst[j] = lst[j], lst[0]
                            break
        out[ent_t] = lst
    return out


def build_l45_queue(
    bundle: dict[str, Any], sc: np.ndarray, tier: np.ndarray, top_k: int,
    sp: dict[str, Any], rmaps: dict[str, dict[tuple[int, int], float]],
    end_cutoff: str, thr: float = 95.0, hd_arr: np.ndarray | None = None,
    br_arr: np.ndarray | None = None, rc_arr: np.ndarray | None = None,
) -> dict[int, list[dict[str, Any]]]:
    hd = bundle["hd0"] if hd_arr is None else hd_arr
    br = bundle["br0"] if br_arr is None else br_arr
    rc = bundle["rc0"] if rc_arr is None else rc_arr
    qd = build_l41_queue(
        bundle["df"], bundle["px"], sc, thr, hd, br, bundle["feat"]["tie_ortho"], rc,
        tier_arr=tier, end_cutoff=end_cutoff, top_k=top_k,
    )
    return apply_close_tie_queue(qd, rmaps, sp["cfg"])


def build_paired_inputs_l45(
    bundle: dict[str, Any], sc_base: np.ndarray, qd_base: dict[int, list[dict[str, Any]]],
    sc_new: np.ndarray, qd_new: dict[int, list[dict[str, Any]]],
    thr: float = 95.0, min_gap: float = -2.0, max_gap: float = 4.5,
) -> dict[str, np.ndarray]:
    """Build union-day Daily-Top1 directly from queues (reflects close-tie swaps) & All-Signals arrays."""
    px, df, gap = bundle["px"], bundle["df"], bundle["gap"]
    ds, hd_base = bundle["feat"]["ds"], bundle["hd0"]
    T = int(px["T"])
    dates = px["dates"]
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = np.minimum(sig_ti + 1, T - 1)
    jj = df["j"].to_numpy(np.int32)
    buyable = (sig_ti + 1 < T - 1) & px["buyable_open"][ent_ti, jj] & (px["ao"][ent_ti, jj] > 0)
    sw_ok = (gap >= min_gap) & (gap <= max_gap) & buyable

    sig_o = (sc_base >= thr) & sw_ok
    sig_n = (sc_new >= thr) & sw_ok
    sig_u = sig_o | sig_n
    df_all = pd.DataFrame({
        "ds": ds[sig_u], "ent": ent_ti[sig_u],
        "hd_o": np.where(sig_o[sig_u], hd_base[sig_u], 0),
        "jj_o": np.where(sig_o[sig_u], jj[sig_u], -1),
        "hd_n": np.where(sig_n[sig_u], hd_base[sig_u], 0),
        "jj_n": np.where(sig_n[sig_u], jj[sig_u], -1),
    })

    def _top1_map(qd: dict[int, list[dict[str, Any]]]) -> dict[str, tuple[int, int, int]]:
        mp: dict[str, tuple[int, int, int]] = {}
        for et, cands in qd.items():
            for c in cands:
                if min_gap <= float(c["gap_pct"]) <= max_gap and float(c["score"]) >= thr:
                    d_s = str(dates[int(c["sig_t"])])
                    mp[d_s] = (int(et), int(c["m"]), int(c["hold_days"]))
                    break
        return mp

    mo, mn = _top1_map(qd_base), _top1_map(qd_new)
    all_ds = sorted(set(mo) | set(mn))
    n1 = len(all_ds)
    eo, jo, ho = np.zeros(n1, np.int32), np.full(n1, -1, np.int32), np.zeros(n1, np.int16)
    en, jn, hn = np.zeros(n1, np.int32), np.full(n1, -1, np.int32), np.zeros(n1, np.int16)
    for i, d_v in enumerate(all_ds):
        ro = mo.get(d_v)
        rn = mn.get(d_v)
        eo[i] = ro[0] if ro is not None else rn[0]
        jo[i] = ro[1] if ro is not None else -1
        ho[i] = ro[2] if ro is not None else 0
        en[i] = rn[0] if rn is not None else ro[0]
        jn[i] = rn[1] if rn is not None else -1
        hn[i] = rn[2] if rn is not None else 0

    return {
        "ds_a": df_all["ds"].to_numpy(),
        "ent_ao": df_all["ent"].to_numpy(np.int32), "jj_ao": df_all["jj_o"].to_numpy(np.int32), "hd_ao": df_all["hd_o"].to_numpy(np.int16),
        "ent_an": df_all["ent"].to_numpy(np.int32), "jj_an": df_all["jj_n"].to_numpy(np.int32), "hd_an": df_all["hd_n"].to_numpy(np.int16),
        "ds_1": np.array(all_ds), "ent_1o": eo, "jj_1o": jo, "hd_1o": ho, "ent_1n": en, "jj_1n": jn, "hd_1n": hn,
    }
