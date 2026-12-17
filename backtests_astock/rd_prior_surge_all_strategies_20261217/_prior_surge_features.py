#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_prior_surge_features.py — Exact causal wave_start locator, prior-surge features & confounder controls."""
from __future__ import annotations

from typing import Any
import numpy as np

ZT_TRIGGER_STRATS = {
    "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_5ban", "s_duli_kayidong",
    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_duli_20cm",
}
BREAK_PULLBACK_STRATS = {"s_high", "s_abn12", "s_abn12_ge13T", "s_duli_4b"}


def compute_abn_for_stock(
    dts: list[str], ac: np.ndarray, ld: np.ndarray, idx_d2i: dict[str, int], imap_arr: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute causal (sp10, sp30) maps indexed by date, matching s44_rules_engine."""
    valid_i = [i for i, d in enumerate(dts) if d in idx_d2i]
    if len(valid_i) < 2:
        return {}, {}
    sub_dts = [dts[i] for i in valid_i]
    sub_ac = ac[valid_i]
    sub_ld = ld[valid_i]
    mi = [idx_d2i[d] for d in sub_dts]
    im_l = imap_arr.tolist()
    ac_l = sub_ac.tolist()
    ld_l = sub_ld.tolist()
    n = len(sub_dts)

    chain = [1.0] * n
    for t in range(1, n):
        vc, vp = im_l[mi[t]], im_l[mi[t - 1]] if mi[t - 1] >= 0 else 0.0
        chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]

    f10 = f30 = 0
    sp10_m: dict[str, float] = {}
    sp30_m: dict[str, float] = {}
    for t in range(1, n):
        at = ac_l[t]
        if ld_l[t] <= 5.0 or at <= 0.0 or ac_l[t - 1] <= 0.0:
            f10 = f30 = t
            sp10_m[sub_dts[t]], sp30_m[sub_dts[t]] = 100.0, 200.0
            continue
        if mi[t] - mi[t - 1] > 1:
            if t - 1 > f10:
                f10 = t - 1
            if t - 1 > f30:
                f30 = t - 1

        ct = chain[t]
        lo10, trig10 = max(f10, t - 10), False
        s10 = 100.0
        if lo10 <= t - 1 and at >= 1.45 * min(ac_l[lo10:t]):
            v10 = max((at / ac_l[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
            if v10 >= 100.0:
                trig10, s10 = True, 100.0 - v10
        if not trig10:
            ln10 = max(f10, t - 9)
            best10 = 1e9
            for b in range(ln10, t):
                if ac_l[b] > 0:
                    need = ac_l[b] * (ct / chain[b] + 1.0)
                    cand = (need / at - 1.0) * 100.0
                    if cand < best10:
                        best10 = cand
            if best10 < 1e8:
                s10 = best10

        lo30, trig30 = max(f30, t - 30), False
        s30 = 200.0
        if lo30 <= t - 1 and at >= 2.40 * min(ac_l[lo30:t]):
            v30 = max((at / ac_l[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
            if v30 >= 200.0:
                trig30, s30 = True, 200.0 - v30
        if not trig30:
            ln30 = max(f30, t - 29)
            best30 = 1e9
            for b in range(ln30, t):
                if ac_l[b] > 0:
                    need = ac_l[b] * (ct / chain[b] + 2.0)
                    cand = (need / at - 1.0) * 100.0
                    if cand < best30:
                        best30 = cand
            if best30 < 1e8:
                s30 = best30

        if trig10:
            f10 = t
        if trig30:
            f30 = t
        sp10_m[sub_dts[t]] = float(s10)
        sp30_m[sub_dts[t]] = float(s30)
    return sp10_m, sp30_m


def find_wave_start_idx(stk: dict[str, Any], i_sig: int, sid: str) -> int:
    """Strictly causal wave_start index (day close immediately before current main wave)."""
    streak = stk["streak"]
    is_zt = stk["is_zt"]
    if sid in ZT_TRIGGER_STRATS:
        k = max(1, int(streak[i_sig]))
        return max(0, i_sig - k)
    if sid in BREAK_PULLBACK_STRATS:
        j = i_sig - 1
        while j >= 0 and not bool(is_zt[j]):
            j -= 1
        if j >= 0:
            k = max(1, int(streak[j]))
            return max(0, j - k)
        return max(0, i_sig - 1)
    # s_fangong / s_fangong_legs
    if bool(is_zt[i_sig]):
        k = max(1, int(streak[i_sig]))
        return max(0, i_sig - k)
    return max(0, i_sig - 1)


def _max_runup_pairs(arr_lo: np.ndarray, arr_hi: np.ndarray, strict_after: bool = True) -> tuple[float, int, int]:
    """Return (max_runup, t1_rel_idx, t2_rel_idx) in O(W)."""
    n = len(arr_lo)
    if n < 2:
        return 0.0, 0, 0
    best_r = 0.0
    best_i, best_j = 0, 0
    min_v = float(arr_lo[0])
    min_i = 0
    for j in range(n):
        if strict_after and j == 0:
            continue
        hi_v = float(arr_hi[j])
        if min_v > 0 and hi_v > 0:
            r = hi_v / min_v - 1.0
            if r > best_r:
                best_r, best_i, best_j = r, min_i, j
        lo_v = float(arr_lo[j])
        if lo_v > 0 and (min_v <= 0 or lo_v < min_v):
            min_v, min_i = lo_v, j
    return float(best_r), int(best_i), int(best_j)


def extract_prior_surge_features(
    stk: dict[str, Any], i_sig: int, sid: str, sp10_m: dict[str, float], sp30_m: dict[str, float],
) -> dict[str, Any]:
    dts = stk["dates"]
    ac, ah, al, iz, sk = stk["ac"], stk["ah"], stk["al"], stk["is_zt"], stk["streak"]
    ws = find_wave_start_idx(stk, i_sig, sid)
    sig_dt = dts[i_sig]
    ws_dt = dts[ws]

    feats: dict[str, Any] = {
        "sig_streak_actual": int(sk[i_sig]),
        "ws_date": ws_dt,
        "curr_wave_len": int(i_sig - ws),
    }

    for w in (10, 15, 20):
        lo_c = max(0, ws - w)
        ac_win = ac[lo_c : ws + 1]
        r_cc, t1_r, t2_r = _max_runup_pairs(ac_win, ac_win, strict_after=True)
        lo_b = max(0, ws - w + 1)
        al_win = al[lo_b : ws + 1]
        ah_win = ah[lo_b : ws + 1]
        r_hl, _, _ = _max_runup_pairs(al_win, ah_win, strict_after=False)
        net_r = float(ac[ws] / ac[lo_c] - 1.0) if (ac[lo_c] > 0 and ac[ws] > 0) else 0.0

        iz_win = iz[lo_b : ws + 1]
        sk_win = sk[lo_b : ws + 1]
        zt_cnt = int(np.sum(iz_win))
        max_sk = int(np.max(sk_win)) if len(sk_win) > 0 else 0

        feats[f"prior_max_runup_{w}d"] = float(r_cc)
        feats[f"prior_max_runup_hl_{w}d"] = float(r_hl)
        feats[f"prior_net_ret_{w}d"] = float(net_r)
        feats[f"prior_zt_cnt_{w}d"] = zt_cnt
        feats[f"prior_max_streak_{w}d"] = max_sk

        if w == 20:
            t1_abs = lo_c + t1_r
            t2_abs = lo_c + t2_r
            feats["prior_trough_date_20d"] = dts[t1_abs]
            feats["prior_peak_date_20d"] = dts[t2_abs]
            if r_cc > 0 and ac[t2_abs] > 0:
                feats["prior_peak_dd_20d"] = float(ac[ws] / ac[t2_abs] - 1.0)
                min_after = float(np.min(ac[t2_abs : ws + 1]))
                feats["prior_max_dd_after_peak_20d"] = float(min_after / ac[t2_abs] - 1.0)
                denom = float(ac[t2_abs] - ac[t1_abs])
                feats["prior_retrace_ratio_20d"] = float((ac[t2_abs] - ac[ws]) / denom) if denom > 1e-12 else 0.0
            else:
                feats["prior_peak_dd_20d"] = 0.0
                feats["prior_max_dd_after_peak_20d"] = 0.0
                feats["prior_retrace_ratio_20d"] = 0.0

    # Standard 20d window [i_sig - 20 .. ws] excluding current wave
    lo_s = max(0, i_sig - 20)
    if ws > lo_s:
        ac_sw = ac[lo_s : ws + 1]
        r_sw, _, _ = _max_runup_pairs(ac_sw, ac_sw, strict_after=True)
        iz_sw = iz[lo_s + 1 : ws + 1]
        sk_sw = sk[lo_s + 1 : ws + 1]
        feats["std20_ex_wave_runup"] = float(r_sw)
        feats["std20_ex_wave_zt_cnt"] = int(np.sum(iz_sw)) if len(iz_sw) > 0 else 0
        feats["std20_ex_wave_max_streak"] = int(np.max(sk_sw)) if len(sk_sw) > 0 else 0
    else:
        feats["std20_ex_wave_runup"] = 0.0
        feats["std20_ex_wave_zt_cnt"] = 0
        feats["std20_ex_wave_max_streak"] = 0

    # Also alternative wave_start = i_sig - 1 sensitivity (for 20cm multi-board check)
    ws_alt = max(0, i_sig - 1)
    lo_alt = max(0, ws_alt - 20)
    r_alt, _, _ = _max_runup_pairs(ac[lo_alt : ws_alt + 1], ac[lo_alt : ws_alt + 1], strict_after=True)
    feats["prior_max_runup_20d_t1alt"] = float(r_alt)

    # Days since last prior ZT <= ws
    ds_prior = 999
    for j in range(ws, max(-1, ws - 61), -1):
        if bool(iz[j]):
            ds_prior = ws - j
            break
    feats["prior_days_since_last_zt"] = int(ds_prior)

    # Confounders: abnormal space on sig_date + pos60/pos250/pos750/dd250 at ws & sig_date
    sp10 = float(sp10_m.get(sig_dt, 100.0))
    sp30 = float(sp30_m.get(sig_dt, 200.0))
    feats["sp10_sig"] = sp10
    feats["sp30_sig"] = sp30
    feats["min_abn_space_sig"] = float(min(sp10, sp30))

    def _pos_dd(idx_end: int, win: int) -> tuple[float, float]:
        w_arr = ac[max(0, idx_end - win + 1) : idx_end + 1]
        if len(w_arr) == 0 or ac[idx_end] <= 0:
            return np.nan, np.nan
        lo_v, hi_v = float(np.min(w_arr)), float(np.max(w_arr))
        pos = float((ac[idx_end] - lo_v) / (hi_v - lo_v)) if hi_v > lo_v + 1e-12 else 0.5
        dd = float(ac[idx_end] / hi_v - 1.0) if hi_v > 0 else 0.0
        return pos, dd

    p60_ws, dd60_ws = _pos_dd(ws, 60)
    p250_ws, dd250_ws = _pos_dd(ws, 250)
    p750_ws, _ = _pos_dd(ws, 750)
    p250_sig, dd250_sig = _pos_dd(i_sig, 250)
    feats["pos60_ws"] = p60_ws
    feats["dd60_ws"] = dd60_ws
    feats["pos250_ws"] = p250_ws
    feats["dd250_ws"] = dd250_ws
    feats["pos750_ws"] = p750_ws
    feats["pos250_sig"] = p250_sig
    feats["dd250_sig"] = dd250_sig
    return feats
