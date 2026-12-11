#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from typing import Any
import numpy as np
import pandas as pd

from w1b_exec_lib import CUTOFF_924_HI, CUTOFF_924_LO, calc_fee_rates  # noqa: E402
from w1b_eval_lib import slice_metrics  # noqa: E402


def trace_swing_pxin(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, px_in: float,
    exit_mode: str, cut_thr: float = -0.01, c_buy: float = 0.00125, c_sell: float = 0.00175,
) -> tuple[int, np.ndarray, float, str]:
    """Causal daily MTM trace from explicit qfq entry price px_in (T0 intraday fill or 09:25 open)."""
    ht, ao, ac_ff, pac = px["ht"], px["ao"], px["ac_ff"], px["pac"]
    is_dt, sell_o = px["is_dt"], px["sellable_open"]
    base_hold = {"D1": 1, "D2": 2, "D3": 3, "D5": 5, "ASYM_D3": 3, "ASYM_D5": 5}[exit_mode]
    tgt_t = min(ent_t + base_hold, i1_cut)
    use_asym = exit_mode.startswith("ASYM_")

    last_ac, prev_eq = px_in, 1.0
    d_list: list[float] = []
    defer_open = False
    ex_t, ex_px, reason = i1_cut, px_in, "EOD"

    for d in range(ent_t, i1_cut + 1):
        if defer_open and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t, reason = d, "DEFER_OPEN"
            break
        if use_asym and (d == ent_t + 1) and ht[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0 and np.isfinite(pac[d, m]) and pac[d, m] > 0:
            n1_op = float(ao[d, m]) / float(pac[d, m]) - 1.0
            if n1_op < cut_thr:
                if sell_o[d, m]:
                    ex_px = float(ao[d, m])
                    end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
                    d_list.append(end_eq / prev_eq - 1.0)
                    ex_t, reason = d, "ASYM_N1_CUT"
                    break
                defer_open = True

        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + c_buy))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq

        if d == i1_cut:
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t, reason = i1_cut, "END_CUT"
            break
        if defer_open:
            continue
        if d >= tgt_t:
            if ht[d, m] and (not is_dt[d, m]) and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0:
                ex_px = cur_ac
                end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
                d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
                ex_t, reason = d, ("TGT_CLOSE" if d == tgt_t else "DEFER_CLOSE")
                break
            defer_open = True

    net_r = float((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r, reason


def apply_causal_fill_and_seal_check(
    data: dict[str, Any], trig_bar: np.ndarray, valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Given trigger bar index t (0..46, or -1 if no trigger), enforce strict t+1 open fill
    and skip if bar t+1 opens >= limit_up_raw - 0.01 AND is sealed (low >= limit_up_raw - 0.01).
    """
    cands = data["cands"]
    op, lo, qr = data["op"], data["lo"], cands["qr_raw"].to_numpy(np.float64)
    lim_up = cands["limit_up_raw"].to_numpy(np.float64)
    N = len(cands)

    trig = trig_bar.copy()
    if valid_mask is not None:
        trig = np.where(valid_mask, trig, -1)

    fill_bar = np.full(N, -1, dtype=np.int32)
    p_fill_raw = np.full(N, np.nan, dtype=np.float64)
    p_fill_qfq = np.full(N, np.nan, dtype=np.float64)
    n_sealed_skip = 0

    for i in range(N):
        tb = int(trig[i])
        if tb < 0 or tb >= 47:
            continue
        fb = tb + 1
        po = float(op[i, fb])
        pl = float(lo[i, fb])
        if not np.isfinite(po) or po <= 0:
            continue
        if po >= lim_up[i] - 0.01 and pl >= lim_up[i] - 0.01:
            n_sealed_skip += 1
            continue
        fill_bar[i] = fb
        p_fill_raw[i] = po
        p_fill_qfq[i] = po * float(qr[i])

    return {
        "fill_bar": fill_bar, "p_fill_raw": p_fill_raw, "p_fill_qfq": p_fill_qfq,
        "n_trig_raw": int((trig >= 0).sum()), "n_sealed_skip": n_sealed_skip,
        "n_filled": int((fill_bar >= 0).sum()),
    }


def eval_fills_ew_and_slots(
    px: dict[str, Any], cands: pd.DataFrame, fill_bar: np.ndarray, p_fill_qfq: np.ndarray,
    exit_mode: str, cut_thr: float, rt_bps: float, i0: int, i1_cut: int, excl_924: bool = True,
) -> dict[str, Any]:
    """Evaluate EW1 (daily top-1), 2Slot, and Act_1S over [i0, i1_cut] using explicit p_fill_qfq."""
    dates = px["dates"][: i1_cut + 1]
    c_b, c_s = calc_fee_rates(rt_bps)
    T_w = i1_cut - i0 + 1

    ent_map: dict[int, int] = {}
    ent_arr = cands["ent_t"].to_numpy(np.int32)
    sig_arr = cands["sig_ti"].to_numpy(np.int32)
    j_arr = cands["j"].to_numpy(np.int32)
    hhmm_arr = None

    for i in range(len(cands)):
        if fill_bar[i] >= 0 and i0 <= ent_arr[i] < i1_cut and sig_arr[i] >= i0:
            ds_e = str(dates[ent_arr[i]])
            if excl_924 and CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI:
                continue
            ent_map[int(ent_arr[i])] = i

    # EW1
    day_r: list[list[float]] = [[] for _ in range(T_w)]
    ew_trades: list[dict[str, Any]] = []
    for et, r_i in sorted(ent_map.items()):
        m = int(j_arr[r_i])
        ex_t, d_rets, net_r, rsn = trace_swing_pxin(px, m, et, i1_cut, float(p_fill_qfq[r_i]), exit_mode, cut_thr, c_b, c_s)
        for s_i, dr in enumerate(d_rets):
            if et + s_i <= i1_cut:
                day_r[et + s_i - i0].append(float(dr))
        ew_trades.append({
            "cand_idx": r_i, "ent_t": et, "ex_t": ex_t, "m": m,
            "entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]),
            "code6": str(cands["code6"].iat[r_i]), "name": str(cands["name"].iat[r_i]),
            "fill_bar": int(fill_bar[r_i]), "p_fill_qfq": float(p_fill_qfq[r_i]),
            "ret": float(net_r), "days": int(ex_t - et), "reason": rsn,
        })
    ew_dr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    ew_hf = np.array([1.0 if x else 0.0 for x in day_r], dtype=np.float64)
    ew_df = pd.DataFrame(ew_trades)

    # K-Slot (2Slot & Act_1S)
    res_slots: dict[str, Any] = {}
    for K, nm in [(2, "2Slot"), (1, "Act_1S")]:
        slot_dr = np.zeros((K, T_w), dtype=np.float64)
        slot_act = np.zeros((K, T_w), dtype=bool)
        busy = [-1] * K
        held_j = [-1] * K
        trades_k: list[dict[str, Any]] = []
        for t in range(i0, i1_cut):
            if t not in ent_map:
                continue
            free_s = [k for k in range(K) if t > busy[k]]
            if not free_s:
                continue
            r_i = ent_map[t]
            m = int(j_arr[r_i])
            hj = {held_j[k] for k in range(K) if busy[k] >= t and held_j[k] >= 0}
            if m in hj:
                continue
            ex_t, d_rets, net_r, rsn = trace_swing_pxin(px, m, t, i1_cut, float(p_fill_qfq[r_i]), exit_mode, cut_thr, c_b, c_s)
            k0 = free_s[0]
            dur = min(len(d_rets), i1_cut - t + 1)
            slot_dr[k0, t - i0 : t - i0 + dur] = d_rets[:dur]
            slot_act[k0, t - i0 : t - i0 + dur] = True
            busy[k0], held_j[k0] = int(ex_t), m
            trades_k.append({
                "slot": k0 + 1, "entry_date": str(dates[t]), "exit_date": str(dates[min(ex_t, i1_cut)]),
                "code6": str(cands["code6"].iat[r_i]), "name": str(cands["name"].iat[r_i]),
                "fill_bar": int(fill_bar[r_i]), "ret": float(net_r), "days": int(ex_t - t), "reason": rsn,
            })
        res_slots[nm] = (np.mean(slot_dr, axis=0), np.any(slot_act, axis=0).astype(np.float64), pd.DataFrame(trades_k))

    return {"EW_Top1": (ew_dr, ew_hf, ew_df), **res_slots}


def eval_l51_fill_yield_5m(
    px: dict[str, Any], cands: pd.DataFrame, fill_bar: np.ndarray, p_fill_qfq: np.ndarray,
    l51_traces_by_ent: dict[int, tuple[int, np.ndarray, float, int, int, str, str]],
    exit_mode: str, cut_thr: float, rt_bps: float, i0: int, i1_cut: int,
    yield_at_0925: bool = True, excl_924: bool = True,
) -> dict[str, Any]:
    """Simulate 1-slot L5.1 baseline vs L5.1 + W2_B2 5m Empty-Day Fill (optional 09:25 yield)."""
    dates = px["dates"]
    c_b, c_s = calc_fee_rates(rt_bps)
    ht, ao, ac_ff, pac, is_dt, sell_o = px["ht"], px["ao"], px["ac_ff"], px["pac"], px["is_dt"], px["sellable_open"]

    ent_map: dict[int, int] = {}
    ent_arr = cands["ent_t"].to_numpy(np.int32)
    sig_arr = cands["sig_ti"].to_numpy(np.int32)
    j_arr = cands["j"].to_numpy(np.int32)
    for i in range(len(cands)):
        if fill_bar[i] >= 0 and i0 <= ent_arr[i] < i1_cut and sig_arr[i] >= i0:
            ent_map[int(ent_arr[i])] = i

    T_w = i1_cut - i0 + 1
    l51_dr = np.zeros(T_w, dtype=np.float64)
    l51_hf = np.zeros(T_w, dtype=np.float64)
    l51_taken: list[int] = []
    t = i0
    while t < i1_cut:
        tr = l51_traces_by_ent.get(t)
        if tr is None or tr[3] < i0:
            t += 1
            continue
        ex_t, d_rets, _, _, _, _, _ = tr
        dur = min(len(d_rets), i1_cut - t + 1)
        l51_dr[t - i0 : t - i0 + dur] = d_rets[:dur]
        l51_hf[t - i0 : t - i0 + dur] = 1.0
        l51_taken.append(t)
        t = ex_t + 1

    comb_dr = np.zeros(T_w, dtype=np.float64)
    comb_hf = np.zeros(T_w, dtype=np.float64)
    base_hold = {"D1": 1, "D2": 2, "D3": 3, "D5": 5, "ASYM_D3": 3, "ASYM_D5": 5}[exit_mode]
    use_asym = exit_mode.startswith("ASYM_")

    owner = "CASH"
    l51_busy_until = -1
    w2_pos: dict[str, Any] | None = None
    last_exit_t = -1
    l51_comb_entries: list[int] = []
    w2_trades: list[dict[str, Any]] = []
    n_yields = 0

    for cur_t in range(i0, i1_cut + 1):
        ds_t = str(dates[cur_t])
        is_924 = excl_924 and (CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI)

        if owner == "L51":
            if cur_t <= l51_busy_until:
                continue
            owner = "CASH"

        if owner == "W2" and w2_pos is not None:
            m = w2_pos["m"]
            px_in = w2_pos["px_in"]
            prev_eq = w2_pos["prev_eq"]
            l51_sig = l51_traces_by_ent.get(cur_t) if (cur_t < i1_cut and not is_924) else None
            if yield_at_0925 and l51_sig is not None and l51_sig[3] >= i0:
                if ht[cur_t, m] and sell_o[cur_t, m] and np.isfinite(ao[cur_t, m]) and ao[cur_t, m] > 0:
                    ex_px = float(ao[cur_t, m])
                    end_eq = (ex_px * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                    r_exit_day = end_eq / prev_eq - 1.0
                    w2_trades.append({
                        "entry_date": str(dates[w2_pos["ent_t"]]), "exit_date": ds_t,
                        "code6": w2_pos["code6"], "ret": float(end_eq - 1.0), "reason": "YIELD_L51_0925",
                    })
                    n_yields += 1
                    w2_pos = None
                    ex_t, d_rets, _, _, _, _, _ = l51_sig
                    dur = min(len(d_rets), i1_cut - cur_t + 1)
                    comb_dr[cur_t - i0] = (1.0 + r_exit_day) * (1.0 + d_rets[0]) - 1.0
                    if dur > 1:
                        comb_dr[cur_t - i0 + 1 : cur_t - i0 + dur] = d_rets[1:dur]
                    comb_hf[cur_t - i0 : cur_t - i0 + dur] = 1.0
                    l51_busy_until, owner = ex_t, "L51"
                    l51_comb_entries.append(cur_t)
                    continue

            exited = False
            if w2_pos["defer_open"] and ht[cur_t, m] and sell_o[cur_t, m] and np.isfinite(ao[cur_t, m]) and ao[cur_t, m] > 0:
                ex_px = float(ao[cur_t, m])
                end_eq = (ex_px * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                comb_dr[cur_t - i0] = end_eq / prev_eq - 1.0
                comb_hf[cur_t - i0] = 1.0
                w2_trades.append({"entry_date": str(dates[w2_pos["ent_t"]]), "exit_date": ds_t, "code6": w2_pos["code6"], "ret": float(end_eq - 1.0), "reason": "DEFER_OPEN"})
                exited = True
            elif use_asym and (cur_t == w2_pos["ent_t"] + 1) and ht[cur_t, m] and np.isfinite(ao[cur_t, m]) and np.isfinite(pac[cur_t, m]) and pac[cur_t, m] > 0:
                if (float(ao[cur_t, m]) / float(pac[cur_t, m]) - 1.0) < cut_thr:
                    if sell_o[cur_t, m] and ao[cur_t, m] > 0:
                        ex_px = float(ao[cur_t, m])
                        end_eq = (ex_px * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                        comb_dr[cur_t - i0] = end_eq / prev_eq - 1.0
                        comb_hf[cur_t - i0] = 1.0
                        w2_trades.append({"entry_date": str(dates[w2_pos["ent_t"]]), "exit_date": ds_t, "code6": w2_pos["code6"], "ret": float(end_eq - 1.0), "reason": "ASYM_N1_CUT"})
                        exited = True
                    else:
                        w2_pos["defer_open"] = True

            if exited:
                w2_pos, owner, last_exit_t = None, "CASH", cur_t
                continue

            cur_ac = float(ac_ff[cur_t, m]) if (ht[cur_t, m] and np.isfinite(ac_ff[cur_t, m]) and ac_ff[cur_t, m] > 0) else w2_pos["last_ac"]
            w2_pos["last_ac"] = cur_ac
            end_eq = cur_ac / (px_in * (1.0 + c_b))
            day_r_c = end_eq / prev_eq - 1.0
            w2_pos["prev_eq"] = end_eq
            comb_hf[cur_t - i0] = 1.0
            if cur_t == i1_cut:
                end_fin = (cur_ac * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                comb_dr[cur_t - i0] = (1.0 + day_r_c) * (end_fin / end_eq) - 1.0
                w2_trades.append({"entry_date": str(dates[w2_pos["ent_t"]]), "exit_date": ds_t, "code6": w2_pos["code6"], "ret": float(end_fin - 1.0), "reason": "END_CUT"})
                w2_pos, owner, last_exit_t = None, "CASH", cur_t
            elif (not w2_pos["defer_open"]) and (cur_t >= w2_pos["tgt_t"]):
                if ht[cur_t, m] and (not is_dt[cur_t, m]) and np.isfinite(ac_ff[cur_t, m]) and ac_ff[cur_t, m] > 0:
                    end_fin = (cur_ac * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                    comb_dr[cur_t - i0] = (1.0 + day_r_c) * (end_fin / end_eq) - 1.0
                    w2_trades.append({"entry_date": str(dates[w2_pos["ent_t"]]), "exit_date": ds_t, "code6": w2_pos["code6"], "ret": float(end_fin - 1.0), "reason": "TGT_CLOSE"})
                    w2_pos, owner, last_exit_t = None, "CASH", cur_t
                else:
                    comb_dr[cur_t - i0] = day_r_c
                    w2_pos["defer_open"] = True
            else:
                comb_dr[cur_t - i0] = day_r_c
            continue

        if cur_t >= i1_cut or is_924 or cur_t <= last_exit_t:
            continue
        l51_sig = l51_traces_by_ent.get(cur_t)
        if l51_sig is not None and l51_sig[3] >= i0:
            ex_t, d_rets, _, _, _, _, _ = l51_sig
            dur = min(len(d_rets), i1_cut - cur_t + 1)
            comb_dr[cur_t - i0 : cur_t - i0 + dur] = d_rets[:dur]
            comb_hf[cur_t - i0 : cur_t - i0 + dur] = 1.0
            l51_busy_until, owner = ex_t, "L51"
            l51_comb_entries.append(cur_t)
            continue

        if cur_t in ent_map:
            r_i = ent_map[cur_t]
            m = int(j_arr[r_i])
            px_in = float(p_fill_qfq[r_i])
            cur_ac = float(ac_ff[cur_t, m]) if (ht[cur_t, m] and np.isfinite(ac_ff[cur_t, m]) and ac_ff[cur_t, m] > 0) else px_in
            end_eq = cur_ac / (px_in * (1.0 + c_b))
            comb_dr[cur_t - i0] = end_eq - 1.0
            comb_hf[cur_t - i0] = 1.0
            w2_pos = {
                "m": m, "ent_t": cur_t, "tgt_t": min(cur_t + base_hold, i1_cut),
                "px_in": px_in, "last_ac": cur_ac, "prev_eq": end_eq,
                "defer_open": False, "code6": str(cands["code6"].iat[r_i]),
            }
            owner = "W2"

    return {
        "l51_dr": l51_dr, "l51_hf": l51_hf,
        "comb_dr": comb_dr, "comb_hf": comb_hf,
        "l51_taken_n": len(l51_taken), "l51_comb_n": len(l51_comb_entries),
        "n_l51_displaced": len(set(l51_taken) - set(l51_comb_entries)),
        "n_yields": n_yields, "w2_fill_trades": pd.DataFrame(w2_trades),
    }
