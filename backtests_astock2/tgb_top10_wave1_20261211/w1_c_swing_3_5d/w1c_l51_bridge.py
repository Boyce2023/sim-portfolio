#!/opt/homebrew/bin/python3.13
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_c_swing_3_5d"
for _p in (str(L50_DIR), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import w1c_exec_eval as ev  # noqa: E402


def compute_exact_avm_pair(df: pd.DataFrame, px: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    amt_m, ht_m = px["amt_yi"], px["ht"]
    ti_arr = df["sig_ti"].to_numpy(np.int32)
    jj_arr = df["j"].to_numpy(np.int32)
    cur_v = np.full(len(df), np.nan, dtype=np.float64)
    prv_v = np.full(len(df), np.nan, dtype=np.float64)
    for jv in np.unique(jj_arr):
        m_j = jj_arr == jv
        tr_pos = np.flatnonzero(ht_m[:, int(jv)])
        if not len(tr_pos):
            continue
        am_s = amt_m[tr_pos, int(jv)].astype(np.float64)
        cs = np.concatenate(([0.0], np.cumsum(am_s)))
        idx = np.arange(len(am_s))
        lo = np.maximum(0, idx - 19)
        avm_s = am_s / np.maximum((cs[idx + 1] - cs[lo]) / (idx - lo + 1), 0.05)
        r_idx = np.flatnonzero(m_j)
        pos_k = np.searchsorted(tr_pos, ti_arr[r_idx])
        ok = (pos_k < len(tr_pos)) & (tr_pos[np.minimum(pos_k, len(tr_pos) - 1)] == ti_arr[r_idx])
        cur_v[r_idx[ok]] = avm_s[pos_k[ok]]
        ok_p = ok & (pos_k >= 1)
        prv_v[r_idx[ok_p]] = avm_s[pos_k[ok_p] - 1]
    return cur_v, prv_v


def load_l51_clean(end_date: str = "2026-12-02") -> dict[str, Any]:
    """Load exact L51_CORE_CLEAN baseline (255d, EW_FULL=106.97x, 2Slot=69.54x, Act_1S=552.88x)."""
    df_l50 = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    px_l50 = ref._get_px("2026-12-08")
    m2 = s4a.build_m2_seesaw_pit(px_l50, "2026-12-08")
    m3 = s4a.build_m3_resid_pit(px_l50, "2026-12-08")
    bun = s4a.build_pit_bundle(df_l50, px_l50, end_date, m2_daily=m2, m3_mat=m3)
    base = s4a.apply_spec(df_l50, bun, "L5_CORE_CLEAN")

    avm_c, avm_p = compute_exact_avm_pair(df_l50, px_l50)
    v1d = (base["br"] != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    sc_l51 = np.where((base["sc"] >= 95.0) & v1d, -1e9, base["sc"])

    return {
        "df": df_l50, "px": px_l50, "sc": sc_l51, "br": base["br"],
        "tr": base["tr"], "hd": base["hd"], "tie": base["tie"], "veto": base["veto"],
        "avm_c": avm_c, "avm_p": avm_p,
    }


def sim_l51_empty_fill_yield(
    l51: dict[str, Any], df_w1c: pd.DataFrame, sp_w1c: dict[str, Any], px_w1c: dict[str, Any],
    end_date: str = "2026-12-02", rt_bps: float = 30.0,
) -> dict[str, Any]:
    """L5.1 1-Slot + W1_C empty-day fill + unconditional next-day 09:25 yield (never modifying L5.1 core exits!)."""
    df_l, px_l = l51["df"], l51["px"]
    dates = px_l["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0 = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i1_w = int(np.searchsorted(px_w1c["dates"], end_date, side="right")) - 1
    assert np.array_equal(dates[: i1_cut + 1], px_w1c["dates"][: i1_w + 1]), "Date axis mismatch L51 vs W1C"

    # L5.1 evening signals (causal <= d close) & L5.1 buyable 09:25 pool
    top1_l51, _, sig_ti_l, _, _, hd_l, jj_l = ref._pick_and_sort_pool(
        df_l, l51["sc"], l51["hd"], None, None, -2.0, 4.5, 95.0, l51["tr"], l51["tie"], l51["veto"], i1_cut,
    )
    # Evening signal presence on day d (sc >= 95 & not veto, BEFORE seeing d+1 open gap)
    sc_l = l51["sc"]
    veto_l = np.zeros(len(sc_l), dtype=bool) if l51["veto"] is None else np.asarray(l51["veto"], dtype=bool)
    m_ev_l51 = np.isfinite(sc_l) & (sc_l >= 95.0) & (~veto_l) & (df_l["is_yizi"].to_numpy() == 0)
    l51_ev_days = set(int(x) for x in df_l.loc[m_ev_l51, "sig_ti"].unique())

    # W1_C pool mapped onto px_w1c dates (identical dates <= 2026-12-02)
    i1_w = int(np.searchsorted(px_w1c["dates"], end_date, side="right")) - 1
    pool_w = ev.build_pool_by_ent(df_w1c, sp_w1c["mask"], sp_w1c["sc"], sp_w1c["tie"], i1_w)
    top1_w = {et: rids[0] for et, rids in pool_w.items()}
    jj_w = df_w1c["j"].to_numpy(np.int32)
    sig_ti_w = df_w1c["sig_ti"].to_numpy(np.int32)
    base_hold_w = {"D1": 1, "D2": 2, "D3": 3, "D5": 5, "ASYM_D3": 3, "ASYM_D5": 5}[sp_w1c["exit"]]

    cb, cs = ev.calc_fee_rates(rt_bps)
    T_w = i1_cut - i0 + 1
    dr = np.zeros(T_w, dtype=np.float64)
    hf = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    cash, pos, last_ex = 1.0, None, -999

    for wt, t in enumerate(range(i0, i1_cut + 1)):
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else pos["sh"] * pos["last_ac"])
        ds_t = str(dates[t])
        is_924 = (ev.CUTOFF_924_LO <= ds_t <= ev.CUTOFF_924_HI)

        # 1. Process pending open exit
        if pos is not None and pos["pending"]:
            px_u = px_l if pos["src"] == "L51" else px_w1c
            m = pos["m"]
            if px_u["ht"][t, m] and px_u["sellable_open"][t, m] and np.isfinite(px_u["ao"][t, m]) and px_u["ao"][t, m] > 0:
                ex_px = float(px_u["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - cs)
                trades.append({
                    "src": pos["src"], "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": ds_t, "ret": proc / pos["cb"] - 1.0, "yielded": pos.get("yielded", False),
                })
                cash = proc
                was_yield = pos.get("yielded", False)
                pos = None
                last_ex = (t - 1) if was_yield else t

        # 2. Entry if free (L5.1 priority; W1_C only if L5.1 has no entry & didn't just close L5.1 today)
        if t < i1_cut and pos is None and (not is_924):
            if (t - last_ex >= 1) and (t in top1_l51) and (int(sig_ti_l[top1_l51[t]]) >= i0):
                r0 = top1_l51[t]
                m = int(jj_l[r0])
                px_e = float(px_l["ao"][t, m])
                pos = {
                    "src": "L51", "m": m, "ent_t": t, "px_in": px_e, "cb": cash,
                    "sh": (cash / (1.0 + cb)) / px_e, "last_ac": px_e, "pk": 0.0,
                    "pending": False, "hb": int(hd_l[r0]), "yielded": False,
                }
                cash = 0.0
            elif (t - last_ex >= 1) and (t in top1_w) and (int(sig_ti_w[top1_w[t]]) >= i0):
                r0 = top1_w[t]
                m = int(jj_w[r0])
                px_e = float(px_w1c["ao"][t, m])
                pos = {
                    "src": "W1C", "m": m, "ent_t": t, "px_in": px_e, "cb": cash,
                    "sh": (cash / (1.0 + cb)) / px_e, "last_ac": px_e, "pk": 0.0,
                    "pending": False, "hb": base_hold_w, "yielded": False,
                }
                cash = 0.0

        # 3. Mark-to-market & close exit triggers
        if pos is not None:
            px_u = px_l if pos["src"] == "L51" else px_w1c
            m = pos["m"]
            hf[wt] = 1.0
            cur_ac = float(px_u["ac_ff"][t, m]) if (px_u["ht"][t, m] and np.isfinite(px_u["ac_ff"][t, m]) and px_u["ac_ff"][t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            end_eq = pos["sh"] * cur_ac

            if t == i1_cut:
                proc = end_eq * (1.0 - cs)
                trades.append({
                    "src": pos["src"], "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": ds_t, "ret": proc / pos["cb"] - 1.0, "yielded": pos.get("yielded", False),
                })
                end_eq = proc
            elif not pos["pending"]:
                if pos["src"] == "L51":
                    # EXACT L5.1 / L4.1 core exit (NEVER modified!)
                    cr = cur_ac / pos["px_in"] - 1.0
                    pos["pk"] = max(pos["pk"], cr)
                    age = t - pos["ent_t"] + 1
                    zt_d = bool(px_l["is_zt"][t, m])
                    if not (zt_d and age < pos["hb"] + 3):
                        win = px_l["ac_ff"][max(0, t - 4) : t + 1, m]
                        fin = np.isfinite(win) & (win > 0)
                        m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                        if (not zt_d and age >= 4 and pos["pk"] >= 0.20 and cr < pos["pk"] - 0.09 and cur_ac < m5 * 0.998) or (age >= pos["hb"]):
                            pos["pending"] = True
                else:
                    # W1C filler: unconditional yield if L5.1 fires evening signal on t, else natural D3/D5 close exit
                    if t in l51_ev_days:
                        pos["pending"] = True
                        pos["yielded"] = True
                    elif (t - pos["ent_t"]) >= pos["hb"]:
                        if px_w1c["ht"][t, m] and (not px_w1c["is_dt"][t, m]) and np.isfinite(px_w1c["ac_ff"][t, m]) and px_w1c["ac_ff"][t, m] > 0:
                            proc = end_eq * (1.0 - cs)
                            trades.append({
                                "src": "W1C", "entry_date": str(dates[pos["ent_t"]]),
                                "exit_date": ds_t, "ret": proc / pos["cb"] - 1.0, "yielded": False,
                            })
                            cash = proc
                            pos = None
                            last_ex = t
                            end_eq = cash
                        else:
                            pos["pending"] = True
        else:
            end_eq = cash
        dr[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    tr_df = pd.DataFrame(trades)
    d_sub, c_sub = dates[i0 : i1_cut + 1], px_l["c300_c"][i0 : i1_cut + 1]
    out = {}
    for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                        ("OOS26", "2026-01-01", end_date), ("FULL", "2021-01-04", end_date)]:
        out[wnm] = ev.slice_metrics(d_sub, dr, hf, c_sub, tr_df, lo, hi, excl_924=True)
    out["n_l51"] = int((tr_df["src"] == "L51").sum()) if not tr_df.empty else 0
    out["n_w1c"] = int((tr_df["src"] == "W1C").sum()) if not tr_df.empty else 0
    out["n_w1c_yielded"] = int(((tr_df["src"] == "W1C") & tr_df["yielded"]).sum()) if not tr_df.empty else 0
    return out


def compute_l51_overlap_and_2slot(
    l51: dict[str, Any], df_w1c: pd.DataFrame, sp_w1c: dict[str, Any], px_w1c: dict[str, Any],
    end_date: str = "2026-12-02",
) -> dict[str, Any]:
    """Compute exact day/trade overlap, daily return correlation vs L5.1 & L5.1 SG, and 2-Slot pairing."""
    df_l, px_l = l51["df"], l51["px"]
    dates = px_l["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0 = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i1_w = int(np.searchsorted(px_w1c["dates"], end_date, side="right")) - 1
    assert np.array_equal(dates[: i1_cut + 1], px_w1c["dates"][: i1_w + 1])

    # L5.1 total & L5.1 SG branch EW daily returns and trade sets
    def _l51_ew_series(mask_sub: np.ndarray | None) -> tuple[np.ndarray, set[str], set[tuple[str, str]], set[tuple[str, str]]]:
        sc_u = l51["sc"] if mask_sub is None else np.where(mask_sub, l51["sc"], -1e9)
        t1, pool, sig_ti, _, _, hd, jj = ref._pick_and_sort_pool(
            df_l, sc_u, l51["hd"], None, None, -2.0, 4.5, 95.0, l51["tr"], l51["tie"], l51["veto"], i1_cut,
        )
        cb, cs = ev.calc_fee_rates(30.0)
        dr_l = [[] for _ in range(i1_cut + 1)]
        top1_pairs: set[tuple[str, str]] = set()
        pool_pairs: set[tuple[str, str]] = set()
        days_s: set[str] = set()
        for et in sorted(pool):
            ds_e = str(dates[et])
            if ev.CUTOFF_924_LO <= ds_e <= ev.CUTOFF_924_HI:
                continue
            for r in pool[et]:
                pool_pairs.add((ds_e, str(df_l["code6"].iat[r])))
            if et not in t1:
                continue
            r0 = t1[et]
            days_s.add(ds_e)
            top1_pairs.add((ds_e, str(df_l["code6"].iat[r0])))
            m = int(jj[r0])
            _, d_r, _ = ref._trace_trade_px(px_l, m, et, i1_cut, int(hd[r0]), float(px_l["ao"][et, m]), cb, cs)
            for s_i, rv in enumerate(d_r):
                if et + s_i <= i1_cut:
                    dr_l[et + s_i].append(float(rv))
        vec = np.array([float(np.mean(x)) if x else 0.0 for x in dr_l], dtype=np.float64)
        return vec, days_s, top1_pairs, pool_pairs

    dr_l51, d_l51, t1_l51, all_l51 = _l51_ew_series(None)
    dr_sg, d_sg, t1_sg, all_sg = _l51_ew_series(l51["br"] == "SG")

    # W1_C EW series
    pool_w = ev.build_pool_by_ent(df_w1c, sp_w1c["mask"], sp_w1c["sc"], sp_w1c["tie"], i1_w)
    dr_w, _, tr_w = ev.eval_ew_pool(px_w1c, df_w1c, pool_w, sp_w1c["exit"], -0.01, 30.0, i1_w, max_per_day=1, excl_924=True)
    d_w = set(tr_w["entry_date"].astype(str)) if not tr_w.empty else set()
    t1_w = set(zip(tr_w["entry_date"].astype(str), tr_w["code6"].astype(str))) if not tr_w.empty else set()
    all_w = {(str(dates[et]), str(df_w1c["code6"].iat[r])) for et, rids in pool_w.items()
             if not (ev.CUTOFF_924_LO <= str(dates[et]) <= ev.CUTOFF_924_HI) for r in rids}

    d_sub = dates[i0 : i1_cut + 1]
    ex924 = ~((d_sub >= ev.CUTOFF_924_LO) & (d_sub <= ev.CUTOFF_924_HI))
    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        x, y = a[i0 : i1_cut + 1][ex924], b[i0 : i1_cut + 1][ex924]
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return 0.0
        return round(float(np.corrcoef(x, y)[0, 1]), 4)

    # 2-Slot pairing (Slot 1 = L5.1, Slot 2 = W1_C, 50/50 capital)
    _, pool_l, sig_ti_l, _, _, hd_l, jj_l = ref._pick_and_sort_pool(
        df_l, l51["sc"], l51["hd"], None, None, -2.0, 4.5, 95.0, l51["tr"], l51["tie"], l51["veto"], i1_cut,
    )
    jj_w = df_w1c["j"].to_numpy(np.int32)
    sig_ti_w = df_w1c["sig_ti"].to_numpy(np.int32)
    s2_res: dict[str, Any] = {}
    for bps in (30.0, 80.0, 120.0):
        cb, cs = ev.calc_fee_rates(bps)
        T_w = i1_cut - i0 + 1
        s_dr = np.zeros((2, T_w), dtype=np.float64)
        s_act = np.zeros((2, T_w), dtype=bool)
        busy, held_c6 = [-1, -1], ["", ""]
        trs = []
        for t in range(i0, i1_cut):
            ds_t = str(dates[t])
            if ev.CUTOFF_924_LO <= ds_t <= ev.CUTOFF_924_HI:
                continue
            # Slot 0 = L5.1
            if t > busy[0] and t in pool_l:
                ch = next((int(r) for r in pool_l[t] if int(sig_ti_l[r]) >= i0 and str(df_l["code6"].iat[r]) != (held_c6[1] if busy[1] >= t else "")), -1)
                if ch >= 0:
                    m = int(jj_l[ch])
                    ex_t, dr_t, nr = ref._trace_trade_px(px_l, m, t, i1_cut, int(hd_l[ch]), float(px_l["ao"][t, m]), cb, cs)
                    dur = min(len(dr_t), i1_cut - t + 1)
                    s_dr[0, t - i0 : t - i0 + dur] = dr_t[:dur]
                    s_act[0, t - i0 : t - i0 + dur] = True
                    busy[0], held_c6[0] = int(ex_t), str(df_l["code6"].iat[ch])
                    trs.append({"entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(nr)})
            # Slot 1 = W1_C
            if t > busy[1] and t in pool_w:
                ch = next((int(r) for r in pool_w[t] if int(sig_ti_w[r]) >= i0 and str(df_w1c["code6"].iat[r]) != (held_c6[0] if busy[0] >= t else "")), -1)
                if ch >= 0:
                    m = int(jj_w[ch])
                    ex_t, dr_t, nr, _ = ev.trace_swing_trade(px_w1c, m, t, i1_cut, sp_w1c["exit"], -0.01, cb, cs)
                    dur = min(len(dr_t), i1_cut - t + 1)
                    s_dr[1, t - i0 : t - i0 + dur] = dr_t[:dur]
                    s_act[1, t - i0 : t - i0 + dur] = True
                    busy[1], held_c6[1] = int(ex_t), str(df_w1c["code6"].iat[ch])
                    trs.append({"entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(nr)})
        p_dr = np.mean(s_dr, axis=0)
        p_hf = np.any(s_act, axis=0).astype(np.float64)
        t_df = pd.DataFrame(trs)
        c_sub = px_l["c300_c"][i0 : i1_cut + 1]
        s2_res[f"{int(bps)}bps"] = {
            wnm: ev.slice_metrics(d_sub, p_dr, p_hf, c_sub, t_df, lo, hi, excl_924=True)
            for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                                ("OOS26", "2026-01-01", end_date), ("FULL", "2021-01-04", end_date)]
        }

    return {
        "nDays_L51": len(d_l51), "nDays_L51_SG": len(d_sg), "nDays_W1C": len(d_w),
        "Day_Overlap_L51": len(d_l51 & d_w), "Day_Overlap_SG": len(d_sg & d_w),
        "Top1_Trade_Overlap_L51": len(t1_l51 & t1_w), "Top1_Trade_Overlap_SG": len(t1_sg & t1_w),
        "AllPool_Trade_Overlap_L51": len(all_l51 & all_w), "AllPool_Trade_Overlap_SG": len(all_sg & all_w),
        "Corr_EW_L51": _corr(dr_w, dr_l51), "Corr_EW_L51_SG": _corr(dr_w, dr_sg),
        "2Slot_L51_plus_W1C": s2_res,
    }
