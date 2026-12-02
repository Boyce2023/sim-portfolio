#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_adapter_sim_core.py
Strictly causal, zero-financial, zero external web API single-slot simulation core
supporting pluggable V23.0 (282 trades) and V22.0 (277 trades) short-term ledgers,
C-tier zero-miss and All-Empty T+1 modes, 30-150 bps QMT friction, and D15 evaluation.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import math
import resource
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
assert "akshare" not in sys.modules, "FORBIDDEN data lib"

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
CACHE_DIR = OUT_DIR / "cache_v23_baseline"
NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
TRD_DAYS_YEAR = 242.0


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def calc_top2_dd(dr: np.ndarray) -> tuple[float, float]:
    if len(dr) == 0:
        return 0.0, 0.0
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    dd = (pk - cv) / pk
    episodes = []
    i = 0
    while i < len(dd):
        if dd[i] > 1e-12:
            j = i
            while j < len(dd) and dd[j] > 1e-12:
                j += 1
            episodes.append(float(np.max(dd[i:j]) * 100.0))
            i = j
        else:
            i += 1
    episodes.sort(reverse=True)
    return round(episodes[0], 2) if episodes else 0.0, round(episodes[1], 2) if len(episodes) > 1 else 0.0


def load_adapter_env(short_ver: str = "V23", cutoff_str: str | None = None, load_extra_prices: bool = True) -> dict:
    """Load calendar-aligned NF price/tradability matrices + V23/V22 ledger & empty masks."""
    nf_dir = NF_TRUNC if (cutoff_str is not None and cutoff_str <= "2024-12-31") else NF_FULL
    meta = json.loads((CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    bench_df = pd.read_parquet(CACHE_DIR / "cal_benchmarks.parquet")
    bench_df["date"] = bench_df["date"].astype(str).str[:10]
    if cutoff_str is not None:
        bench_df = bench_df[bench_df["date"] <= cutoff_str].reset_index(drop=True)
    cal = bench_df["date"].tolist()
    T = len(cal)
    cal_arr = np.array(cal, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal)}

    # Align NF arrays strictly onto `cal`
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_idx = np.array([nf_d2i[d] for d in cal], dtype=np.int32)
    tickers = np.load(nf_dir / "tickers.npy").astype(str)
    codes = np.array([str(c).zfill(6) for c in np.load(nf_dir / "codes.npy")], dtype=str)
    bt = np.load(nf_dir / "board_type.npy").astype(np.int8)
    non_bj = ~((bt == 2) | (bt == 3) | np.char.endswith(tickers, ".BJ")
               | np.char.startswith(codes, "8") | np.char.startswith(codes, "4") | np.char.startswith(codes, "920"))

    _sl = lambda nm, dt: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_idx], dtype=dt)
    ht = _sl("has_trade", bool)
    trad = _sl("tradable_T", bool)
    is_st = _sl("is_st", bool)
    buy_d = _sl("buyable_day", bool)
    ao = _sl("adj_open", np.float32)
    ac = _sl("adj_close", np.float32)
    pac = _sl("prev_adj_close", np.float32)
    ah = _sl("adj_high", np.float32)
    al = _sl("adj_low", np.float32)
    ac_ff = pd.DataFrame(np.where(ht & np.isfinite(ac) & (ac > 0), ac, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)

    # Dynamic sellable_open (matching _core_sim & *ST limit fix)
    lim = np.full((T, len(tickers)), 0.10, dtype=np.float32)
    lim[:, (bt == 1) | (bt == 2)] = 0.20
    lim[:, bt == 3] = 0.30
    lim[is_st & (bt != 1) & (bt != 2)] = 0.05
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    one_dt = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret <= (-lim + 0.0025))
    sell_d = ht & trad & (~one_dt) & (op_ret > (-lim + 0.0025)) & np.isfinite(ao) & (ao > 0)
    del one_dt, lim

    # Short-term trade ledger
    tr_fn = "v23_trades.parquet" if short_ver == "V23" else "v22_trades.parquet"
    tr_df = pd.read_parquet(CACHE_DIR / tr_fn)
    if cutoff_str is not None:
        tr_df = tr_df[tr_df["buy_date"] <= cutoff_str].copy().reset_index(drop=True)

    st_by_buy: dict[int, list[dict]] = {}
    st_busy = np.zeros(T, dtype=bool)
    st_buy925 = np.zeros(T, dtype=bool)
    st_trades = []
    for r in tr_df.itertuples(index=False):
        bi = int(r.bi)
        ei = min(int(r.ei), T - 1)
        segs = json.loads(r.segs_json)
        seg_map = {int(i): float(m) for i, m in segs if int(i) < T}
        # Recompute truncated net_ret cleanly if truncated
        tr_net = float(np.prod(list(seg_map.values())) - 1.0) if (cutoff_str is not None and int(r.ei) >= T) else float(r.net_ret)
        rec = {
            "tid": int(r.tid), "strategy": str(r.strategy), "tier": str(r.tier),
            "code6": str(r.code6), "name": str(r.name),
            "buy_date": str(r.buy_date), "exit_date": cal[ei],
            "bi": bi, "ei": ei, "buy_hhmm": float(r.buy_hhmm), "exit_hhmm": float(r.exit_hhmm),
            "net_ret": tr_net, "seg_map": seg_map,
        }
        st_trades.append(rec)
        st_by_buy.setdefault(bi, []).append(rec)
        st_busy[bi : ei + 1] = True
        if float(r.buy_hhmm) <= 930.0:
            st_buy925[bi] = True

    intra_set = set(meta["intra_pot_dates"])
    waits_set = set(meta["v23_waits_dates"] if short_ver == "V23" else meta["v22_waits_dates"])
    intra_pot = np.array([d in intra_set for d in cal], dtype=bool)
    untrig_waits = np.array([d in waits_set for d in cal], dtype=bool)

    c_strict_mask = (~st_busy) & (~intra_pot) & (~untrig_waits)
    c_wide_mask = (~st_busy) & (~intra_pot)
    all_empty_mask = ~st_busy

    dr_fn = "dr_v23.npy" if short_ver == "V23" else "dr_v22.npy"
    dr_base = np.load(CACHE_DIR / dr_fn)[:T].copy()

    return {
        "short_ver": short_ver, "cutoff_str": cutoff_str, "nf_dir": nf_dir,
        "cal": cal, "cal_arr": cal_arr, "T": T, "d2i": d2i,
        "csi300_ret": bench_df["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64),
        "csi1000_ret": bench_df["csi1000_cc_ret"].fillna(0.0).to_numpy(np.float64),
        "tickers": tickers, "codes": codes, "non_bj": non_bj,
        "t2j": {str(t): j for j, t in enumerate(tickers)},
        "c2j": {str(c): j for j, c in enumerate(codes)},
        "ht": ht, "trad": trad, "is_st": is_st, "buy_d": buy_d, "sell_d": sell_d,
        "ao": ao, "ac": ac, "ac_ff": ac_ff, "pac": pac, "ah": ah, "al": al, "op_ret": op_ret,
        "st_trades": st_trades, "st_by_buy": st_by_buy, "st_busy": st_busy, "st_buy925": st_buy925,
        "intra_pot": intra_pot, "untrig_waits": untrig_waits,
        "c_strict_mask": c_strict_mask, "c_wide_mask": c_wide_mask, "all_empty_mask": all_empty_mask,
        "dr_base": dr_base, "n_base_trades": len(st_trades),
    }


def simulate_short_slot_overlay(
    env: dict,
    picks_by_t: dict[int, list[dict]],
    entry_mode: str = "C_STRICT",
    preempt_policy: str = "EXACT_TRIGGER",
    rt_bps: int = 30,
    switch_extra_bps: int = 0,
    max_hold_days: int | None = None,
    tp_pct: float | None = None,
    sl_pct: float | None = None,
    cooldown_days: int = 1,
    active_exit_fn: Callable | None = None,
    enable_short_term: bool = True,
) -> dict:
    """
    Strictly causal 100% single-slot simulator combining short-term (V23/V22) and adapter picks.
    picks_by_t[t] = sorted list of candidate dicts for entry at day t 09:25 open:
      {'j': int, 'code': str, 'name': str, 'strat': str, 'score': float, ...}
    """
    T = env["T"]
    cal = env["cal"]
    ht, sell_d, buy_d = env["ht"], env["sell_d"], env["buy_d"]
    ao, ac_ff, ah, al = env["ao"], env["ac_ff"], env["ah"], env["al"]
    st_by_buy = env["st_by_buy"] if enable_short_term else {}

    if entry_mode == "C_STRICT":
        elig_mask = env["c_strict_mask"]
    elif entry_mode == "C_WIDE":
        elig_mask = env["c_wide_mask"]
    elif entry_mode == "ALL_EMPTY_T1":
        elig_mask = env["all_empty_mask"]
    else:
        raise ValueError(f"Unknown entry_mode: {entry_mode}")

    c_buy = 0.00125 if rt_bps == 30 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if rt_bps == 30 else (rt_bps / 20000.0 + 0.00025)
    c_sw_extra = switch_extra_bps / 10000.0

    cash = 1.0
    st_pos = None
    st_eq = 0.0
    ad_pos = None
    last_ad_exit = -99

    daily_ret = np.zeros(T, dtype=np.float64)
    ad_trades: list[dict] = []
    st_taken = 0
    st_missed: list[dict] = []
    n_limitdown_locks = 0
    ad_held_days = 0
    st_held_days = 0

    def _rec_ad(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        ad_trades.append({
            "strat": p["strat"], "slice_tag": p.get("slice_tag", ""),
            "code": p["code"], "name": p["name"], "j": p["j"],
            "entry_date": cal[p["ent_t"]], "exit_date": cal[ex_t],
            "ent_t": int(p["ent_t"]), "ex_t": int(ex_t),
            "hold_days": int(ex_t - p["ent_t"]),
            "score": float(p.get("score", 0.0)), "day_offset": int(p.get("day_offset", 0)),
            "entry_px": float(p["px_in"]), "exit_px": float(ex_px),
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": round(float(p["mae_low"]) * 100.0, 2),
            "exit_reason": rsn,
        })

    def _enter_st(tr: dict, t: int, cap: float) -> tuple[dict | None, float, float, bool]:
        nonlocal st_taken
        m_val = tr["seg_map"].get(t, 1.0)
        eq_now = cap * m_val
        if t == tr["ei"]:
            st_taken += 1
            return None, eq_now, 0.0, True
        return tr, 0.0, eq_now, False

    for t in range(T):
        if st_pos is not None:
            prev_eq = st_eq
        elif ad_pos is not None:
            prev_eq = ad_pos["sh"] * ad_pos["last_ac"]
        else:
            prev_eq = cash

        st_exited_today = False
        ad_exited_today = False

        # 1) Active overnight short-term position step & exit
        if st_pos is not None:
            st_held_days += 1
            st_eq *= st_pos["seg_map"].get(t, 1.0)
            if t == st_pos["ei"]:
                prev_eh = st_pos["exit_hhmm"]
                prev_st = st_pos["strategy"]
                cash = st_eq
                st_eq = 0.0
                st_pos = None
                st_exited_today = True
                st_taken += 1
                # Same-day short-term exit -> reentry (> prev_eh normally, >= prev_eh for jiushi preemption)
                cands_re = [r for r in st_by_buy.get(t, []) if (r["buy_hhmm"] >= prev_eh if prev_st == "jiushi" else r["buy_hhmm"] > prev_eh)]
                if cands_re:
                    st_pos, cash, st_eq, closed_same = _enter_st(cands_re[0], t, cash)
                    st_exited_today = closed_same

        tr_list = st_by_buy.get(t, []) if (enable_short_term and st_pos is None and not st_exited_today) else []
        tr_today = tr_list[0] if tr_list else None

        # 2) Active overnight adapter position: preemption or natural/max-hold exit at 09:25/09:30
        if ad_pos is not None:
            j = ad_pos["j"]
            held_d = t - ad_pos["ent_t"]
            want_preempt = tr_today is not None
            if preempt_policy == "STRICT_CAUSAL_0930" and (env["intra_pot"][t] or env["untrig_waits"][t]):
                want_preempt = True
            want_nat = bool(ad_pos["pending_exit"]) or (max_hold_days is not None and held_d >= max_hold_days)

            if want_preempt or want_nat:
                can_sell = bool(ht[t, j] and sell_d[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0)
                if can_sell:
                    ex_px = float(ao[t, j])
                    eff_sell = c_sell + (c_sw_extra if want_preempt else 0.0)
                    proc = ad_pos["sh"] * ex_px * (1.0 - eff_sell)
                    rsn = "PREEMPT_SHORT_0930" if want_preempt else (ad_pos["pending_reason"] or f"MAX_HOLD_{max_hold_days}D")
                    _rec_ad(ad_pos, t, ex_px, proc, rsn)
                    cash = proc
                    ad_pos = None
                    ad_exited_today = True
                    last_ad_exit = t
                else:
                    if want_preempt:
                        n_limitdown_locks += 1
                        ad_pos["pending_exit"] = True
                        ad_pos["pending_reason"] = "PREEMPT_LIMITDOWN_DEFER"
                    else:
                        ad_pos["pending_exit"] = True

        # 3a) Short-term 09:25 auction buys (before adapter 09:25 entry)
        st_handled = False
        if tr_today is not None and tr_today["buy_hhmm"] <= 930.0:
            st_handled = True
            if ad_pos is None:
                st_pos, cash, st_eq, closed_same = _enter_st(tr_today, t, cash)
                if closed_same:
                    st_exited_today = True
                if st_pos is not None or closed_same:
                    st_held_days += 1
            else:
                st_missed.append({**tr_today, "miss_reason": "ADAPTER_UNSELLABLE_LOCK"})

        # 3b) 09:25 Adapter entry on eligible empty day
        if (
            ad_pos is None and st_pos is None and (not st_exited_today) and (not st_handled)
            and (t - last_ad_exit >= cooldown_days)
            and elig_mask[t]
            and t < T - 1
        ):
            cands = picks_by_t.get(t, [])
            for c in cands:
                jc = int(c["j"])
                if bool(ht[t, jc] and buy_d[t, jc] and np.isfinite(ao[t, jc]) and ao[t, jc] > 0):
                    px_in = float(ao[t, jc])
                    sh = (cash / (1.0 + c_buy)) / px_in
                    ad_pos = {
                        "j": jc, "code": str(c["code"]), "name": str(c.get("name", "")),
                        "strat": str(c.get("strat", "ADAPT")), "slice_tag": str(c.get("slice_tag", "")),
                        "score": float(c.get("score", 0.0)), "day_offset": int(c.get("day_offset", 0)),
                        "ent_t": t, "px_in": px_in, "cb": cash, "sh": sh,
                        "last_ac": px_in, "peak_h": 0.0, "mae_low": 0.0,
                        "pending_exit": False, "pending_reason": "",
                    }
                    cash = 0.0
                    break

        # 3c) Short-term 09:35+ intraday buys (after adapter 09:25 entry -> exposes T+1 lock in ALL_EMPTY_T1!)
        if tr_today is not None and not st_handled:
            if ad_pos is None:
                st_pos, cash, st_eq, closed_same = _enter_st(tr_today, t, cash)
                if closed_same:
                    st_exited_today = True
                if st_pos is not None or closed_same:
                    st_held_days += 1
            else:
                rsn_m = "T1_LOCK_SAME_DAY_0935" if ad_pos["ent_t"] == t else "ADAPTER_UNSELLABLE_LOCK"
                st_missed.append({**tr_today, "miss_reason": rsn_m})
                ad_pos["pending_exit"] = True
                ad_pos["pending_reason"] = f"DEFER_{rsn_m}"

        # 4) EOD MTM & active exit triggers for tomorrow open
        if st_pos is not None:
            end_eq = st_eq
        elif ad_pos is not None:
            ad_held_days += 1
            j = ad_pos["j"]
            ht_t = bool(ht[t, j])
            cur_ac = float(ac_ff[t, j]) if (ht_t and np.isfinite(ac_ff[t, j]) and ac_ff[t, j] > 0) else ad_pos["last_ac"]
            cur_ah = float(ah[t, j]) if (ht_t and np.isfinite(ah[t, j]) and ah[t, j] > 0) else cur_ac
            cur_al = float(al[t, j]) if (ht_t and np.isfinite(al[t, j]) and al[t, j] > 0) else cur_ac
            ad_pos["last_ac"] = cur_ac
            ad_pos["peak_h"] = max(ad_pos["peak_h"], cur_ah / ad_pos["px_in"] - 1.0)
            ad_pos["mae_low"] = min(ad_pos["mae_low"], cur_al / ad_pos["px_in"] - 1.0)
            end_eq = ad_pos["sh"] * cur_ac
            if not ad_pos["pending_exit"]:
                if tp_pct is not None and (cur_ac / ad_pos["px_in"] - 1.0) >= tp_pct:
                    ad_pos["pending_exit"] = True
                    ad_pos["pending_reason"] = f"TP_{int(round(tp_pct * 100))}PCT"
                elif sl_pct is not None and (cur_ac / ad_pos["px_in"] - 1.0) <= sl_pct:
                    ad_pos["pending_exit"] = True
                    ad_pos["pending_reason"] = f"SL_{int(round(abs(sl_pct) * 100))}PCT"
                elif active_exit_fn is not None:
                    rs = active_exit_fn(t, ad_pos, env)
                    if rs:
                        ad_pos["pending_exit"] = True
                        ad_pos["pending_reason"] = str(rs)
        else:
            end_eq = cash

        daily_ret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    # Mark open adapter position at final EOD for ledger completeness
    if ad_pos is not None:
        proc = ad_pos["sh"] * ad_pos["last_ac"] * (1.0 - c_sell)
        _rec_ad(ad_pos, T - 1, ad_pos["last_ac"], proc, "HOLDING_OPEN_EOD")

    return {
        "daily_ret": daily_ret,
        "ad_trades": pd.DataFrame(ad_trades),
        "st_taken": int(st_taken),
        "st_missed": st_missed,
        "n_missed_short": int(len(st_missed)),
        "n_limitdown_locks": int(n_limitdown_locks),
        "ad_held_days": int(ad_held_days),
        "st_held_days": int(st_held_days),
        "empty_days_rem": int(T - ad_held_days - st_held_days),
    }


def eval_adapter_metrics(env: dict, sim_res: dict, label: str = "") -> dict:
    """Compute D15 windows (IS 2021-2024, OOS 2025-2026, V22 splits, FULL_5Y, ExTop3, MDD, Calmar)."""
    cal_arr = env["cal_arr"]
    dr = sim_res["daily_ret"]
    dr_b = env["dr_base"]
    c300 = env["csi300_ret"]
    c1k = env["csi1000_ret"]
    tdf = sim_res["ad_trades"]

    wins = [
        ("FULL_5Y", str(cal_arr[0]), str(cal_arr[-1])),
        ("IS_21_24", str(cal_arr[0]), "2024-12-31"),
        ("OOS_25_26", "2025-01-01", str(cal_arr[-1])),
        ("V22_IS_21_24H1", str(cal_arr[0]), "2024-06-30"),
        ("V22_OOS_24H2_26", "2024-07-01", str(cal_arr[-1])),
        ("Y2022", "2022-01-01", "2022-12-31"),
        ("Y2023", "2023-01-01", "2023-12-31"),
        ("Y2024", "2024-01-01", "2024-12-31"),
        ("Y2025", "2025-01-01", "2025-12-31"),
        ("Y2026", "2026-01-01", str(cal_arr[-1])),
    ]
    out_w = {}
    for wname, lo, hi in wins:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        tw = int(m.sum())
        if tw == 0:
            continue
        ds = dr[m]
        db = dr_b[m]
        nav = float(np.prod(1.0 + ds))
        bnav = float(np.prod(1.0 + db))
        mdd, mdd2 = calc_top2_dd(ds)
        bmdd, _ = calc_top2_dd(db)
        cagr = (nav ** (TRD_DAYS_YEAR / tw) - 1.0) * 100.0 if nav > 0 else -100.0
        calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
        c3_pct = (float(np.prod(1.0 + c300[m])) - 1.0) * 100.0
        c1_pct = (float(np.prod(1.0 + c1k[m])) - 1.0) * 100.0
        cum_pct = (nav - 1.0) * 100.0

        # Adapter trade stats in window (by entry_date)
        if not tdf.empty:
            sub_t = tdf[(tdf["entry_date"] >= lo) & (tdf["entry_date"] <= hi)]
        else:
            sub_t = tdf
        n_ad = int(len(sub_t))
        if n_ad > 0:
            r_arr = sub_t["ret"].to_numpy(np.float64)
            ad_mult = float(np.prod(1.0 + r_arr))
            r_sorted = np.sort(r_arr)
            ex3_arr = r_sorted[:-3] if n_ad > 3 else np.array([], dtype=np.float64)
            ad_ex3_mult = float(np.prod(1.0 + ex3_arr)) if len(ex3_arr) else 1.0
            ad_wr = round(float((r_arr > 0).mean() * 100.0), 1)
            ad_mean = round(float(r_arr.mean() * 100.0), 2)
            ad_med = round(float(np.median(r_arr) * 100.0), 2)
            ad_hold = round(float(sub_t["hold_days"].mean()), 2)
            # Portfolio ratio excluding top 3 adapter trades
            top3_mult = float(np.prod(1.0 + np.maximum(r_sorted[-min(3, n_ad):], 0.0)))
            ratio_ex3 = (nav / max(bnav, 1e-12)) / max(top3_mult, 1e-12)
        else:
            ad_mult, ad_ex3_mult, ad_wr, ad_mean, ad_med, ad_hold = 1.0, 1.0, 0.0, 0.0, 0.0, 0.0
            ratio_ex3 = nav / max(bnav, 1e-12)

        out_w[wname] = {
            "n_days": tw,
            "nav": round(nav, 4), "base_nav": round(bnav, 4),
            "ratio_vs_base": round(nav / max(bnav, 1e-12), 4),
            "ratio_ex_top3": round(ratio_ex3, 4),
            "mdd_pct": mdd, "base_mdd_pct": bmdd, "delta_mdd_pp": round(mdd - bmdd, 2),
            "calmar": round(calmar, 2),
            "excess_csi300_pp": round(cum_pct - c3_pct, 2),
            "excess_csi1000_pp": round(cum_pct - c1_pct, 2),
            "n_ad": n_ad, "ad_wr_pct": ad_wr, "ad_mean_pct": ad_mean, "ad_med_pct": ad_med,
            "ad_mult": round(ad_mult, 4), "ad_ex3_mult": round(ad_ex3_mult, 4),
            "ad_avg_hold": ad_hold,
        }

    base_empty = int((~env["st_busy"]).sum())
    rem_empty = sim_res["empty_days_rem"]
    filled = max(0, base_empty - rem_empty)
    return {
        "label": label,
        "st_taken": sim_res["st_taken"],
        "n_missed_short": sim_res["n_missed_short"],
        "n_limitdown_locks": sim_res["n_limitdown_locks"],
        "base_empty_days": base_empty,
        "ad_held_days": sim_res["ad_held_days"],
        "empty_days_rem": rem_empty,
        "empty_filled_pct": round(filled / max(base_empty, 1) * 100.0, 1),
        "windows": out_w,
    }
