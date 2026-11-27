"""RD053 Step 3 helper library: causal MTM rebuilder, daily close lookup, dual-slot sim & D15 metrics."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

P3_V22 = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
P5_V22 = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_grand_convergence_20261126/p5_v22_collision_priority_audit"
V22_AUD = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_v20_harvest_audit_20261127"
R49_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd049_traffic_light_granular_20261126"
PRICE_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cn_hk_price_db")

for _p in [V22_AUD, P3_V22, P5_V22, R49_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _audit_utils as au  # noqa: E402
import _p5_engine as p5  # noqa: E402
import _rd049_common as r49  # noqa: E402
import _v22_engine as v22  # noqa: E402


def load_daily_close_adj_for_tickers(tickers_6: set[str], min_date: str = "2021-10-01") -> tuple[dict[tuple[str, str], tuple[float, float, float, bool]], list[str]]:
    """Stream daily price DBs for only needed tickers -> ((c6, date) -> (open, close, adj, is_dt_cls), all_cal_dates)."""
    lut: dict[tuple[str, str], tuple[float, float, float, bool]] = {}
    all_dates: set[str] = set()
    t_set = {str(x).zfill(6) for x in tickers_6}
    cols = ["date", "ticker", "open", "high", "low", "close", "qfq_factor"]
    for fn in ["a_daily.parquet", "a_delisted_daily.parquet"]:
        p = PRICE_DIR / fn
        if not p.exists():
            continue
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=80_000, columns=cols):
            df = batch.to_pandas()
            df["dt"] = df["date"].astype(str).str[:10]
            df = df[df["dt"] >= min_date]
            if df.empty:
                continue
            if fn == "a_daily.parquet":
                all_dates.update(df["dt"].unique())
            df["c6"] = df["ticker"].astype(str).str.extract(r"(\d{6})")[0]
            df = df[df["c6"].isin(t_set)]
            if df.empty:
                continue
            for r in df.itertuples(index=False):
                lut[(r.c6, r.dt)] = (
                    float(r.open),
                    float(r.close),
                    float(r.qfq_factor) if pd.notna(r.qfq_factor) else 1.0,
                    False,
                )
    by_c6: dict[str, list[str]] = {}
    for c6, dt in lut:
        by_c6.setdefault(c6, []).append(dt)
    for c6, dts in by_c6.items():
        dts.sort()
        for i in range(1, len(dts)):
            d0, d1 = dts[i - 1], dts[i]
            _, c0, a0, _ = lut[(c6, d0)]
            o1, c1, a1, _ = lut[(c6, d1)]
            pc1 = c0 * (a0 / a1) if a1 > 0 else c0
            lim_pct = 0.20 if (c6.startswith("30") or c6.startswith("68")) else 0.10
            ld_px = np.floor(pc1 * (1.0 - lim_pct) * 100.0 + 0.5) / 100.0
            is_dt = bool(c1 <= ld_px + 1e-4)
            lut[(c6, d1)] = (o1, c1, a1, is_dt)
    return lut, sorted(d for d in all_dates if "2021-11-16" <= d <= "2026-11-16")


def build_mtm_tuples_exact(
    c6: str,
    buy_date: str,
    exit_date: str,
    buy_px_adj: float,
    new_net_ret_f: float,
    cal_5y: list[str],
    idx_5y: dict[str, int],
    idx_wf: dict[str, int],
    px_lut: dict[tuple[str, str], tuple[float, float, float, bool]],
    hd_px_map: dict[tuple[str, str], float],
) -> tuple[tuple[tuple[int, float], ...], tuple[tuple[int, float], ...], list[list]]:
    """Build exact daily (idx, mult) tuples from buy_date to exit_date matching 1 + new_net_ret_f."""
    bi = idx_5y.get(buy_date)
    ei = idx_5y.get(exit_date)
    if bi is None or ei is None or ei <= bi or buy_px_adj <= 0:
        return (), (), []

    # Collect trading dates where stock has close price from buy_date..exit_date
    span_dates = cal_5y[bi : ei + 1]
    hold_pairs: list[tuple[str, float]] = []
    prev_adj_c = buy_px_adj
    prod_mid = 1.0

    for j, d in enumerate(span_dates):
        if j == len(span_dates) - 1:
            # Final exit day absorbs all exit fee + slippage so product is exact
            mult = (1.0 + float(new_net_ret_f)) / prod_mid if prod_mid > 0 else (1.0 + float(new_net_ret_f))
            hold_pairs.append((d, float(mult)))
        else:
            adj_c = hd_px_map.get((c6, d))
            if adj_c is None:
                rec = px_lut.get((c6, d))
                if rec is not None:
                    adj_c = rec[1] * rec[2]
            if adj_c is not None and adj_c > 0 and prev_adj_c > 0:
                mult = float(adj_c / prev_adj_c)
                prev_adj_c = float(adj_c)
            else:
                mult = 1.0  # suspended day
            prod_mid *= mult
            hold_pairs.append((d, float(mult)))

    mtm_5y = tuple((idx_5y[d], m) for d, m in hold_pairs if d in idx_5y)
    mtm_wf = tuple((idx_wf[d], m) for d, m in hold_pairs if d in idx_wf)
    pairs_json = [[d, round(m, 10)] for d, m in hold_pairs]
    return mtm_5y, mtm_wf, pairs_json


def compute_locked_buy_metrics(
    base_trades: pd.DataFrame,
    overrides: dict[str, dict],
    cal_5y: list[str],
    cal_wf: list[str],
    bench_5y: pd.DataFrame,
    slip_bps: float = 0.0,
) -> dict:
    """Table A: Freeze exact baseline buy list, swap modified exits & recompute locked NAV/MTM/perm."""
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    T = len(cal_5y)
    day_mult = np.ones(T, dtype=float)
    new_rets = []
    base_rets = base_trades["net_ret"].to_numpy(float)
    n_mod = 0

    for r in base_trades.itertuples(index=False):
        k = f"{r.strategy}|{r.buy_date}|{str(r.code).zfill(6)}"
        ov = overrides.get(k)
        if ov is not None:
            n_mod += 1
            ret_f = (1.0 + float(ov["new_net_ret_030"])) * (1.0 - slip_bps / 10000.0) - 1.0
            segs = ov["mtm_5y_030"]
            if segs and slip_bps > 0:
                segs = list(segs)
                last_i, last_m = segs[-1]
                segs[-1] = (last_i, float(last_m) * (1.0 - slip_bps / 10000.0))
                segs = tuple(segs)
        else:
            ret_f = float(r.net_ret)
            segs = r.mtm_use
        new_rets.append(ret_f)
        if segs:
            for ti, mult in segs:
                if 0 <= int(ti) < T:
                    day_mult[int(ti)] *= float(mult)

    new_rets_arr = np.asarray(new_rets, dtype=float)
    dr_5y = day_mult - 1.0
    wf_off = idx_5y[v22.eng.WF_START]
    dr_wf = dr_5y[wf_off:]

    tr_mod = base_trades.copy()
    tr_mod["net_ret"] = new_rets_arr
    sim_dummy = {"trades_df": tr_mod, "dr_5y": dr_5y, "dr_wf": dr_wf}
    c_tmp = {"cal_5y": cal_5y, "cal_wf": cal_wf, "bench_5y": bench_5y}
    wins = p5.eval_fast_windows(sim_dummy, c_tmp)
    mtm_diff_5y = abs(float(np.prod(day_mult)) - float(np.prod(1.0 + new_rets_arr)))
    delta_tr = (new_rets_arr - base_rets) * 100.0
    mod_deltas = np.array(
        [(float(new_rets_arr[i]) - float(base_rets[i])) * 100.0 for i, r in enumerate(base_trades.itertuples(index=False)) if f"{r.strategy}|{r.buy_date}|{str(r.code).zfill(6)}" in overrides],
        dtype=float,
    )
    # Outlier-robust decomposition on modified portfolio trades: revert worst 1/2/3 back to baseline!
    mod_items = []
    for i, r in enumerate(base_trades.itertuples(index=False)):
        k = f"{r.strategy}|{r.buy_date}|{str(r.code).zfill(6)}"
        if k in overrides:
            mult_ratio = (1.0 + float(new_rets_arr[i])) / max(1e-9, (1.0 + float(base_rets[i])))
            d_pp = (float(new_rets_arr[i]) - float(base_rets[i])) * 100.0
            mod_items.append((d_pp, mult_ratio, f"{r.strategy}|{r.buy_date}|{getattr(r, 'name', r.code)}:{base_rets[i]*100:.1f}->{new_rets_arr[i]*100:.1f}({d_pp:+.1f}pp)"))
    mod_items.sort(key=lambda x: x[0])  # worst first
    base_nav_all = float(np.prod(1.0 + base_rets))
    new_nav_all = float(np.prod(1.0 + new_rets_arr))
    nav_ratio_all = new_nav_all / base_nav_all if base_nav_all > 0 else 1.0
    nav_ratios_ex = {}
    mean_ex = {}
    for k_drop in (1, 2, 3):
        if len(mod_items) > k_drop:
            dropped_ratio = float(np.prod([x[1] for x in mod_items[:k_drop]]))
            nav_ratios_ex[k_drop] = nav_ratio_all / dropped_ratio if dropped_ratio > 0 else nav_ratio_all
            mean_ex[k_drop] = float(np.mean([x[0] for x in mod_items[k_drop:]]))
        else:
            nav_ratios_ex[k_drop] = 1.0 if len(mod_items) <= k_drop else nav_ratio_all
            mean_ex[k_drop] = np.nan

    trim2_mean = float(np.mean([x[0] for x in mod_items[2:-2]])) if len(mod_items) >= 5 else np.nan
    return {
        "n_trades": len(tr_mod),
        "n_modified": n_mod,
        "mtm_diff_5y": mtm_diff_5y,
        "mod_better_pct": float(np.mean(mod_deltas > 1e-8) * 100.0) if len(mod_deltas) else 0.0,
        "mod_median_delta_pp": float(np.median(mod_deltas)) if len(mod_deltas) else 0.0,
        "trade_mean_delta_pp_mod": float(np.mean(mod_deltas)) if len(mod_deltas) else 0.0,
        "mod_ex_w1_pp": mean_ex[1],
        "mod_ex_w2_pp": mean_ex[2],
        "mod_ex_w3_pp": mean_ex[3],
        "mod_trim2_pp": trim2_mean,
        "nav_ratio_all": nav_ratio_all,
        "nav_ratio_ex_w1": nav_ratios_ex[1],
        "nav_ratio_ex_w2": nav_ratios_ex[2],
        "nav_ratio_ex_w3": nav_ratios_ex[3],
        "worst3_drags": " ; ".join(x[2] for x in mod_items[:3]),
        "trade_mean_delta_pp_all": float(np.mean(delta_tr)),
        "wins": wins,
        "dr_5y": dr_5y,
        "dr_wf": dr_wf,
        "trades_df": tr_mod,
    }


def run_dual_slot_sim(
    master_df: pd.DataFrame,
    bucket_rank_fn: Callable[[pd.DataFrame], np.ndarray],
    cal_5y: list[str],
    allow_untrig: bool = True,
) -> dict:
    """Table B2: Two equal 50%/50% priority capital slots (no simultaneous duplicate ticker)."""
    df = master_df if allow_untrig else master_df[~master_df["is_untrig"]]
    ranks = np.asarray(bucket_rank_fn(df), dtype=int)
    keep = ranks < 9000
    sub = df[keep].copy()
    sub["_rk"] = ranks[keep]
    sub = sub.sort_values(
        ["buy_date", "_rk", "score", "buy_hhmm", "code"],
        ascending=[True, True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    by_dt: dict[str, list] = {}
    cols = ["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code", "name", "strategy", "tier", "bucket", "score", "net_ret", "mtm_use", "is_untrig", "_rk"]
    for r in sub[cols].itertuples(index=False, name="Row"):
        by_dt.setdefault(r.buy_date, []).append(r)

    slots = [{"ed": "", "eh": 0, "code": "", "taken": []}, {"ed": "", "eh": 0, "code": "", "taken": []}]
    for dt in cal_5y:
        grp = by_dt.get(dt)
        if not grp:
            continue
        for s_idx in (0, 1):
            sl = slots[s_idx]
            other = slots[1 - s_idx]
            for r in grp:
                if other["ed"] > dt and r.code == other["code"]:
                    continue
                if (not sl["ed"]) or (r.buy_date > sl["ed"]) or (r.buy_date == sl["ed"] and int(r.buy_hhmm) > sl["eh"]):
                    if not r.is_untrig:
                        sl["taken"].append(r)
                    sl["ed"], sl["eh"], sl["code"] = r.exit_date, int(r.exit_hhmm), r.code
                    break

    T = len(cal_5y)
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    slot_mult = [np.ones(T, dtype=float), np.ones(T, dtype=float)]
    all_taken = []
    for s_idx in (0, 1):
        for r in slots[s_idx]["taken"]:
            all_taken.append(r)
            segs = r.mtm_use
            if segs:
                for ti, mult in segs:
                    if 0 <= int(ti) < T:
                        slot_mult[s_idx][int(ti)] *= float(mult)
            else:
                bi, ei = idx_5y.get(r.buy_date), idx_5y.get(r.exit_date)
                if bi is not None and ei is not None and ei > bi:
                    span = ei - bi + 1
                    slot_mult[s_idx][bi : ei + 1] *= (1.0 + float(r.net_ret)) ** (1.0 / span)

    dr_5y = 0.5 * (slot_mult[0] - 1.0) + 0.5 * (slot_mult[1] - 1.0)
    wf_off = idx_5y[v22.eng.WF_START]
    dr_wf = dr_5y[wf_off:]
    tr_df = pd.DataFrame([{
        "buy_date": r.buy_date, "buy_hhmm": r.buy_hhmm, "exit_date": r.exit_date, "exit_hhmm": r.exit_hhmm,
        "code": r.code, "name": r.name, "strategy": r.strategy, "tier": r.tier, "bucket": r.bucket,
        "score": r.score, "net_ret": r.net_ret, "mtm_use": r.mtm_use,
    } for r in all_taken]).sort_values(["buy_date", "buy_hhmm", "code"]).reset_index(drop=True)
    return {"trades_df": tr_df, "dr_5y": dr_5y, "dr_wf": dr_wf}


def paired_perm_p(dr_new: np.ndarray, dr_base: np.ndarray, n_perm: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Return (paired t-stat, two-sided paired sign-flip permutation p-value) on active diff days."""
    diff = dr_new - dr_base
    nz = np.abs(diff) > 1e-12
    if int(nz.sum()) < 3:
        return 0.0, 1.0
    mu = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    t_stat = mu / (sd / np.sqrt(len(diff))) if sd > 1e-12 else 0.0
    rng = np.random.default_rng(seed)
    d_nz = diff[nz]
    obs = abs(float(np.mean(d_nz)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d_nz)))
    perm_means = np.abs((signs * d_nz).mean(axis=1))
    p_val = float(np.mean(perm_means >= obs - 1e-15))
    return t_stat, p_val
