#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_index_inclusion_study.py
Strict PIT Broad-Index Inclusion Event-Study Backtest (2021-01-01 to 2026-11-27).

Rules enforced:
- Prices strictly from local sim-portfolio/data/cn_hk_price_db/a_daily.parquet
  Forward-adjusted price = price / qfq_factor (DIVISION).
- CSI300 benchmark open strictly from local w1b_daily_pit_panel_2016_2026.parquet.
- Exclude .BJ. Zero financials / zero valuation.
- Liquid universe: amt20 >= 2亿 (2e8 RMB) as of T_ann (or entry-1).
- Window A: Enter T_ann+1 open -> measure T_ann+1->T_eff, and 5d/10d/20d/40d open-to-open.
- Window B: Enter T_eff open (and T_eff+1 sensitivity) -> measure 5d/10d/20d/40d open-to-open.
- Breakdowns: 科创50 vs 沪深300/中证500/创业板指; 2021-2024 vs 2025-2026; IN vs OUT;
  IN by pre-announcement r20 (>5% vs <=5%); 30bps round-trip cost impact.
"""
from __future__ import annotations

import gc
import json
import os
import resource
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
PRICE_PARQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
EVENTS_PARQ = SIM / "data/index_inclusion_events_pit_2021_2026.parquet"
OUT_DIR = Path(__file__).resolve().parent
AUDIT_JSON = OUT_DIR / "coverage_audit.json"
SUMMARY_JSON = OUT_DIR / "summary.json"
DETAIL_CSV = OUT_DIR / "event_returns_detail.csv"
REPORT_MD = OUT_DIR / "report.md"

HORIZONS = (5, 10, 20, 40)
RT_COST = 0.0030  # 30bps round-trip friction
LIQ_THRESH = 2e8  # 2亿 RMB 20d avg amount


def check_rss(tag: str, limit_mb: float = 1500.0) -> float:
    gc.collect()
    rss = round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0), 1)
    assert rss < limit_mb, f"RSS limit exceeded at {tag}: {rss} MB >= {limit_mb} MB"
    return rss


def build_price_matrices():
    """Load 2020-11-01..2026-11-27 daily prices from a_daily.parquet via streaming batches (<700 MB RSS)."""
    pf = pq.ParquetFile(PRICE_PARQ)
    d_cut_lo = pd.Timestamp("2020-11-01")
    d_cut_hi = pd.Timestamp("2026-11-27")
    chunks_d, chunks_t, chunks_ao, chunks_ac, chunks_amt = [], [], [], [], []
    for batch in pf.iter_batches(batch_size=200_000, columns=["date", "ticker", "open", "close", "amount", "qfq_factor"]):
        bdf = batch.to_pandas()
        m = (bdf["date"] >= d_cut_lo) & (bdf["date"] <= d_cut_hi) & (~bdf["ticker"].str.endswith(".BJ"))
        if not m.any():
            del bdf
            continue
        sub = bdf.loc[m]
        qfq = sub["qfq_factor"].to_numpy(np.float32)
        dt_s = sub["date"].dt
        d_int = (dt_s.year.to_numpy(np.int32) * 10000 + dt_s.month.to_numpy(np.int32) * 100 + dt_s.day.to_numpy(np.int32))
        chunks_d.append(d_int)
        chunks_t.append(sub["ticker"].to_numpy())
        chunks_ao.append((sub["open"].to_numpy(np.float32) / qfq))
        chunks_ac.append((sub["close"].to_numpy(np.float32) / qfq))
        chunks_amt.append(np.nan_to_num(sub["amount"].to_numpy(np.float32), nan=0.0))
        del bdf, sub, qfq, d_int
    del pf
    gc.collect()

    d_int_all = np.concatenate(chunks_d)
    t_str = np.concatenate(chunks_t)
    ao_v = np.concatenate(chunks_ao)
    ac_v = np.concatenate(chunks_ac)
    amt_v = np.concatenate(chunks_amt)
    del chunks_d, chunks_t, chunks_ao, chunks_ac, chunks_amt
    gc.collect()

    u_dates = np.sort(np.unique(d_int_all))
    dates = np.array([f"{x // 10000:04d}-{(x // 100) % 100:02d}-{x % 100:02d}" for x in u_dates])
    tickers = np.array(sorted(np.unique(t_str).tolist()))
    d_map = {d: i for i, d in enumerate(dates)}
    t_map = {t: i for i, t in enumerate(tickers)}

    T, N = len(dates), len(tickers)
    adj_o = np.full((T, N), np.nan, dtype=np.float32)
    adj_c = np.full((T, N), np.nan, dtype=np.float32)
    amt = np.zeros((T, N), dtype=np.float32)

    di = np.searchsorted(u_dates, d_int_all).astype(np.int32)
    ti = np.fromiter((t_map[x] for x in t_str), dtype=np.int32, count=len(t_str))
    adj_o[di, ti] = ao_v
    adj_c[di, ti] = ac_v
    amt[di, ti] = amt_v
    del d_int_all, u_dates, t_str, ao_v, ac_v, amt_v, di, ti
    gc.collect()

    valid = np.isfinite(adj_o) & (adj_o > 0) & np.isfinite(adj_c) & (adj_c > 0) & (amt > 0)

    # Low-memory rolling 20-day mean of positive trading amount
    amt20 = np.full((T, N), np.nan, dtype=np.float32)
    pos = (amt > 0).astype(np.int32)
    cs_amt = np.cumsum(np.where(amt > 0, amt, 0.0), axis=0, dtype=np.float64)
    cs_cnt = np.cumsum(pos, axis=0, dtype=np.int32)
    for t in range(9, T):
        if t < 20:
            s = cs_amt[t]
            c = cs_cnt[t]
        else:
            s = cs_amt[t] - cs_amt[t - 20]
            c = cs_cnt[t] - cs_cnt[t - 20]
        ok = c >= 10
        amt20[t, ok] = (s[ok] / c[ok]).astype(np.float32)
    del amt, pos, cs_amt, cs_cnt
    gc.collect()

    is_liq = valid & np.isfinite(amt20) & (amt20 >= LIQ_THRESH)

    r20_c = np.full((T, N), np.nan, dtype=np.float32)
    prev_c = np.where(adj_c[:-20] > 0, adj_c[:-20], np.nan)
    r20_c[20:] = (adj_c[20:] / prev_c - 1.0).astype(np.float32)
    del prev_c, adj_c
    gc.collect()

    # All-liquid equal-weight forward open-to-open baseline returns for each entry day t
    base_liq = {}
    for h in HORIZONS:
        arr = np.full(T, np.nan, dtype=np.float64)
        for t in range(1, T - h):
            m = is_liq[t - 1] & valid[t] & valid[t + h]
            if m.sum() >= 20:
                arr[t] = float(np.mean(adj_o[t + h, m].astype(np.float64) / adj_o[t, m].astype(np.float64) - 1.0))
        base_liq[h] = arr

    # CSI300 benchmark open aligned to dates
    w1b = pd.read_parquet(W1B_PARQ, columns=["date", "dmp_csi300_open"])
    w1b["d"] = pd.to_datetime(w1b["date"]).dt.strftime("%Y-%m-%d")
    c3_map = dict(zip(w1b["d"], w1b["dmp_csi300_open"]))
    csi300_o = np.array([c3_map.get(d, np.nan) for d in dates], dtype=np.float64)
    del w1b, c3_map
    gc.collect()

    rss = check_rss("after_matrices")
    print(f"Loaded price matrices T={T}, N={N}, RSS={rss} MB")
    return {
        "dates": dates,
        "tickers": tickers,
        "d_map": d_map,
        "t_map": t_map,
        "adj_o": adj_o,
        "amt20": amt20,
        "valid": valid,
        "is_liq": is_liq,
        "r20_c": r20_c,
        "base_liq": base_liq,
        "csi300_o": csi300_o,
    }


def next_valid_bar(valid_col: np.ndarray, idx: int, max_wait: int = 3) -> int | None:
    T = len(valid_col)
    for k in range(idx, min(T, idx + max_wait + 1)):
        if valid_col[k]:
            return k
    return None


def calc_stats(df: pd.DataFrame, col: str, ex_liq_col: str | None = None, ex_300_col: str | None = None, td_col: str | None = None) -> dict:
    sub = df[df[col].notna()]
    n = int(len(sub))
    if n == 0:
        return {"n": 0}
    vals = sub[col].to_numpy(np.float64)
    wins = vals[vals > 0]
    losses = vals[vals <= 0]
    wr = float(np.mean(vals > 0) * 100.0)
    if len(losses) > 0 and np.mean(losses) < 0:
        plr = float((np.mean(wins) if len(wins) > 0 else 0.0) / abs(np.mean(losses)))
    else:
        plr = float("inf") if len(wins) > 0 else 0.0
    net_vals = vals - RT_COST
    net_wr = float(np.mean(net_vals > 0) * 100.0)
    out = {
        "n": n,
        "mean_pct": round(float(np.mean(vals) * 100.0), 2),
        "median_pct": round(float(np.median(vals) * 100.0), 2),
        "wr_pct": round(wr, 1),
        "plr": round(plr, 2) if np.isfinite(plr) else 99.99,
        "net30_mean_pct": round(float(np.mean(net_vals) * 100.0), 2),
        "net30_wr_pct": round(net_wr, 1),
    }
    if ex_liq_col and ex_liq_col in sub.columns:
        exl = sub[ex_liq_col].dropna().to_numpy(np.float64)
        out["ex_liq_pct"] = round(float(np.mean(exl) * 100.0), 2) if len(exl) else None
    if ex_300_col and ex_300_col in sub.columns:
        ex3 = sub[ex_300_col].dropna().to_numpy(np.float64)
        out["ex_csi300_pct"] = round(float(np.mean(ex3) * 100.0), 2) if len(ex3) else None
    if td_col and td_col in sub.columns:
        tdv = sub[td_col].dropna().to_numpy(np.float64)
        out["true_dragon_40pct_rate"] = round(float(np.mean(tdv >= 0.40) * 100.0), 1) if len(tdv) else None
    return out


def summarize_group(df: pd.DataFrame, horizons: tuple[str, ...]) -> dict:
    res = {}
    for h_lbl, col, exl, ex3, td in horizons:
        res[h_lbl] = calc_stats(df, col, exl, ex3, td)
    return res


def run_study() -> None:
    env = build_price_matrices()
    ev = pd.read_parquet(EVENTS_PARQ)
    dates = env["dates"]
    T = len(dates)
    t_map = env["t_map"]
    adj_o = env["adj_o"]
    valid = env["valid"]
    is_liq = env["is_liq"]
    r20_c = env["r20_c"]
    base_liq = env["base_liq"]
    csi300_o = env["csi300_o"]

    rows = []
    for _, er in ev.iterrows():
        tkr = er["ticker"]
        ti = t_map.get(tkr)
        if ti is None:
            continue
        ann_d = str(er["announce_date"])
        eff_d = str(er["effective_date"])

        # Last trading day <= announce_date
        t_ann = int(np.searchsorted(dates, ann_d, side="right")) - 1
        if t_ann < 20 or t_ann + 1 >= T:
            continue
        t_ent_a = t_ann + 1  # Conservative: always enter T_ann + 1 open

        # First trading day >= effective_date
        t_eff = int(np.searchsorted(dates, eff_d, side="left"))

        # Check tradability & liquidity at t_ann
        liq_at_ann = bool(is_liq[t_ann, ti])
        amt20_yi = float(env["amt20"][t_ann, ti] / 1e8) if np.isfinite(env["amt20"][t_ann, ti]) else 0.0
        pre_r20 = float(r20_c[t_ann, ti]) if np.isfinite(r20_c[t_ann, ti]) else np.nan

        rec = {
            "index_code": er["index_code"],
            "index_name": er["index_name"],
            "ticker": tkr,
            "name": er["name"],
            "action": er["action"],
            "event_type": er["event_type"],
            "announce_date": ann_d,
            "effective_date": eff_d,
            "ann_year": int(ann_d[:4]),
            "eff_year": int(eff_d[:4]),
            "period_ann": "2021-2024" if int(ann_d[:4]) <= 2024 else "2025-2026",
            "period_eff": "2021-2024" if int(eff_d[:4]) <= 2024 else "2025-2026",
            "liq_at_ann": liq_at_ann,
            "amt20_yi": round(amt20_yi, 2),
            "pre_r20": round(pre_r20, 4) if np.isfinite(pre_r20) else np.nan,
            "trend_bucket": ("strong_gt5" if pre_r20 > 0.05 else "low_le5") if np.isfinite(pre_r20) else "unknown",
        }

        # Window A: Entry at T_ann + 1 open (allow up to 3d suspension delay on entry)
        ent_a = next_valid_bar(valid[:, ti], t_ent_a, max_wait=2)
        rec["winA_tradable"] = ent_a is not None
        if ent_a is not None:
            p0 = adj_o[ent_a, ti]
            # T_ann+1 open -> T_eff open
            if t_eff < T and t_eff > ent_a:
                ex_eff = next_valid_bar(valid[:, ti], t_eff, max_wait=2)
                if ex_eff is not None:
                    r_ae = adj_o[ex_eff, ti] / p0 - 1.0
                    rec["winA_to_eff"] = r_ae
                    # Baseline liquid return over exact [ent_a, ex_eff]
                    m_ae = is_liq[ent_a - 1] & valid[ent_a] & valid[ex_eff]
                    if m_ae.sum() >= 20:
                        rec["winA_to_eff_ex_liq"] = r_ae - float(np.mean(adj_o[ex_eff, m_ae] / adj_o[ent_a, m_ae] - 1.0))
                    if np.isfinite(csi300_o[ent_a]) and np.isfinite(csi300_o[ex_eff]):
                        rec["winA_to_eff_ex_300"] = r_ae - (csi300_o[ex_eff] / csi300_o[ent_a] - 1.0)
            for h in HORIZONS:
                if ent_a + h < T:
                    ex_h = next_valid_bar(valid[:, ti], ent_a + h, max_wait=2)
                    if ex_h is not None:
                        rh = adj_o[ex_h, ti] / p0 - 1.0
                        rec[f"winA_{h}d"] = rh
                        if np.isfinite(base_liq[h][ent_a]):
                            rec[f"winA_{h}d_ex_liq"] = rh - base_liq[h][ent_a]
                        if np.isfinite(csi300_o[ent_a]) and ent_a + h < T and np.isfinite(csi300_o[ent_a + h]):
                            rec[f"winA_{h}d_ex_300"] = rh - (csi300_o[ent_a + h] / csi300_o[ent_a] - 1.0)

        # Window B: Entry at T_eff open (if T_eff < T) and T_eff + 1 open sensitivity
        if t_eff < T:
            rec["liq_at_eff"] = bool(is_liq[t_eff - 1, ti])
            ent_b = next_valid_bar(valid[:, ti], t_eff, max_wait=2)
            rec["winB_tradable"] = ent_b is not None
            if ent_b is not None:
                p0_b = adj_o[ent_b, ti]
                for h in HORIZONS:
                    if ent_b + h < T:
                        ex_h = next_valid_bar(valid[:, ti], ent_b + h, max_wait=2)
                        if ex_h is not None:
                            rh = adj_o[ex_h, ti] / p0_b - 1.0
                            rec[f"winB_{h}d"] = rh
                            if np.isfinite(base_liq[h][ent_b]):
                                rec[f"winB_{h}d_ex_liq"] = rh - base_liq[h][ent_b]
                            if np.isfinite(csi300_o[ent_b]) and np.isfinite(csi300_o[ent_b + h]):
                                rec[f"winB_{h}d_ex_300"] = rh - (csi300_o[ent_b + h] / csi300_o[ent_b] - 1.0)
            # T_eff + 1 open sensitivity
            if t_eff + 1 < T:
                ent_b1 = next_valid_bar(valid[:, ti], t_eff + 1, max_wait=2)
                if ent_b1 is not None:
                    p0_b1 = adj_o[ent_b1, ti]
                    for h in (5, 10, 20):
                        if ent_b1 + h < T:
                            ex_h = next_valid_bar(valid[:, ti], ent_b1 + h, max_wait=2)
                            if ex_h is not None:
                                rec[f"winB1_{h}d"] = adj_o[ex_h, ti] / p0_b1 - 1.0

        rows.append(rec)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(DETAIL_CSV, index=False, encoding="utf-8-sig")

    # Filter to liquid universe (amt20 >= 2亿 at T_ann) as primary study universe
    liq_df = res_df[res_df["liq_at_ann"]].copy()

    win_a_cols = (
        ("to_eff", "winA_to_eff", "winA_to_eff_ex_liq", "winA_to_eff_ex_300", None),
        ("5d", "winA_5d", "winA_5d_ex_liq", "winA_5d_ex_300", None),
        ("10d", "winA_10d", "winA_10d_ex_liq", "winA_10d_ex_300", None),
        ("20d", "winA_20d", "winA_20d_ex_liq", "winA_20d_ex_300", None),
        ("40d", "winA_40d", "winA_40d_ex_liq", "winA_40d_ex_300", "winA_40d"),
    )
    win_b_cols = (
        ("5d", "winB_5d", "winB_5d_ex_liq", "winB_5d_ex_300", None),
        ("10d", "winB_10d", "winB_10d_ex_liq", "winB_10d_ex_300", None),
        ("20d", "winB_20d", "winB_20d_ex_liq", "winB_20d_ex_300", None),
        ("40d", "winB_40d", "winB_40d_ex_liq", "winB_40d_ex_300", "winB_40d"),
    )

    def build_block(sub: pd.DataFrame) -> dict:
        return {
            "total_events": int(len(sub)),
            "window_A": summarize_group(sub, win_a_cols),
            "window_B": summarize_group(sub, win_b_cols),
            "window_B_eff_plus1_5d": calc_stats(sub, "winB1_5d"),
            "window_B_eff_plus1_20d": calc_stats(sub, "winB1_20d"),
        }

    summary = {
        "meta": {
            "total_pit_events_loaded": int(len(ev)),
            "events_in_price_window": int(len(res_df)),
            "liquid_events_amt20_ge2y": int(len(liq_df)),
            "non_liquid_events_dropped": int(len(res_df) - len(liq_df)),
            "liquid_rate_pct": round(float(len(liq_df) / max(len(res_df), 1) * 100.0), 1),
            "rt_cost_bps": 30,
            "price_window": "2021-01-04 to 2026-11-27",
        },
        "by_index_action_liquid": {},
        "kc50_vs_others_period_liquid": {},
        "in_by_pre_r20_liquid": {},
        "all_tradable_sensitivity_kc50_in": build_block(res_df[(res_df["index_name"] == "科创50") & (res_df["action"] == "IN")]),
    }

    for idx_name in ("科创50", "沪深300", "中证500", "创业板指"):
        for act in ("IN", "OUT"):
            sub = liq_df[(liq_df["index_name"] == idx_name) & (liq_df["action"] == act)]
            summary["by_index_action_liquid"][f"{idx_name}_{act}"] = build_block(sub)

    for act in ("IN", "OUT"):
        sub_non = liq_df[(liq_df["index_name"] != "科创50") & (liq_df["action"] == act)]
        summary["by_index_action_liquid"][f"非科创50合计_{act}"] = build_block(sub_non)

    # Period split: 2021-2024 vs 2025-2026
    for grp_name, mask in [
        ("科创50", liq_df["index_name"] == "科创50"),
        ("非科创50合计", liq_df["index_name"] != "科创50"),
        ("沪深300", liq_df["index_name"] == "沪深300"),
        ("中证500", liq_df["index_name"] == "中证500"),
        ("创业板指", liq_df["index_name"] == "创业板指"),
    ]:
        for act in ("IN", "OUT"):
            for per in ("2021-2024", "2025-2026"):
                sub = liq_df[mask & (liq_df["action"] == act) & (liq_df["period_ann"] == per)]
                summary["kc50_vs_others_period_liquid"][f"{grp_name}_{act}_{per}"] = build_block(sub)

    # Pre-announcement r20 trend split for IN events
    for grp_name, mask in [
        ("科创50", liq_df["index_name"] == "科创50"),
        ("非科创50合计", liq_df["index_name"] != "科创50"),
        ("沪深300", liq_df["index_name"] == "沪深300"),
        ("中证500", liq_df["index_name"] == "中证500"),
        ("创业板指", liq_df["index_name"] == "创业板指"),
        ("全样本合计", pd.Series(True, index=liq_df.index)),
    ]:
        for tb in ("strong_gt5", "low_le5"):
            sub = liq_df[mask & (liq_df["action"] == "IN") & (liq_df["trend_bucket"] == tb)]
            summary["in_by_pre_r20_liquid"][f"{grp_name}_IN_{tb}"] = build_block(sub)

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    rss = check_rss("end")
    print(f"Study complete! RSS={rss} MB. Liquid events={len(liq_df)}/{len(res_df)}")
    print("Saved:", SUMMARY_JSON, DETAIL_CSV)


if __name__ == "__main__":
    run_study()
