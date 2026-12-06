#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_s3_intraday_5m.py — S3: L4.6.1 Intraday 5m Q8 Coverage Audit, Missing Manifest & Preliminary Tests."""
from __future__ import annotations

import glob
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from l47_common import (
    B1_SPEC, E0_EXIT, FROZEN_FINAL_SPECS, IS_LO, VLT_HI,
    apply_l47_scheme, build_pf_specs, build_queue_fast, calc_fee_rates,
    make_veto_fn, run_l47_sim,
)
from l43_sim_engine import eval_single_signal_l43

DATA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
BACKTESTS_ASTOCK = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock")
OUT_DIR = Path(__file__).resolve().parent


def _to_5m_slot(hhmm: np.ndarray) -> np.ndarray:
    """Map 1m/5m hhmm integer (e.g. 930..1500) to standard 48-bar 5m slot (935..1500)."""
    h = np.asarray(hhmm, dtype=np.int32)
    hr = h // 100
    mn = h % 100
    tot = hr * 60 + mn
    # 09:30 -> map to 09:35 slot; morning 09:31..11:30, afternoon 13:01..15:00
    slot_min = np.where(tot <= 570, 575, np.where(tot <= 690, 570 + ((tot - 571) // 5 + 1) * 5, 780 + ((np.maximum(tot, 781) - 781) // 5 + 1) * 5))
    return ((slot_min // 60) * 100 + (slot_min % 60)).astype(np.int32)


def load_5m_coverage_and_bars(needed_pairs: set[tuple[str, str]]) -> tuple[set[tuple[str, str]], set[tuple[str, str]], dict[tuple[str, str], pd.DataFrame]]:
    """Audit main 5m parquets vs all local 5m/1m files and load bars ONLY for needed_pairs."""
    main_files = [
        DATA_DIR / "all_strategies_5m_complete_pit.parquet",
        DATA_DIR / "cand_5m_2020_pit.parquet",
        DATA_DIR / "cand_5m_bars_v15_complete.parquet",
    ]
    main_pairs: set[tuple[str, str]] = set()
    bar_frames: list[pd.DataFrame] = []
    seen_files: set[str] = set()

    def _scan(p: Path, cc: str | None = None, dc: str | None = None, is_1m: bool = False) -> set[tuple[str, str]]:
        sp_str = str(p.resolve())
        if sp_str in seen_files or not p.exists():
            return set()
        seen_files.add(sp_str)
        try:
            df = pd.read_parquet(p)
        except Exception:
            return set()
        cols = df.columns.tolist()
        c_col = cc or ("c6" if "c6" in cols else ("code" if "code" in cols else ("code6" if "code6" in cols else None)))
        d_col = dc or ("date" if "date" in cols else ("dt" if "dt" in cols else ("trade_date" if "trade_date" in cols else None)))
        h_col = "hhmm_int" if "hhmm_int" in cols else ("hhmm" if "hhmm" in cols else None)
        if not (c_col and d_col and h_col and {"open", "high", "low", "close", "volume", "amount"}.issubset(cols)):
            return set()
        c6_s = df[c_col].astype(str).str[:6].str.zfill(6)
        dt_s = df[d_col].astype(str).str[:10]
        pairs = set(zip(c6_s, dt_s))
        hit = pairs & needed_pairs
        if hit:
            df_sub = df.loc[[(c, d) in hit for c, d in zip(c6_s, dt_s)]].copy()
            df_sub["c6_k"] = c6_s.loc[df_sub.index].to_numpy()
            df_sub["dt_k"] = dt_s.loc[df_sub.index].to_numpy()
            df_sub["hh_raw"] = pd.to_numeric(df_sub[h_col], errors="coerce").fillna(1500).astype(np.int32)
            if is_1m:
                df_sub["hhmm_5m"] = _to_5m_slot(df_sub["hh_raw"].to_numpy())
                agg = df_sub.sort_values("hh_raw").groupby(["c6_k", "dt_k", "hhmm_5m"], as_index=False).agg(
                    open=("open", "first"), high=("high", "max"), low=("low", "min"),
                    close=("close", "last"), volume=("volume", "sum"), amount=("amount", "sum"),
                ).rename(columns={"hhmm_5m": "hhmm_int"})
            else:
                agg = df_sub[["c6_k", "dt_k", "hh_raw", "open", "high", "low", "close", "volume", "amount"]].rename(columns={"hh_raw": "hhmm_int"})
            bar_frames.append(agg)
        return pairs

    for mp in main_files:
        main_pairs |= _scan(mp, "c6", "date", is_1m=False)

    all_pairs = set(main_pairs)
    extra_candidates = [
        (BACKTESTS_ASTOCK / "rd_zsxq_intraday_5m_scoring_20261204/_cache/intraday_5m_unbiased.parquet", None, None, False),
        (BACKTESTS_ASTOCK / "rd_20cm_l1_l2_independent_5m_exit_20261204/_cache/exit_5m_l1_l2.parquet", None, None, False),
        (DATA_DIR / "qmt_1y_1m_bars_202512_202611.parquet", "c6", "dt", True),
        (DATA_DIR / "qmt_daily_1m_archive.parquet", "c6", "dt", True),
    ] + [(Path(x), None, None, False) for x in glob.glob(str(BACKTESTS_ASTOCK / "**/*5m*.parquet"), recursive=True)]

    for ep, cc, dc, is1m in extra_candidates:
        all_pairs |= _scan(ep, cc, dc, is_1m=is1m)

    bar_map: dict[tuple[str, str], pd.DataFrame] = {}
    if bar_frames:
        comb = pd.concat(bar_frames, ignore_index=True).drop_duplicates(["c6_k", "dt_k", "hhmm_int"], keep="first")
        for (ck, dk), g in comb.groupby(["c6_k", "dt_k"], sort=False):
            g_s = g.sort_values("hhmm_int").reset_index(drop=True)
            if len(g_s) >= 24:
                bar_map[(str(ck), str(dk))] = g_s
    return main_pairs, all_pairs, bar_map


def _prepare_day_5m(bdf: pd.DataFrame, px: dict[str, Any], t: int, m: int) -> dict[str, Any] | None:
    """Scale raw 5m bars to QFQ adjusted prices and build strictly causal running VWAP."""
    if bdf is None or bdf.empty:
        return None
    ac_t = float(px["ac_ff"][t, m])
    ao_t = float(px["ao"][t, m])
    pac_t = float(px["pac"][t, m])
    c_last = float(bdf.iloc[-1]["close"])
    if not (np.isfinite(ac_t) and ac_t > 0 and np.isfinite(c_last) and c_last > 0):
        return None
    scale = ac_t / c_last
    is_20 = int(px["board_id"][m]) >= 2
    lim = 0.20 if is_20 else 0.10
    zt_adj = pac_t * (1.0 + lim - 0.0025) if (np.isfinite(pac_t) and pac_t > 0) else 1e18
    dt_adj = pac_t * (1.0 - lim + 0.0025) if (np.isfinite(pac_t) and pac_t > 0) else 0.0

    hh = bdf["hhmm_int"].to_numpy(np.int32)
    op = bdf["open"].to_numpy(np.float64) * scale
    hi = bdf["high"].to_numpy(np.float64) * scale
    lo = bdf["low"].to_numpy(np.float64) * scale
    cl = bdf["close"].to_numpy(np.float64) * scale
    vol = np.maximum(bdf["volume"].to_numpy(np.float64), 0.0)
    amt = np.maximum(bdf["amount"].to_numpy(np.float64), 0.0)

    # Sanity check open vs daily ao within 10%
    if np.isfinite(ao_t) and ao_t > 0 and abs(op[0] / ao_t - 1.0) > 0.10:
        return None

    cum_v = np.cumsum(vol)
    cum_a = np.cumsum(amt)
    # Causal prior-bar VWAP scaled to QFQ (amount / volume is raw -> * scale)
    prev_vwap = np.empty(len(hh), dtype=np.float64)
    prev_vwap[0] = op[0]
    for i in range(1, len(hh)):
        prev_vwap[i] = (cum_a[i - 1] / cum_v[i - 1]) * scale if cum_v[i - 1] > 0 else cl[i - 1]
    return {
        "hh": hh, "op": op, "hi": hi, "lo": lo, "cl": cl,
        "prev_vwap": prev_vwap, "ao": ao_t, "ac": ac_t, "pac": pac_t,
        "zt_adj": zt_adj, "dt_adj": dt_adj,
    }


def _bar_buy_px(d5: dict[str, Any], mode: str) -> tuple[float | None, str]:
    hh, op, lo, cl, vwap = d5["hh"], d5["op"], d5["lo"], d5["cl"], d5["prev_vwap"]
    zt = d5["zt_adj"]
    if mode == "BUY_0925":
        return (d5["ao"] if d5["ao"] < zt else None), "0925"
    if mode == "BUY_0930":
        p = float(op[0])
        return (p if p < zt else None), "0930"
    slot_map = {"BUY_0935": 935, "BUY_0945": 945, "BUY_1000": 1000, "BUY_1450": 1450}
    if mode in slot_map:
        idx = np.flatnonzero(hh == slot_map[mode])
        if not len(idx):
            return None, "MISS_BAR"
        p = float(cl[idx[0]])
        return (p if p < zt else None), ("ZT_BLOCKED" if p >= zt else mode)
    if mode in ("BUY_VWAP_AM_SKIP", "BUY_VWAP_AM_FB1450"):
        for i in range(1, len(hh)):
            if hh[i] > 1130:
                break
            if lo[i] <= vwap[i] and min(op[i], vwap[i]) < zt:
                return float(min(op[i], vwap[i])), f"VWAP_{hh[i]}"
        if mode == "BUY_VWAP_AM_FB1450":
            idx = np.flatnonzero(hh == 1450)
            if len(idx) and cl[idx[0]] < zt:
                return float(cl[idx[0]]), "FB_1450"
        return None, "NO_PULLBACK"
    if mode == "BUY_LowOpen_NoChase":
        gap_r = d5["ao"] / d5["pac"] - 1.0 if d5["pac"] > 0 else 0.0
        if gap_r <= 0.02:
            return (d5["ao"] if d5["ao"] < zt else None), "0925_LOWOPEN"
        for i in range(1, len(hh)):
            if hh[i] > 1450:
                break
            if lo[i] <= vwap[i] and min(op[i], vwap[i]) < zt:
                return float(min(op[i], vwap[i])), f"VWAP_{hh[i]}"
        return None, "NO_CHASE_SKIP"
    return None, "UNKNOWN"


def run_s3_suite(ctx: dict[str, Any], pctx: dict[str, Any], qs: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    b = ctx["b"]
    px = b["px"]
    dates = px["dates"]
    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_base = build_pf_specs()["PF7b_PM0_CounterGate"]
    sc, tier, tk, br, hd = apply_l47_scheme(ctx, pctx, sp_champ, pf_base)
    qd = build_queue_fast(qs, sc, tier, br, hd, b["rc0"], 95.0, top_k=tk)
    r_base = run_l47_sim(ctx, qd, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5, None, None, 1, True)
    tr = r_base["trades"].copy()

    # Collect all 85 trades holding-day pairs + 466 daily Top1 entry pairs
    needed_pairs: set[tuple[str, str]] = set()
    manifest_rows: list[dict[str, Any]] = []
    for tidx, r in enumerate(tr.itertuples(index=False)):
        c6 = str(r.code).zfill(6)
        for ti in range(int(r.ent_t), int(r.ex_t) + 1):
            ds = str(dates[ti])
            needed_pairs.add((c6, ds))
            role = "entry" if ti == int(r.ent_t) else ("exit" if ti == int(r.ex_t) else "hold")
            manifest_rows.append({
                "trade_idx": tidx + 1, "code": c6, "name": str(r.name), "strat": str(r.strat),
                "entry_date": str(r.entry_date), "exit_date": str(r.exit_date),
                "date": ds, "day_role": role,
            })

    top1_cands: list[dict[str, Any]] = []
    for et, cands in sorted(qd.items()):
        ed = str(dates[et])
        if "2024-09-24" <= ed <= "2024-10-10":
            continue
        for c in cands:
            if float(c["score"]) >= 95.0 and -2.0 <= float(c["gap_pct"]) <= 4.5:
                top1_cands.append({**c, "entry_date": ed})
                needed_pairs.add((str(c["code"]).zfill(6), ed))
                break

    main_pairs, all_pairs, bar_map = load_5m_coverage_and_bars(needed_pairs)

    # Save missing_5m_manifest.csv
    df_man = pd.DataFrame(manifest_rows)
    df_man["in_main_5m"] = [((c, d) in main_pairs) for c, d in zip(df_man["code"], df_man["date"])]
    df_man["in_any_local_5m"] = [((c, d) in all_pairs) for c, d in zip(df_man["code"], df_man["date"])]
    df_miss = df_man[~df_man["in_main_5m"]].copy()
    df_miss.to_csv(OUT_DIR / "missing_5m_manifest.csv", index=False)

    n_days_tot = len(df_man)
    n_days_main = int(df_man["in_main_5m"].sum())
    n_days_all = int(df_man["in_any_local_5m"].sum())
    tr_ent_main = sum((str(r.code).zfill(6), str(r.entry_date)) in main_pairs for r in tr.itertuples())
    tr_ex_main = sum((str(r.code).zfill(6), str(r.exit_date)) in main_pairs for r in tr.itertuples())
    tr_ent_all = sum((str(r.code).zfill(6), str(r.entry_date)) in all_pairs for r in tr.itertuples())
    tr_ex_all = sum((str(r.code).zfill(6), str(r.exit_date)) in all_pairs for r in tr.itertuples())
    tr_both_all = sum(((str(r.code).zfill(6), str(r.entry_date)) in all_pairs) and ((str(r.code).zfill(6), str(r.exit_date)) in all_pairs) for r in tr.itertuples())
    tr_full_all = sum(all((str(r.code).zfill(6), str(dates[ti])) in all_pairs for ti in range(int(r.ent_t), int(r.ex_t) + 1)) for r in tr.itertuples())
    t1_cov_main = sum((str(c["code"]).zfill(6), c["entry_date"]) in main_pairs for c in top1_cands)
    t1_cov_all = sum((str(c["code"]).zfill(6), c["entry_date"]) in all_pairs for c in top1_cands)

    cov_summary = {
        "trades_total": int(len(tr)), "holding_days_total": n_days_tot,
        "main_5m_days_hit": n_days_main, "main_5m_days_pct": round(n_days_main / max(n_days_tot, 1) * 100.0, 2),
        "main_5m_entry_hit": tr_ent_main, "main_5m_exit_hit": tr_ex_main, "main_5m_full_path_hit": 0,
        "all_local_days_hit": n_days_all, "all_local_days_pct": round(n_days_all / max(n_days_tot, 1) * 100.0, 2),
        "all_local_entry_hit": tr_ent_all, "all_local_exit_hit": tr_ex_all,
        "all_local_both_hit": tr_both_all, "all_local_full_path_hit": tr_full_all,
        "top1_total": len(top1_cands), "top1_main_5m_hit": t1_cov_main, "top1_all_local_hit": t1_cov_all,
        "missing_from_main_5m_rows": int(len(df_miss)), "missing_from_all_local_rows": int((~df_man["in_any_local_5m"]).sum()),
        "passes_70pct_gate": bool(n_days_main / max(n_days_tot, 1) >= 0.70),
    }
    print(
        f"\n=== [S3 Q8 Coverage Audit] main_5m={n_days_main}/{n_days_tot} ({cov_summary['main_5m_days_pct']:.2f}%,"
        f" entry={tr_ent_main}/85, exit={tr_ex_main}/85) | all_local={n_days_all}/{n_days_tot} ({cov_summary['all_local_days_pct']:.2f}%,"
        f" entry={tr_ent_all}/85, exit={tr_ex_all}/85, top1={t1_cov_all}/{len(top1_cands)}) ==="
    )

    c_buy, c_sell = calc_fee_rates(30.0)
    audit_rows: list[dict[str, Any]] = []

    # (a) Preliminary Buy-Point Tests on covered Top1 signals (with true exit_adj_px from L4.3)
    t1_cov_items = [c for c in top1_cands if (str(c["code"]).zfill(6), c["entry_date"]) in bar_map]
    if t1_cov_items:
        ent_ti_a = np.array([int(c["ent_t"]) for c in t1_cov_items], dtype=np.int32)
        m_a = np.array([int(c["m"]) for c in t1_cov_items], dtype=np.int32)
        hd_a = np.array([int(c["hold_days"]) for c in t1_cov_items], dtype=np.int16)
        r_orig_t1, h_orig_t1, _ = eval_single_signal_l43(px, b["ma5"], b["ctx43"], b["max_sc"], ent_ti_a, m_a, hd_a, E0_EXIT, 30.0)
        # Reconstruct exact exit_adj_px from r_orig_t1
        ex_px_t1 = (1.0 + r_orig_t1) * (px["ao"][ent_ti_a, m_a] * (1.0 + c_buy)) / (1.0 - c_sell)
        tr_ent_set = {(str(r.code).zfill(6), str(r.entry_date)) for r in tr.itertuples()}

        buy_modes = [
            "BUY_0925", "BUY_0930", "BUY_0935", "BUY_0945", "BUY_1000", "BUY_1450",
            "BUY_VWAP_AM_SKIP", "BUY_VWAP_AM_FB1450", "BUY_LowOpen_NoChase",
        ]
        for coh_lbl, mask_tr in [("TOP1_COVERED", [True] * len(t1_cov_items)), ("EXEC_TRADES_COVERED", [(str(c["code"]).zfill(6), c["entry_date"]) in tr_ent_set for c in t1_cov_items])]:
            base_rets, base_idxs = [], []
            for idx_i, c in enumerate(t1_cov_items):
                if mask_tr[idx_i] and np.isfinite(r_orig_t1[idx_i]):
                    d5 = _prepare_day_5m(bar_map[(str(c["code"]).zfill(6), c["entry_date"])], px, int(c["ent_t"]), int(c["m"]))
                    if d5 is not None:
                        base_rets.append(float(r_orig_t1[idx_i]))
                        base_idxs.append((idx_i, d5))
            for bm in buy_modes:
                rets_m, diffs_m = [], []
                for (idx_i, d5), br_v in zip(base_idxs, base_rets):
                    p_b, _ = _bar_buy_px(d5, bm)
                    if p_b is not None and p_b > 0:
                        nr = float((ex_px_t1[idx_i] * (1.0 - c_sell)) / (p_b * (1.0 + c_buy)) - 1.0)
                        rets_m.append(nr)
                        diffs_m.append(nr - br_v)
                n_cov = len(base_idxs)
                n_fill = len(rets_m)
                audit_rows.append({
                    "section": f"BUY_{coh_lbl}", "rule_id": bm,
                    "n_covered": n_cov, "n_filled": n_fill,
                    "fill_rate_pct": round(n_fill / max(n_cov, 1) * 100.0, 1),
                    "mean_ret_pct": round(float(np.mean(rets_m) * 100.0), 2) if n_fill else np.nan,
                    "wr_pct": round(float(np.mean(np.array(rets_m) > 0) * 100.0), 1) if n_fill else np.nan,
                    "diff_vs_0925_pp": round(float(np.mean(diffs_m) * 100.0), 2) if n_fill else np.nan,
                    "win_vs_0925_cnt": int(np.sum(np.array(diffs_m) > 1e-6)) if n_fill else 0,
                })

    # (b) Preliminary Sell-Point Tests on covered exit dates (5/85) & intraday profit-lock (93 covered holding days)
    ex_cov = [r for r in tr.itertuples(index=False) if (str(r.code).zfill(6), str(r.exit_date)) in bar_map]
    if ex_cov:
        for smode, hh_t in [("SELL_0925_BASE", 925), ("SELL_0930_OPEN", 930), ("SELL_1000_CLOSE", 1000), ("SELL_1450_CLOSE", 1450)]:
            rets_s, diffs_s = [], []
            for r in ex_cov:
                c6 = str(r.code).zfill(6)
                d5 = _prepare_day_5m(bar_map[(c6, str(r.exit_date))], px, int(r.ex_t), px["c2m"][c6])
                if d5 is None:
                    continue
                if hh_t == 925:
                    p_ex = float(r.exit_adj_px)
                elif hh_t == 930:
                    p_ex = float(d5["op"][0])
                else:
                    idx_s = np.flatnonzero(d5["hh"] == hh_t)
                    p_ex = float(d5["cl"][idx_s[0]]) if len(idx_s) else float(r.exit_adj_px)
                nr = float((p_ex * (1.0 - c_sell)) / (float(r.entry_adj_px) * (1.0 + c_buy)) - 1.0)
                rets_s.append(nr)
                diffs_s.append(nr - float(r.ret))
            audit_rows.append({
                "section": "SELL_EXIT_DAY", "rule_id": smode,
                "n_covered": len(ex_cov), "n_filled": len(rets_s), "fill_rate_pct": 100.0,
                "mean_ret_pct": round(float(np.mean(rets_s) * 100.0), 2) if rets_s else np.nan,
                "wr_pct": round(float(np.mean(np.array(rets_s) > 0) * 100.0), 1) if rets_s else np.nan,
                "diff_vs_0925_pp": round(float(np.mean(diffs_s) * 100.0), 2) if diffs_s else np.nan,
                "win_vs_0925_cnt": int(np.sum(np.array(diffs_s) > 1e-6)) if diffs_s else 0,
            })

    # Intraday profit lock across covered holding days where unrealized gain >= +15% or +20%
    for rule_nm, pk_th, dd_th in [("LOCK_PK15_BREAK_VWAP", 0.15, 0.0), ("LOCK_PK20_BREAK_VWAP", 0.20, 0.0), ("LOCK_PK20_INTRADD5", 0.20, 0.05)]:
        trig_diffs, trig_rets = [], []
        n_hit = 0
        for r in tr.itertuples(index=False):
            c6 = str(r.code).zfill(6)
            m_idx = px["c2m"][c6]
            e_px = float(r.entry_adj_px)
            locked = False
            for ti in range(int(r.ent_t), int(r.ex_t)):
                ds = str(dates[ti])
                if (c6, ds) not in bar_map:
                    continue
                d5 = _prepare_day_5m(bar_map[(c6, ds)], px, ti, m_idx)
                if d5 is None:
                    continue
                for i in range(1, len(d5["hh"])):
                    run_pk_px = float(np.max(d5["hi"][:i]))
                    run_pk = run_pk_px / e_px - 1.0
                    cond_vwap = (dd_th == 0.0) and (d5["cl"][i - 1] < d5["prev_vwap"][i])
                    cond_dd = (dd_th > 0.0) and (d5["cl"][i - 1] <= run_pk_px * (1.0 - dd_th))
                    if run_pk >= pk_th and (cond_vwap or cond_dd) and d5["op"][i] > d5["dt_adj"]:
                        nr = float((d5["op"][i] * (1.0 - c_sell)) / (e_px * (1.0 + c_buy)) - 1.0)
                        trig_diffs.append(nr - float(r.ret))
                        trig_rets.append(nr)
                        n_hit += 1
                        locked = True
                        break
                if locked:
                    break
        audit_rows.append({
            "section": "SELL_INTRADAY_LOCK", "rule_id": rule_nm,
            "n_covered": int(len(tr)), "n_filled": n_hit,
            "fill_rate_pct": round(n_hit / len(tr) * 100.0, 1),
            "mean_ret_pct": round(float(np.mean(trig_rets) * 100.0), 2) if trig_rets else np.nan,
            "wr_pct": round(float((np.array(trig_diffs) > 0).mean() * 100.0), 1) if trig_diffs else np.nan,
            "diff_vs_0925_pp": round(float(np.mean(trig_diffs) * 100.0), 2) if trig_diffs else np.nan,
            "win_vs_0925_cnt": int(np.sum(np.array(trig_diffs) > 0)) if trig_diffs else 0,
        })

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(OUT_DIR / "intraday_5m_audit.csv", index=False)
    for r in audit_rows:
        print(f"  [{r['section']:19s}] {r['rule_id']:24s} | n={r['n_filled']:2d}/{r['n_covered']:2d} | mean={r['mean_ret_pct']:+6.2f}% | diff={r['diff_vs_0925_pp']:+6.2f}pp (win={r['win_vs_0925_cnt']})")

    return {"coverage": cov_summary, "audit_rows": audit_rows, "elapsed_sec": round(time.time() - t0, 1)}
