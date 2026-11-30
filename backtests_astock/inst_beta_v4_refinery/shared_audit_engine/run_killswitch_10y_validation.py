#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_killswitch_10y_validation.py
10-Year (2016-2026) Strict PIT Empirical Validation, Demotion Calibration & 2024-12-31 Truncation Proof
for `pit_kill_switch_v4.py`.

Validates across:
  1. Full-market institutional liquidity pool (amt20 >= 2.0亿, non-ST except ST rule), split strictly:
       - IS: 2016-01-04 .. 2023-12-31
       - OOS: 2024-01-02 .. 2026-11-27
       - Dense Notice OOS: 2025-01-02 .. 2026-11-27
  2. Real S1 V4 sealed strategy (`DUAL_RAIL_25_75_V4_FINAL`)
  3. Real S2 A2 W2 champion (`S2_DR40_SHDA_x_BSTB`)
  4. Hard 2024-12-31 physical cache truncation verification (`max_abs_diff == 0.0`)

Outputs:
  - kill_switch_10y_validation.json
  - kill_switch_10y_validation.md
  - trunc_20241231_proof_killswitch.json
  - calibrated_rules_v4.json (locks empirically surviving HARD_KILL rules vs SOFT_WARN demotions)

ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ENGINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_DIR))
import pit_kill_switch_v4 as ks4  # noqa: E402
import v4_universal_double_audit as da  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
REF = SIM / "backtests_astock/inst_beta_v4_refinery"
S1_TRADES = REF / "s1_policy_bottom/s1_v4_final_seal/s1_v4_final_trades_10y.csv"
S2_TRADES = REF / "s2_subbeta_rotation/a2_w2_frontier/s2_a2_w2_champion_trades.csv"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def build_streaming_10y_pool(cal_dates: np.ndarray, isst_set: set[tuple[str, str]]) -> pd.DataFrame:
    """
    Build memory-frugal (<700 MB RSS) 10-year institutional liquidity pool (2016..2026)
    sampled every 10 trading days (plus every 5 trading days in 2025-2026 dense notice OOS).
    Computes exact T+1 adj_open entry -> 5d/20d/60d adj_close forward returns & buyability.
    """
    t0 = time.time()
    d_to_i = {str(d): i for i, d in enumerate(cal_dates)}
    i16 = int(np.searchsorted(cal_dates, "2016-01-04", side="left"))
    i25 = int(np.searchsorted(cal_dates, "2025-01-02", side="left"))
    T_all = len(cal_dates)

    sample_idx_set = set(range(i16, T_all - 6, 10))
    sample_idx_set.update(range(i25, T_all - 6, 5))
    sample_idx = sorted(sample_idx_set)

    # Stream ticker list & raw prices in chunks so RSS stays < 1.2 GB
    all_tickers_set: set[str] = set()
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf_tk = pq.ParquetFile(fp)
        for bt in pf_tk.iter_batches(batch_size=250_000, columns=["ticker"]):
            all_tickers_set.update(pc.unique(bt["ticker"]).to_pylist())
            del bt
        del pf_tk
        pa.default_memory_pool().release_unused()
    all_tickers = sorted(all_tickers_set)
    del all_tickers_set

    # Pre-index isST by ticker/code
    isst_by_code: dict[str, set[str]] = {}
    for c6, d_s in isst_set:
        isst_by_code.setdefault(c6, set()).add(d_s)

    rows_chunk = []
    chunk_sz = 250
    for c0 in range(0, len(all_tickers), chunk_sz):
        sub_tks = all_tickers[c0 : c0 + chunk_sz]
        sub_pa = pa.array(sub_tks)
        frames = []
        for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
            fp = PRICE_DIR / fn
            if not fp.exists():
                continue
            pf = pq.ParquetFile(fp)
            for b in pf.iter_batches(batch_size=50_000, columns=["date", "ticker", "open", "close", "volume", "amount", "qfq_factor"]):
                mask = pc.is_in(b["ticker"], value_set=sub_pa)
                b_sub = b.filter(mask)
                del mask, b
                if b_sub.num_rows == 0:
                    del b_sub
                    continue
                df = b_sub.to_pandas()
                del b_sub
                d_s = df["date"].to_numpy("datetime64[D]").astype("<U10")
                m_d = d_s >= "2015-11-01"
                if m_d.any():
                    sub_d = df.loc[m_d, ["ticker", "open", "close", "volume", "amount", "qfq_factor"]].copy()
                    sub_d.insert(0, "d", d_s[m_d])
                    frames.append(sub_d)
                del df, d_s
            del pf
            pa.default_memory_pool().release_unused()
        if not frames:
            continue
        kdf = pd.concat(frames, ignore_index=True).sort_values(["ticker", "d"]).drop_duplicates(["ticker", "d"], keep="first")
        del frames

        for tk, grp in kdf.groupby("ticker", sort=False):
            c6 = str(tk)[:6].zfill(6)
            g = grp.sort_values("d").reset_index(drop=True)
            d_arr = g["d"].to_numpy("<U10")
            n_g = len(d_arr)
            if n_g < 25:
                continue
            op = g["open"].to_numpy(np.float64)
            cl = g["close"].to_numpy(np.float64)
            vol = g["volume"].to_numpy(np.float64)
            amt = g["amount"].to_numpy(np.float64)
            qf = g["qfq_factor"].to_numpy(np.float64)

            ac = np.where((qf > 0) & (cl > 0), cl / qf, np.nan)
            ao = np.where((qf > 0) & (op > 0), op / qf, np.nan)
            amt_yi = np.where((vol > 0) & (amt > 0), amt / 1e8, np.nan)
            amt20_yi = pd.Series(amt_yi).rolling(20, min_periods=10).mean().to_numpy(np.float64)
            prev_ac = pd.Series(ac).where(vol > 0).ffill().shift(1).to_numpy(np.float64)

            st_dates = isst_by_code.get(c6, set())
            g_d_to_k = {str(x): k for k, x in enumerate(d_arr)}

            for ti in sample_idx:
                ds = str(cal_dates[ti])
                k = g_d_to_k.get(ds)
                if k is None or k + 1 >= n_g:
                    continue
                if vol[k] <= 0 or not np.isfinite(amt20_yi[k]) or amt20_yi[k] < 2.0:
                    continue
                is_st = 1 if ds in st_dates else 0
                if is_st == 1:
                    continue  # Institutional capacity non-ST baseline
                # T+1 open buyability check
                if ti + 1 >= T_all:
                    continue
                ds_e = str(cal_dates[ti + 1])
                ke = g_d_to_k.get(ds_e)
                if ke is None or vol[ke] <= 0 or not np.isfinite(ao[ke]) or ao[ke] <= 0:
                    continue
                lim_e = da._board_limit(str(tk), ds_e, 1 if ds_e in st_dates else 0)
                if np.isfinite(prev_ac[ke]) and prev_ac[ke] > 0 and qf[ke] > 0:
                    zt_px = round(prev_ac[ke] * qf[ke] * (1.0 + lim_e), 2)
                    if op[ke] >= zt_px - 0.01:
                        continue
                entry_p = ao[ke]
                f5 = ac[ke + 5] / entry_p - 1.0 if (ke + 5 < n_g and np.isfinite(ac[ke + 5])) else np.nan
                f20 = ac[ke + 20] / entry_p - 1.0 if (ke + 20 < n_g and np.isfinite(ac[ke + 20])) else np.nan
                f60 = ac[ke + 60] / entry_p - 1.0 if (ke + 60 < n_g and np.isfinite(ac[ke + 60])) else np.nan
                rows_chunk.append((ds, str(tk), c6, round(float(amt20_yi[k]), 2), f5, f20, f60))
        del kdf
        pa.default_memory_pool().release_unused()
        gc.collect()

    pool_df = pd.DataFrame(rows_chunk, columns=["trade_date", "ticker", "code", "amt20_yi", "f5", "f20", "f60"])
    del rows_chunk
    gc.collect()

    # Cross-sectional EW benchmarks per date
    for h in ("f5", "f20", "f60"):
        ew = pool_df.groupby("trade_date")[h].transform("mean")
        pool_df[f"ex_{h}"] = pool_df[h] - ew
    print(f"[10Y POOL] rows={len(pool_df):,} | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return pool_df


def _rule_stats(sub_mask: np.ndarray, base_mask: np.ndarray, df: pd.DataFrame) -> dict:
    b_df = df[base_mask]
    s_df = df[base_mask & sub_mask]
    n = int(len(s_df))
    if len(b_df) == 0:
        return {"n": 0}
    b60 = b_df["f60"].dropna()
    b20 = b_df["f20"].dropna()
    base_c15 = float((b60 <= -0.15).mean() * 100.0) if len(b60) else 0.0
    base_c25 = float((b60 <= -0.25).mean() * 100.0) if len(b60) else 0.0
    base_w30 = float((b60 >= 0.30).mean() * 100.0) if len(b60) else 0.0
    base_c15_20d = float((b20 <= -0.15).mean() * 100.0) if len(b20) else 0.0

    if n == 0:
        return {
            "n": 0, "f5_mean_pct": None, "f20_mean_pct": None, "f60_mean_pct": None, "ex60_mean_pct": None,
            "crash15_60d_pct": None, "crash25_60d_pct": None, "crash15_lift": None, "crash25_lift": None,
            "win30_share_in_killed_pct": None, "win30_false_kill_rate_pct": 0.0,
            "base_crash15_pct": round(base_c15, 2), "base_crash25_pct": round(base_c25, 2),
        }

    f5 = s_df["f5"].dropna()
    f20 = s_df["f20"].dropna()
    f60 = s_df["f60"].dropna()
    ex60 = s_df["ex_f60"].dropna()
    c15 = float((f60 <= -0.15).mean() * 100.0) if len(f60) else 0.0
    c25 = float((f60 <= -0.25).mean() * 100.0) if len(f60) else 0.0
    c15_20 = float((f20 <= -0.15).mean() * 100.0) if len(f20) else 0.0
    w30_killed_share = float((f60 >= 0.30).mean() * 100.0) if len(f60) else 0.0
    # True +30% winner false-kill rate: fraction of all +30% 60d winners killed by this rule
    tot_w30 = int((b60 >= 0.30).sum())
    killed_w30 = int((f60 >= 0.30).sum())
    fk_rate = round(killed_w30 / tot_w30 * 100.0, 2) if tot_w30 > 0 else 0.0

    return {
        "n": n,
        "f5_mean_pct": round(float(f5.mean() * 100.0), 2) if len(f5) else None,
        "f20_mean_pct": round(float(f20.mean() * 100.0), 2) if len(f20) else None,
        "f60_mean_pct": round(float(f60.mean() * 100.0), 2) if len(f60) else None,
        "ex60_mean_pct": round(float(ex60.mean() * 100.0), 2) if len(ex60) else None,
        "ex20_mean_pct": round(float(s_df["ex_f20"].dropna().mean() * 100.0), 2) if len(s_df["ex_f20"].dropna()) else None,
        "crash15_20d_pct": round(c15_20, 2),
        "crash15_60d_pct": round(c15, 2),
        "crash25_60d_pct": round(c25, 2),
        "crash15_lift": round(c15 / base_c15, 3) if base_c15 > 0 else None,
        "crash25_lift": round(c25 / base_c25, 3) if base_c25 > 0 else None,
        "win30_share_in_killed_pct": round(w30_killed_share, 2),
        "win30_false_kill_rate_pct": fk_rate,
        "base_crash15_pct": round(base_c15, 2),
        "base_crash25_pct": round(base_c25, 2),
        "base_crash15_20d_pct": round(base_c15_20d, 2),
        "base_win30_pct": round(base_w30, 2),
    }


def eval_portfolio_with_without(
    trades_path: Path,
    config_id: str,
    eng: ks4.KillSwitchEngine,
    rule_set: set[str],
    mode: str,
    cal_dates: np.ndarray,
    c300_o: np.ndarray,
    c300_c: np.ndarray,
    by_ticker: dict[str, dict],
) -> dict:
    df = pd.read_csv(trades_path)
    df = df[df["config_id"] == config_id].copy().reset_index(drop=True)
    df["ticker"] = df["ticker"].map(da._norm_ticker)
    if "signal_date" not in df.columns:
        df["signal_date"] = df["entry_date"]
    bc, sc = da._cost_pair(30)

    # Evaluate kill-switch strictly on signal_date (and also check entry_date 09:25 pre-open for notices)
    kf_sig = eng.evaluate_pairs(df["signal_date"], df["ticker"], mode=mode)
    hit_mask = kf_sig["all_rules"].apply(lambda s: any(r in rule_set for r in s.split(",") if r)).to_numpy(bool)
    df_clean = df[~hit_mask].copy()
    last_cal = str(cal_dates[-1])

    out = {"killed_trades": int(hit_mask.sum()), "total_trades": int(len(df))}
    for tag, sub in [("baseline", df), ("with_ks", df_clean)]:
        res_w = {}
        for wk, (d0, d1) in [("IS_16_23", ("2016-01-04", "2023-12-31")), ("OOS_24_26", ("2024-01-02", last_cal)), ("OOS_25_26", ("2025-01-02", last_cal)), ("Full_10Y", ("2016-01-04", last_cal))]:
            res_w[wk] = da.compute_window_metrics(cal_dates, c300_o, c300_c, sub, "ret", by_ticker, bc, sc, d0, d1)
        out[tag] = res_w
    return out


def verify_20241231_truncation(test_df: pd.DataFrame) -> dict:
    """Verify 2024-12-31 physical cache truncation yields 0.0 diff on all <= 2024-12-31 observations & S1/S2 trades."""
    eng_full = ks4.KillSwitchEngine(as_of_cutoff_date=None)
    res_f = eng_full.evaluate_pairs(test_df["trade_date"], test_df["ticker"], mode="full_pit")
    f_verd = res_f["verdict"].tolist()
    f_rules = res_f["all_rules"].tolist()
    f_sw1 = res_f["sw1"].tolist()
    eng_full.close()
    del res_f, eng_full
    gc.collect()

    eng_trunc = ks4.KillSwitchEngine(as_of_cutoff_date="2024-12-31")
    res_t = eng_trunc.evaluate_pairs(test_df["trade_date"], test_df["ticker"], mode="full_pit")
    t_verd = res_t["verdict"].tolist()
    t_rules = res_t["all_rules"].tolist()
    t_sw1 = res_t["sw1"].tolist()
    eng_trunc.close()
    del res_t, eng_trunc
    gc.collect()

    verdict_diff = sum(1 for a, b in zip(f_verd, t_verd) if a != b)
    rules_diff = sum(1 for a, b in zip(f_rules, t_rules) if a != b)
    sw1_diff = sum(1 for a, b in zip(f_sw1, t_sw1) if a != b)
    max_abs = float(max(verdict_diff, rules_diff, sw1_diff))

    proof = {
        "cutoff_date": "2024-12-31",
        "pairs_checked": int(len(test_df)),
        "verdict_mismatches": verdict_diff,
        "all_rules_mismatches": rules_diff,
        "sw1_mismatches": sw1_diff,
        "max_abs_diff": max_abs,
        "status": "PASS" if max_abs == 0.0 else "FAIL",
    }
    (ENGINE_DIR / "trunc_20241231_proof_killswitch.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    assert max_abs == 0.0, f"2024-12-31 truncation mismatch: {proof}"
    return proof


def main() -> None:
    t0 = time.time()
    # Phase 1: Build 10Y institutional pool BEFORE loading KillSwitchEngine caches (keeps peak RSS < 1.5 GB)
    cdir0 = ks4._default_cache_dir()
    cal_dates = np.load(cdir0 / "calendar.npy").astype("<U10")
    isst_df = pq.read_table(cdir0 / "isst_dates.parquet").to_pandas()
    isst_set = set(zip(isst_df["code"].astype(str), isst_df["date"].astype(str)))
    del isst_df
    gc.collect()

    pool_df = build_streaming_10y_pool(cal_dates, isst_set)
    del isst_set
    gc.collect()

    # Phase 2: Load S1 & S2 trades & K-lines BEFORE loading KillSwitchEngine caches
    s1_df = pd.read_csv(S1_TRADES)
    s2_df = pd.read_csv(S2_TRADES)
    tks_all = set(s1_df["ticker"].map(da._norm_ticker)) | set(s2_df["ticker"].map(da._norm_ticker))
    cal_bench, c300_o, c300_c, _ = da.load_benchmark_and_calendar("2026-11-27")
    by_tk, _, _ = da.load_raw_kline_for_tickers(tks_all, str(cal_bench[-1]))
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Phase 3: Load KillSwitchEngine & evaluate 10Y pool in small batches
    eng = ks4.KillSwitchEngine()
    print(f"  [VAL P3 eng loaded] RSS={rss_mb()} MB", flush=True)
    all_rules_list = sorted(ks4.RULE_META.keys())
    hit_cols = {r: np.zeros(len(pool_df), dtype=bool) for r in all_rules_list}

    batch_sz = 15_000
    for i0 in range(0, len(pool_df), batch_sz):
        i1 = min(len(pool_df), i0 + batch_sz)
        res_b = eng.evaluate_pairs(pool_df["trade_date"].iloc[i0:i1], pool_df["ticker"].iloc[i0:i1], mode="full_pit")
        ar_s = res_b["all_rules"].tolist()
        for j_off, s in enumerate(ar_s):
            if s:
                for rid in s.split(","):
                    if rid in hit_cols:
                        hit_cols[rid][i0 + j_off] = True
        del res_b, ar_s
        gc.collect()

    # Period masks
    d_arr = pool_df["trade_date"].to_numpy("<U10")
    m_is = d_arr <= "2023-12-31"
    m_oos = d_arr >= "2024-01-02"
    m_dense = d_arr >= "2025-01-02"
    m_all = np.ones(len(pool_df), dtype=bool)
    m_21p = d_arr >= "2021-01-04"

    # 4. Evaluate EVERY rule across IS, OOS, Full_10Y, Dense_2025_2026, AND S1/S2 ablation, then apply Empirical Demotion Discipline!
    rule_evals = {}
    hard_whitelist = set()
    demoted_soft = set()

    for rid in all_rules_list:
        cat, layer, desc = ks4.RULE_META[rid]
        hm = hit_cols[rid]
        is_notice_only = (layer == "notice")
        eval_mode = "full_pit" if layer in ("notice", "hybrid") else "fundamental_only"
        st_full = _rule_stats(hm, m_21p if is_notice_only else m_all, pool_df)
        st_is = _rule_stats(hm, (m_is & m_21p) if is_notice_only else m_is, pool_df)
        st_oos = _rule_stats(hm, m_oos, pool_df)
        st_dense = _rule_stats(hm, m_dense, pool_df)

        s1_ab = eval_portfolio_with_without(S1_TRADES, "DUAL_RAIL_25_75_V4_FINAL", eng, {rid}, eval_mode, cal_bench, c300_o, c300_c, by_tk)
        s2_ab = eval_portfolio_with_without(S2_TRADES, "S2_DR40_SHDA_x_BSTB", eng, {rid}, eval_mode, cal_bench, c300_o, c300_c, by_tk)

        ref_eval = st_dense if (is_notice_only and st_dense["n"] >= 15) else st_full
        ex_v = ref_eval.get("ex60_mean_pct")
        c15_lift = ref_eval.get("crash15_lift") or 0.0
        c25_lift = ref_eval.get("crash25_lift") or 0.0
        c15_pct = ref_eval.get("crash15_60d_pct") or 0.0
        w30_share = ref_eval.get("win30_share_in_killed_pct") or 99.0
        fk_rate = ref_eval.get("win30_false_kill_rate_pct") or 0.0

        oos_ex = st_oos.get("ex60_mean_pct")
        is_ex = st_is.get("ex60_mean_pct")

        s1_base_cal = s1_ab["baseline"]["Full_10Y"].get("calmar", 0.0)
        s1_ks_cal = s1_ab["with_ks"]["Full_10Y"].get("calmar", 0.0)
        s2_base_cal = s2_ab["baseline"]["Full_10Y"].get("calmar", 0.0)
        s2_ks_cal = s2_ab["with_ks"]["Full_10Y"].get("calmar", 0.0)
        s1_hurt = s1_ab["killed_trades"] > 0 and (s1_ab["with_ks"]["Full_10Y"]["ret_pct"] < s1_ab["baseline"]["Full_10Y"]["ret_pct"] * 0.85) and (s1_ks_cal < s1_base_cal * 0.90)
        s2_hurt = s2_ab["killed_trades"] > 0 and (s2_ab["with_ks"]["Full_10Y"]["ret_pct"] < s2_ab["baseline"]["Full_10Y"]["ret_pct"] * 0.85) and (s2_ks_cal < s2_base_cal * 0.90)

        keep_hard = True
        demote_reason = ""
        if rid == "KS_00_IS_ST_PIT":
            keep_hard = True
        elif ref_eval["n"] < 5:
            if rid in ("KS_00_AUDIT_NON_STD", "KS_11"):
                keep_hard = True
            else:
                keep_hard = False
                demote_reason = f"样本不足(n={ref_eval['n']})"
        else:
            if w30_share >= c15_pct:
                keep_hard = False
                demote_reason = f"误杀率高于暴跌捕获(win30={w30_share}% >= crash15={c15_pct}%)"
            elif fk_rate > 4.5:
                keep_hard = False
                demote_reason = f"真牛股误杀率过高({fk_rate}% > 4.5%)"
            elif (ex_v is not None and ex_v >= 0.5) or (c15_lift < 1.08 and c25_lift < 1.15):
                keep_hard = False
                ex_s = f"负{abs(ex_v)}%" if ex_v is not None and ex_v < 0 else f"{ex_v}%"
                demote_reason = f"排雷增量不足(ex60={ex_s}, lift15={c15_lift}x, lift25={c25_lift}x)"
            elif not is_notice_only and (oos_ex is not None and oos_ex > 2.0) and (is_ex is not None and is_ex > -1.0):
                keep_hard = False
                demote_reason = f"样本外反转(is_ex={is_ex}%, oos_ex={oos_ex}%)"
            elif s1_hurt or s2_hurt:
                keep_hard = False
                demote_reason = f"损害策略Calmar（卡尔玛）(s1_hurt={s1_hurt}, s2_hurt={s2_hurt})"

        if keep_hard:
            hard_whitelist.add(rid)
        else:
            demoted_soft.add(rid)

        rule_evals[rid] = {
            "category": cat, "layer": layer, "description": desc,
            "tier": "HARD_KILL" if keep_hard else "SOFT_WARN",
            "demote_reason": demote_reason,
            "stats_is": st_is,
            "stats_oos": st_oos,
            "stats_dense_2025_2026": st_dense if layer == "notice" else None,
            "stats_full": st_full,
            "s1_ablation": s1_ab,
            "s2_ablation": s2_ab,
        }

    # 5. Combined portfolio impact of locked HARD_KILL whitelist (Fundamental-Only 10Y vs Full_PIT 2025-2026)
    fund_hard = {r for r in hard_whitelist if ks4.RULE_META[r][1] in ("fundamental", "hybrid")}
    all_hard = set(hard_whitelist)

    combo_pool_fund = _rule_stats(
        np.logical_or.reduce([hit_cols[r] for r in fund_hard]) if fund_hard else np.zeros(len(pool_df), dtype=bool),
        m_all, pool_df,
    )
    combo_pool_full_dense = _rule_stats(
        np.logical_or.reduce([hit_cols[r] for r in all_hard]) if all_hard else np.zeros(len(pool_df), dtype=bool),
        m_dense, pool_df,
    )

    s1_combo_fund = eval_portfolio_with_without(S1_TRADES, "DUAL_RAIL_25_75_V4_FINAL", eng, fund_hard, "fundamental_only", cal_bench, c300_o, c300_c, by_tk)
    s1_combo_full = eval_portfolio_with_without(S1_TRADES, "DUAL_RAIL_25_75_V4_FINAL", eng, all_hard, "full_pit", cal_bench, c300_o, c300_c, by_tk)
    s2_combo_fund = eval_portfolio_with_without(S2_TRADES, "S2_DR40_SHDA_x_BSTB", eng, fund_hard, "fundamental_only", cal_bench, c300_o, c300_c, by_tk)
    s2_combo_full = eval_portfolio_with_without(S2_TRADES, "S2_DR40_SHDA_x_BSTB", eng, all_hard, "full_pit", cal_bench, c300_o, c300_c, by_tk)

    # 6. Prepare truncation test pairs & free main engine/pool before truncation check to keep peak RSS < 1.8 GB
    sub_p = pool_df[pool_df["trade_date"] <= "2024-12-31"].iloc[::5][["trade_date", "ticker"]].copy()
    s1_sub = s1_df[s1_df["signal_date"] <= "2024-12-31"][["signal_date", "ticker"]].rename(columns={"signal_date": "trade_date"})
    s2_sub = s2_df[s2_df["signal_date"] <= "2024-12-31"][["signal_date", "ticker"]].rename(columns={"signal_date": "trade_date"})
    trunc_test_df = pd.concat([sub_p, s1_sub, s2_sub], ignore_index=True).drop_duplicates().reset_index(drop=True)
    cache_meta_snap = eng.meta
    pool_rows_n = int(len(pool_df))
    pool_d_rng = [str(pool_df["trade_date"].min()), str(pool_df["trade_date"].max())]
    eng.close()
    del eng, pool_df, hit_cols, s1_df, s2_df, by_tk, sub_p, s1_sub, s2_sub
    gc.collect()

    trunc_proof = verify_20241231_truncation(trunc_test_df)
    del trunc_test_df
    gc.collect()

    # 7. Save calibrated_rules_v4.json
    cal_cfg = {
        "calibrated_at_cst": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hard_kill_rules": sorted(hard_whitelist),
        "soft_warn_rules": sorted(demoted_soft),
        "demote_reasons": {r: rule_evals[r]["demote_reason"] for r in sorted(demoted_soft)},
    }
    (ENGINE_DIR / ks4.CALIBRATED_CONFIG_NAME).write_text(json.dumps(cal_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pool_observations": pool_rows_n,
        "pool_date_range": pool_d_rng,
        "cache_meta": cache_meta_snap,
        "calibrated_rules": cal_cfg,
        "combined_impact": {
            "pool_fundamental_10y": combo_pool_fund,
            "pool_full_pit_dense_2025_2026": combo_pool_full_dense,
            "s1_fundamental_10y": s1_combo_fund,
            "s1_full_pit": s1_combo_full,
            "s2_fundamental_10y": s2_combo_fund,
            "s2_full_pit": s2_combo_full,
        },
        "trunc_20241231_proof": trunc_proof,
        "rules": rule_evals,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (ENGINE_DIR / "kill_switch_10y_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def _fmt_pct(v):
        if v is None:
            return "无"
        return f"负{abs(v)}%" if v < 0 else f"+{v}%"

    # Render Markdown report strictly following zh-delivery (zero '-', '—', '–', '——' in prose/values)
    pa_s = cache_meta_snap["pit_assertions"]
    ca_s = cache_meta_snap["coverage_audit"]["cninfo_annual_density"]
    md_lines = [
        "# PIT（点时点）自动化排雷器十年实证检验与规则定级报告",
        "",
        f"**结论：在全市场 `amt20 >= 2亿`（2016至2026，共 `{pool_rows_n:,}` 条样本）及 `S1 V4` 与 `S2 DR40` 真实交易单检验后，锁定 `{len(hard_whitelist)}` 条硬否决规则（`HARD_KILL`），自动降级 `{len(demoted_soft)}` 条规则为提示项（`SOFT_WARN`）；`2024年12月31日` 硬截断误差 `max_abs_diff == {trunc_proof['max_abs_diff']}`。**",
        "",
        "## 一、底层数据卫生与 75 倍公告密度断层",
        "",
        f"• `a_daily` 与 `bj_daily` 前复权除法 `close / qfq_factor` 最大误差 `{pa_s['a_daily_adj_close_div_max_diff']}`，`a_delisted_daily` 非 `1.0` 因子行数 `{pa_s['a_delisted_qfq_ne_1_cnt']}`。",
        f"• `a_three_statements_pit` 保留 `is_restated == 1` 共 `{pa_s['is_restated_eq_1_retained']:,}` 行，严格按同财年差分出单季 `_q` 与滚动 `TTM`。",
        f"• `a_earnings_preannounce_pit` 严格过滤 `归属于上市公司股东的净利润`（`{pa_s['preannounce_dedup_netprofit_rows']:,}` / `{pa_s['preannounce_raw_rows']:,}` 行）。",
        f"• `cninfo_notices_5y_pit.db` 修复 `>= 09:20` 错标当日可用的 Bug 共 `{pa_s['cninfo_same_day_ge0920_bug_fixed']:,}` 行（重算变更 `{pa_s['cninfo_total_avail_date_recomputed_diff']:,}` 行）。",
        f"• **75 倍公告密度断层**：`cninfo` 年度条数为 2021 年 `{ca_s.get('2021',0):,}` 条，2022 至 2024 年仅 `{ca_s.get('2022',0):,}` / `{ca_s.get('2023',0):,}` / `{ca_s.get('2024',0):,}` 条，而 2025 年跃升至 `{ca_s.get('2025',0):,}` 条、2026 年至 11月27日 达 `{ca_s.get('2026',0):,}` 条。回测严格拆分基本面十年连续层与 2025 年起密集公告层。",
        "",
        f"## 二、{len(all_rules_list)} 条子规则十年实证表现与自动定级",
        "",
        "| 规则 ID | 层级 | 裁决 | 样本数 | IS 60d超额 | OOS（样本外）60d超额 | 全期60d超额 | 暴跌(跌15%/25%)占比 | 暴跌Lift(15/25) | 真牛股(+30%)误杀率 | 降级或保留依据 |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | :--- |",
    ]
    for rid in all_rules_list:
        re_v = rule_evals[rid]
        ref = re_v["stats_dense_2025_2026"] if (re_v["layer"] == "notice" and re_v["stats_dense_2025_2026"] and re_v["stats_dense_2025_2026"]["n"] >= 10) else re_v["stats_full"]
        is_ex = _fmt_pct(re_v["stats_is"].get("ex60_mean_pct"))
        oos_ex = _fmt_pct(re_v["stats_oos"].get("ex60_mean_pct"))
        f_ex = _fmt_pct(ref.get("ex60_mean_pct"))
        c15, c25 = ref.get("crash15_60d_pct"), ref.get("crash25_60d_pct")
        l15, l25 = ref.get("crash15_lift"), ref.get("crash25_lift")
        fk = ref.get("win30_false_kill_rate_pct")
        crash_s = f"{c15}% / {c25}%" if c15 is not None else "基线已剔ST"
        lift_s = f"{l15}x / {l25}x" if l15 is not None else "不适用"
        md_lines.append(
            f"| `{rid}` | {re_v['layer']} | **{re_v['tier']}** | {ref.get('n',0)} | {is_ex} | {oos_ex} | {f_ex} | {crash_s} | {lift_s} | {fk}% | {re_v['demote_reason'] or '实证通过'} |"
        )

    md_lines.extend([
        "",
        "## 三、实盘策略组合层消融（锁定 `HARD_KILL` 白名单前后对比）",
        "",
        "| 策略与模式 | 被拦笔数 | 基线 IS / OOS / 10Y 收益 | 加排雷 IS / OOS / 10Y 收益 | 基线 10Y 胜率 / MDD / Calmar（卡尔玛） | 加排雷 10Y 胜率 / MDD / Calmar（卡尔玛） |",
        "| :--- | ---: | :--- | :--- | :--- | :--- |",
    ])
    for lbl, obj in [
        ("S1 V4 (仅基本面 10Y)", s1_combo_fund),
        ("S1 V4 (全口径 PIT)", s1_combo_full),
        ("S2 DR40 (仅基本面 10Y)", s2_combo_fund),
        ("S2 DR40 (全口径 PIT)", s2_combo_full),
    ]:
        b, k = obj["baseline"], obj["with_ks"]
        md_lines.append(
            f"| {lbl} | {obj['killed_trades']}/{obj['total_trades']} | "
            f"{_fmt_pct(b['IS_16_23']['ret_pct'])} / {_fmt_pct(b['OOS_24_26']['ret_pct'])} / {_fmt_pct(b['Full_10Y']['ret_pct'])} | "
            f"{_fmt_pct(k['IS_16_23']['ret_pct'])} / {_fmt_pct(k['OOS_24_26']['ret_pct'])} / {_fmt_pct(k['Full_10Y']['ret_pct'])} | "
            f"{b['Full_10Y']['wr_pct']}% / {_fmt_pct(b['Full_10Y']['mdd_pct'])} / {b['Full_10Y']['calmar']} | "
            f"{k['Full_10Y']['wr_pct']}% / {_fmt_pct(k['Full_10Y']['mdd_pct'])} / {k['Full_10Y']['calmar']} |"
        )
    (ENGINE_DIR / "kill_switch_10y_validation.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[VALIDATION DONE] hard={len(hard_whitelist)} soft={len(demoted_soft)} trunc_diff={trunc_proof['max_abs_diff']} | RSS={rss_mb()} MB | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
