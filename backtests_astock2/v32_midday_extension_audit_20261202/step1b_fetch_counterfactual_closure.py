#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1b_fetch_counterfactual_closure.py
Iterative trajectory closure fetcher: scans ALL M1 (D0 13:00), M2 (D1 13:00), M3 (11:30 exit)
and neighborhood counterfactual portfolios (standalone S1..S4 + V3.2 merged, Mode B & Mode A),
fetches any missing tradable holding/entry/exit 30m bars from Baostock into cache_30m_bars.parquet,
and repeats until missing_tradable_pairs == 0. Strictly read-only on upstream files, RSS < 1800 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_midday_extension_audit_20261202")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _midday_helpers as mh  # noqa: E402
import _midday_sim as ms  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402
import step1_fetch_30m_cache as s1f  # noqa: E402


def _collect_missing_pairs(ctx: dict, intraday: dict, amt20_yi: np.ndarray, c3_r_1130: np.ndarray, sigs_df: pd.DataFrame) -> set[tuple[str, str]]:
    env = ctx["env"]
    d_strs = [str(d) for d in env.dates]
    tk_strs = [str(tk) for tk in env.tickers]

    pf_6_3 = mh.make_peak_fade_fn(env, amt20_yi, 0.06, 0.03, 1.5)
    pf_5_3 = mh.make_peak_fade_fn(env, amt20_yi, 0.05, 0.03, 1.5)
    pf_7_4 = mh.make_peak_fade_fn(env, amt20_yi, 0.07, 0.04, 1.5)
    pf_6_3_nv = mh.make_peak_fade_fn(env, amt20_yi, 0.06, 0.03, 0.0)
    bk_m3 = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, -0.03, 1.2, True)
    bk_m4 = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, -0.04, 1.2, True)
    bk_m5 = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, -0.05, 1.2, True)
    bk_m5_nv = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, -0.05, 0.0, False)
    bk_idx15 = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, 0.0, idx_drop_thr=-0.015)

    sigs_by_fr = {fr: mh.build_sigs_override_from_1130(ctx, sigs_df, am_frac=fr) for fr in (0.55, 0.50, 0.60, 0.45, 0.65)}
    needed: set[tuple[str, str]] = set()

    def _rec(res: dict) -> None:
        tr = res["trades"]
        if tr.empty:
            return
        tk2m = {str(tk): m for m, tk in enumerate(tk_strs)}
        for rw in tr.itertuples(index=False):
            m_i = tk2m.get(str(rw.ticker), -1)
            if m_i < 0:
                continue
            c6 = str(env.codes[m_i])
            s_t = max(0, int(rw.ent_t))
            e_t = min(env.T - 1, int(rw.ex_t) + 1)
            for ti in range(s_t, e_t + 1):
                if (ti, m_i) not in intraday and bool(env.ht[ti, m_i]):
                    needed.add((c6, d_strs[ti]))

    for gnm, sp in mh.STRAT_SETS:
        for md in ("PURE_TIME_NO_SL", "PEAK_IN_WINDOW"):
            # M1 D0_1300
            for fr in (0.55,) if gnm != "V32_MERGE" else (0.55, 0.50, 0.60, 0.45, 0.65):
                so, to = sigs_by_fr[fr]
                _rec(ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode=md, arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", sigs_override=so, v3_tags_override=to, entry_mode="D0_1300")[0])
            # M2 D1_1300 / cond
            for em in ("D1_1300", "D1_COND_GAP2", "D1_COND_GAP0", "D1_COND_PB3"):
                _rec(ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode=md, arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", entry_mode=em)[0])
            # M3 exits
            _rec(ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode=md, arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", noon_exit_mode="EXPIRY_NOON_SAME")[0])
            _rec(ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode=md, arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", noon_exit_mode="EXPIRY_NOON_NEXT")[0])
            ex_fns = [pf_6_3, pf_7_4, pf_6_3_nv, bk_m4, bk_m5, bk_m5_nv, bk_idx15]
            if gnm == "V32_MERGE" and md == "PURE_TIME_NO_SL":
                ex_fns.extend([pf_5_3, bk_m3])
            for efn in ex_fns:
                _rec(ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode=md, arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", midday_exit_fn=efn)[0])
    return needed


def _fetch_pairs_baostock(pairs: set[tuple[str, str]]) -> pd.DataFrame:
    if not pairs:
        return pd.DataFrame()
    pairs_df = pd.DataFrame(sorted(pairs), columns=["code", "date"])
    spans = s1f.build_spans(pairs_df, max_gap_days=13)
    print(f"[Closure] Fetching {len(pairs)} pairs across {len(spans)} Baostock spans...", flush=True)

    lg = bs.login()
    assert lg.error_code == "0", f"baostock login failed: {lg.error_msg}"
    buf_rows: list[tuple] = []
    misses = 0
    t0 = time.time()
    try:
        for i, (c6, sd, ed, tgt_dates) in enumerate(spans, 1):
            bcode = s1f._bs_code(c6)
            tset = set(tgt_dates)
            got_dates: set[str] = set()
            ok_q = False
            for att in range(3):
                try:
                    rs = bs.query_history_k_data_plus(
                        bcode, "date,time,open,high,low,close,volume,amount",
                        start_date=sd, end_date=ed, frequency="30", adjustflag="3",
                    )
                    if rs.error_code != "0":
                        raise RuntimeError(f"bs error {rs.error_code}: {rs.error_msg}")
                    tmp = []
                    while rs.next():
                        r = rs.get_row_data()
                        ds = str(r[0])[:10]
                        if ds in tset and r[2] != "" and r[5] != "":
                            hh = int(str(r[1])[8:12])
                            tmp.append((c6, ds, hh, float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6] or 0.0), float(r[7] or 0.0)))
                            got_dates.add(ds)
                    buf_rows.extend(tmp)
                    ok_q = True
                    break
                except Exception:
                    try:
                        bs.logout()
                    except Exception:
                        pass
                    time.sleep(0.5 * (att + 1))
                    bs.login()
            if not ok_q:
                misses += len(tgt_dates)
            else:
                misses += sum(1 for d in tgt_dates if d not in got_dates)
            if i % 150 == 0 or i == len(spans):
                print(f"[Closure] {i}/{len(spans)} spans ({time.time()-t0:.1f}s) | bar_rows={len(buf_rows)} misses={misses}", flush=True)
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    if not buf_rows:
        return pd.DataFrame()
    raw_df = pd.DataFrame(buf_rows, columns=["code", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    return s1f.summarize_bars(raw_df, "baostock_30m")


def main() -> None:
    bars_p = OUT_DIR / "cache_30m_bars.parquet"
    bars_df = pd.read_parquet(bars_p)
    sigs_df = pd.read_parquet(OUT_DIR / "signals_1130.parquet")
    mac_df = pd.read_parquet(OUT_DIR / "macro_1130_states.parquet")

    ctx = vs.load_v32_context(r0.NF_FULL, mh.BD_FULL)
    mh.extend_ctx_for_midday_signals(ctx, sigs_df, r0.NF_FULL)
    amt20_yi = mh.build_env_amt20_yi(ctx["env"], r0.NF_FULL)
    c3_r = (mac_df["c3_1130"] / mac_df["c3_lag1"] - 1.0).to_numpy(np.float64)

    seen_miss: set[tuple[str, str]] = set()
    for pass_i in range(1, 5):
        intraday = ms.build_intraday_lookup(ctx, bars_df, nf_dir=r0.NF_FULL)
        miss_pairs = _collect_missing_pairs(ctx, intraday, amt20_yi, c3_r, sigs_df) - seen_miss
        print(f"[Closure Pass {pass_i}] missing tradable pairs={len(miss_pairs)} | RSS={vs.peak_rss_mb()} MB", flush=True)
        if not miss_pairs:
            break
        new_df = _fetch_pairs_baostock(miss_pairs)
        seen_miss |= miss_pairs
        if new_df.empty:
            break
        bars_df = (
            pd.concat([bars_df, new_df], ignore_index=True)
            .drop_duplicates(subset=["code", "date"], keep="first")
            .sort_values(["code", "date"])
            .reset_index(drop=True)
        )
        bars_df.to_parquet(bars_p, index=False)
        print(f"[Closure Pass {pass_i}] updated cache_30m_bars.parquet -> {len(bars_df)} rows", flush=True)


if __name__ == "__main__":
    main()
