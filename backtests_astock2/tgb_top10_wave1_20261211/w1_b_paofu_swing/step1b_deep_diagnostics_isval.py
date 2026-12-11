#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_b_paofu_swing"
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from step1a_building_blocks_isval import load_isval_data  # noqa: E402
from w1b_exec_lib import CUTOFF_924_HI, CUTOFF_924_LO, calc_fee_rates, trace_swing_trade  # noqa: E402


def verify_5_sample_trades(px: dict[str, Any], df: pd.DataFrame, i1_cut: int) -> None:
    """Spot check 5 trades directly against a_daily.parquet."""
    m_sample = (
        (df["amt_pct_rk"] >= 0.90) & (df["fc_strict_pct_rk"] >= 0.50) & (df["top50_pm_cnt"] >= 1)
        & (df["margin_elig"] == 1) & (df["dist_ma20"].between(-0.03, 0.08))
        & (df["dd_from_20d_high"].between(-0.18, -0.04)) & (df["avm20"].between(0.85, 1.60))
        & (df["sw2_rk_t4"] <= 10) & (df["buyable_t1o"] == 1)
    )
    sub = df.loc[m_sample].iloc[::200].head(5)
    ad = pd.read_parquet(
        ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"],
        filters=[("date", "<=", pd.Timestamp("2025-12-31"))],
    )
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    cb, cs = calc_fee_rates(80.0)
    print("\n=== Spot-Check 5 Sample Trades vs a_daily ===")
    for _, r in sub.iterrows():
        sig_ti, j = int(r["sig_ti"]), int(r["j"])
        ent_t = sig_ti + 1
        ex_t, _, nr80, rsn = trace_swing_trade(px, j, ent_t, i1_cut, "D3", -0.01, cb, cs)
        tk = f"{r['code6']}.{'SH' if str(r['code6']).startswith(('6','9')) else 'SZ'}"
        d_in, d_out = str(px["dates"][ent_t]), str(px["dates"][ex_t])
        g_in = ad[(ad["ticker"] == tk) & (ad["ds"] == d_in)].iloc[0]
        g_out = ad[(ad["ticker"] == tk) & (ad["ds"] == d_out)].iloc[0]
        qr_in = (g_in["adj_close"] if pd.notna(g_in["adj_close"]) and g_in["adj_close"] > 0 else g_in["close"]) / g_in["close"]
        ao_raw = float(g_in["open"]) * float(qr_in)
        ac_raw = float(g_out["adj_close"] if pd.notna(g_out["adj_close"]) and g_out["adj_close"] > 0 else g_out["close"])
        nr_raw = (ac_raw * (1.0 - cs)) / (ao_raw * (1.0 + cb)) - 1.0
        print(f"  {r['code6']} {r['name']} sig={r['date']} in={d_in} out={d_out} ({rsn}): px_ret={nr80*100:+.4f}%, raw_ret={nr_raw*100:+.4f}%, diff={abs(nr80-nr_raw):.2e}")


def compute_all_exit_vecs(px: dict[str, Any], df: pd.DataFrame, i1_cut: int) -> dict[str, np.ndarray]:
    """Compute vectorized/traced 0bps gross & 80bps net returns for D1, D2, D3, D5, ASYM_D3, ASYM_D5."""
    n = len(df)
    ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
    jj = df["j"].to_numpy(np.int32)
    buy_ok = (df["buyable_t1o"].to_numpy(np.int8) == 1) & (ent_ti < i1_cut - 6)
    idxs = np.flatnonzero(buy_ok)
    ao, ac_ff, pac, ht, is_dt, sell_o = px["ao"], px["ac_ff"], px["pac"], px["ht"], px["is_dt"], px["sellable_open"]
    c_b80, c_s80 = calc_fee_rates(80.0)
    f80 = (1.0 - c_s80) / (1.0 + c_b80)

    out: dict[str, np.ndarray] = {}
    for mode in ("D1", "D2", "D3", "D5", "ASYM_D3", "ASYM_D5"):
        gross = np.full(n, np.nan, dtype=np.float64)
        base_h = {"D1": 1, "D2": 2, "D3": 3, "D5": 5, "ASYM_D3": 3, "ASYM_D5": 5}[mode]
        et = ent_ti[idxs]
        jv = jj[idxs]
        tgt = np.minimum(et + base_h, i1_cut)
        px_in = ao[et, jv].astype(np.float64)
        clean_close = ht[tgt, jv] & (~is_dt[tgt, jv]) & np.isfinite(ac_ff[tgt, jv]) & (ac_ff[tgt, jv] > 0)
        if not mode.startswith("ASYM_"):
            gross[idxs[clean_close]] = ac_ff[tgt[clean_close], jv[clean_close]].astype(np.float64) / px_in[clean_close] - 1.0
            for ii in idxs[~clean_close]:
                _, _, gr, _ = trace_swing_trade(px, int(jj[ii]), int(ent_ti[ii]), i1_cut, mode, -0.01, 0.0, 0.0)
                gross[ii] = gr
        else:
            n1 = et + 1
            n1_ok_op = ht[n1, jv] & np.isfinite(ao[n1, jv]) & (ao[n1, jv] > 0) & np.isfinite(pac[n1, jv]) & (pac[n1, jv] > 0)
            n1_op = np.where(n1_ok_op, ao[n1, jv] / np.maximum(pac[n1, jv], 1e-6) - 1.0, 0.0)
            trig = n1_ok_op & (n1_op < -0.01)
            fast_cut = trig & sell_o[n1, jv]
            hold_clean = (~trig) & clean_close
            gross[idxs[fast_cut]] = ao[n1[fast_cut], jv[fast_cut]].astype(np.float64) / px_in[fast_cut] - 1.0
            gross[idxs[hold_clean]] = ac_ff[tgt[hold_clean], jv[hold_clean]].astype(np.float64) / px_in[hold_clean] - 1.0
            need_trace = (~fast_cut) & (~hold_clean)
            for ii in idxs[need_trace]:
                _, _, gr, _ = trace_swing_trade(px, int(jj[ii]), int(ent_ti[ii]), i1_cut, mode, -0.01, 0.0, 0.0)
                gross[ii] = gr
        out[f"{mode}_g"] = gross
        out[f"{mode}_n80"] = (1.0 + gross) * f80 - 1.0
    return out


def quantile_scan(df: pd.DataFrame, ex: dict[str, np.ndarray], px: dict[str, Any]) -> None:
    dates = px["dates"]
    ent_d = dates[np.minimum(df["sig_ti"].to_numpy(np.int32) + 1, len(dates) - 1)]
    ex924 = ~((ent_d >= CUTOFF_924_LO) & (ent_d <= CUTOFF_924_HI))
    m_is = (ent_d >= "2021-01-04") & (ent_d <= "2023-12-31") & np.isfinite(ex["D3_g"])
    m_vl = (ent_d >= "2024-01-01") & (ent_d <= "2025-12-31") & ex924 & np.isfinite(ex["D3_g"])

    feats = [
        ("amt_pct_rk", df["amt_pct_rk"].to_numpy(np.float64)),
        ("fc_strict_pct_rk", df["fc_strict_pct_rk"].to_numpy(np.float64)),
        ("top50_pm_cnt", df["top50_pm_cnt"].to_numpy(np.float64)),
        ("fund_yoy_log", df["fund_yoy_log"].to_numpy(np.float64)),
        ("dist_ma20", df["dist_ma20"].to_numpy(np.float64)),
        ("dist_ma5", df["dist_ma5"].to_numpy(np.float64)),
        ("dd_from_20d_high", df["dd_from_20d_high"].to_numpy(np.float64)),
        ("ret_5d", df["ret_5d"].to_numpy(np.float64)),
        ("ret_20d", df["ret_20d"].to_numpy(np.float64)),
        ("avm20", df["avm20"].to_numpy(np.float64)),
        ("sw2_rk_t4", df["sw2_rk_t4"].fillna(999).to_numpy(np.float64)),
        ("sw2_rk_t2", df["sw2_rk_t2"].fillna(999).to_numpy(np.float64)),
        ("sw2_t4", df["sw2_t4"].fillna(50).to_numpy(np.float64)),
        ("t1_open_gap_pct", df["t1_open_gap_pct"].to_numpy(np.float64)),
        ("adv_pct", df["adv_pct"].fillna(50).to_numpy(np.float64)),
        ("zt_cnt_20d", df["zt_cnt_20d"].to_numpy(np.float64)),
    ]
    rows = []
    for nm, arr in feats:
        for wnm, wm in [("IS", m_is), ("VAL", m_vl)]:
            ok = wm & np.isfinite(arr)
            v = arr[ok]
            g1, g3, g5 = ex["D1_g"][ok] * 100.0, ex["D3_g"][ok] * 100.0, ex["D5_g"][ok] * 100.0
            try:
                bins = pd.qcut(v, 5, duplicates="drop")
            except Exception:
                continue
            tmp = pd.DataFrame({"b": bins, "g1": g1, "g3": g3, "g5": g5}).groupby("b", observed=True).agg(
                n=("g3", "size"), d1_g=("g1", "mean"), d3_g=("g3", "mean"), d5_g=("g5", "mean")
            )
            for b_lbl, rr in tmp.iterrows():
                rows.append({
                    "feat": nm, "win": wnm, "bin": str(b_lbl),
                    "n": int(rr["n"]), "d1_gross": round(float(rr["d1_g"]), 3),
                    "d3_gross": round(float(rr["d3_g"]), 3), "d5_gross": round(float(rr["d5_g"]), 3),
                })
    qdf = pd.DataFrame(rows)
    qdf.to_csv(OUT_DIR / "isval_quantile_scan.csv", index=False)
    print("\n=== Quintile Gross Return (%) Scan on Clean 20cm Mother Pool ===")
    for nm, _ in feats:
        sub = qdf[qdf["feat"] == nm]
        is_s = sub[sub["win"] == "IS"]
        vl_s = sub[sub["win"] == "VAL"]
        if len(is_s) and len(vl_s):
            print(f"{nm:<18s} | IS D3_gross Q1..Qk: {is_s['d3_gross'].tolist()} | VAL D3_gross Q1..Qk: {vl_s['d3_gross'].tolist()} | IS D5: {is_s['d5_gross'].tolist()} | VAL D5: {vl_s['d5_gross'].tolist()}")


def main() -> None:
    t0 = time.time()
    px, df, i1_cut = load_isval_data()
    verify_5_sample_trades(px, df, i1_cut)
    ex = compute_all_exit_vecs(px, df, i1_cut)
    quantile_scan(df, ex, px)

    # Compare all 6 exit modes on key Class B joint pools (gross and 80bps net)
    dates = px["dates"]
    ent_d = dates[np.minimum(df["sig_ti"].to_numpy(np.int32) + 1, len(dates) - 1)]
    ex924 = ~((ent_d >= CUTOFF_924_LO) & (ent_d <= CUTOFF_924_HI))
    m_is = (ent_d >= "2021-01-04") & (ent_d <= "2023-12-31")
    m_vl = (ent_d >= "2024-01-01") & (ent_d <= "2025-12-31") & ex924

    rk_amt = df["amt_pct_rk"].to_numpy(np.float64)
    fc_rk = df["fc_strict_pct_rk"].to_numpy(np.float64)
    fc_pit = df["fund_cnt_strict_pit"].to_numpy(np.float64)
    pm1 = df["top50_pm_cnt"].to_numpy(np.float64)
    mrg = df["margin_elig"].fillna(0).to_numpy(np.int8) == 1
    dm20 = df["dist_ma20"].to_numpy(np.float64)
    dd20 = df["dd_from_20d_high"].to_numpy(np.float64)
    avm = df["avm20"].to_numpy(np.float64)
    fvs = df["first_vol_surge"].to_numpy(np.int8) == 1
    sw2_rk4 = df["sw2_rk_t4"].fillna(999).to_numpy(np.float64)
    sw2_rk2 = df["sw2_rk_t2"].fillna(999).to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)

    pools = {
        "MOTHER_20CM": np.ones(len(df), dtype=bool),
        "CLASS_B_STRICT": (rk_amt >= 0.90) & (fc_rk >= 0.50) & (pm1 >= 1) & mrg & (dm20 >= -0.03) & (dm20 <= 0.08) & (dd20 >= -0.18) & (dd20 <= -0.04) & (avm >= 0.85) & (avm <= 1.60) & (~fvs) & ((sw2_rk4 <= 10) | (sw2_rk2 <= 10)),
        "CLASS_B_RAWFC5": (rk_amt >= 0.90) & (fc_pit >= 5) & (pm1 >= 1) & mrg & (dm20 >= -0.03) & (dm20 <= 0.08) & (dd20 >= -0.18) & (dd20 <= -0.04) & (avm >= 0.85) & (avm <= 1.60) & (~fvs) & (sw2_rk4 <= 10),
        "CLASS_B_GAP_M1P25": (rk_amt >= 0.90) & (fc_rk >= 0.50) & (pm1 >= 1) & mrg & (dm20 >= -0.03) & (dm20 <= 0.08) & (dd20 >= -0.18) & (dd20 <= -0.04) & (avm >= 0.85) & (avm <= 1.60) & (~fvs) & ((sw2_rk4 <= 10) | (sw2_rk2 <= 10)) & (gap >= -1.0) & (gap <= 2.5),
    }

    h_rows = []
    for pnm, pm in pools.items():
        for wnm, wm in [("IS", m_is), ("VAL", m_vl)]:
            m_use = pm & wm & np.isfinite(ex["D3_g"])
            rec = {"pool": pnm, "win": wnm, "n": int(m_use.sum())}
            for mode in ("D1", "D2", "D3", "D5", "ASYM_D3", "ASYM_D5"):
                rec[f"{mode}_g%"] = round(float(np.nanmean(ex[f"{mode}_g"][m_use]) * 100.0), 3)
                rec[f"{mode}_n80%"] = round(float(np.nanmean(ex[f"{mode}_n80"][m_use]) * 100.0), 3)
            h_rows.append(rec)
    hdf = pd.DataFrame(h_rows)
    hdf.to_csv(OUT_DIR / "isval_horizon_check.csv", index=False)
    print("\n=== Exit Horizon Gross & Net80bps Mean Return (%) on Key Class B Pools ===")
    print(hdf.to_string(index=False))
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
