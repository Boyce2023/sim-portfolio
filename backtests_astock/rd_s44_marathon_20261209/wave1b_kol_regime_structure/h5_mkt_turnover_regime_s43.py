#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""h5_mkt_turnover_regime_s43.py — H5 audit: T-1 market turnover regimes across all 10 S4.3 strategies & merged slot sim."""
from __future__ import annotations
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent.parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
for p in (OUT_DIR, SIM / "scripts", C_DIR, YF_DIR, ATT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _w1b_lib as lib  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


def build_mkt_regime_table() -> pd.DataFrame:
    sfc = pq.read_table(lib.SFC_PQ, columns=["date", "amt_yi"]).to_pandas()
    m = sfc.groupby("date", sort=True)["amt_yi"].sum().reset_index()
    m["mkt_t"] = m["amt_yi"] / 10000.0  # 万亿
    m["ma5"] = m["mkt_t"].rolling(5, min_periods=1).mean()
    m["ma60"] = m["mkt_t"].rolling(60, min_periods=20).mean()
    m["ma60_ratio"] = m["mkt_t"] / m["ma60"]
    m["ma5_60_ratio"] = m["ma5"] / m["ma60"]
    vals = m["mkt_t"].to_numpy(float)
    pct250 = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        if i >= 59:
            w = vals[max(0, i - 249):i + 1]
            pct250[i] = float(np.mean(w <= vals[i]))
    m["pct_250d"] = pct250
    return m.rename(columns={"date": "sig_date"})


def strat_regime_breakdown(df: pd.DataFrame, regime_col: str, buckets: list[tuple[str, float, float]]) -> pd.DataFrame:
    rows = []
    strats = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban",
              "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm", "s_fangong"]
    scopes = [("5Y(2021-2026)", "2021-01-01", "2026-12-08"), ("2Y(2025-2026)", "2025-01-01", "2026-12-08"),
              ("2021-2024", "2021-01-01", "2024-12-31"), ("2026", "2026-01-01", "2026-12-08")]
    for sc_nm, lo, hi in scopes:
        sub_sc = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)]
        for st in strats:
            g = sub_sc[sub_sc["strategy"] == st]
            if len(g) < 3:
                continue
            for b_nm, b_lo, b_hi in buckets:
                v = g[regime_col].to_numpy(float)
                gb = g[(v >= b_lo) & (v < b_hi)]
                if len(gb) == 0:
                    continue
                r80 = gb["ret_80"].to_numpy(float)
                r30 = gb["ret_30"].to_numpy(float)
                c3 = gb["c300_ret"].to_numpy(float)
                rows.append({
                    "scope": sc_nm, "regime_type": regime_col, "bucket": b_nm, "strategy": st,
                    "n": len(gb), "n_days": gb["buy_date"].nunique(),
                    "wr80": round(float((r80 > 0).mean() * 100), 1),
                    "avg80": round(float(r80.mean() * 100), 2),
                    "avg30": round(float(r30.mean() * 100), 2),
                    "ex300_pp": round(float((r80 - c3).mean() * 100), 2),
                    "big_loss_7_pct": round(float((r80 <= -0.07).mean() * 100), 1),
                    "big_loss_10_pct": round(float((r80 <= -0.10).mean() * 100), 1),
                })
    return pd.DataFrame(rows)


def summarize_80_30(r30: dict, r80: dict, lo: str, hi: str) -> dict:
    cal = r80["cal"]
    m = (cal >= lo) & (cal <= hi)
    dr80, dr30, c3 = r80["dr"][m], r30["dr"][m], r80["c300"][m]
    nav80 = np.cumprod(1.0 + dr80) if len(dr80) else np.array([1.0])
    nav30 = np.cumprod(1.0 + dr30) if len(dr30) else np.array([1.0])
    c3_nav = float(np.prod(1.0 + c3)) if len(c3) else 1.0
    pk80 = np.maximum.accumulate(np.concatenate([[1.0], nav80]))[1:]
    mdd80 = float(np.min(nav80 / pk80 - 1.0) * 100.0) if len(nav80) else 0.0
    t80 = r80["tdf"]
    ts = t80[(t80["buy_date"] >= lo) & (t80["buy_date"] <= hi)] if not t80.empty else t80
    rt = ts["net_ret"].to_numpy(float) if not ts.empty else np.array([])
    ex3_80 = float(np.prod(1.0 + np.sort(rt)[:-3])) if len(rt) > 3 else float(nav80[-1])
    yrs = max(len(dr80) / 242.0, 0.15)
    cagr80 = (float(nav80[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if len(nav80) else 0.0
    cal80 = cagr80 / max(abs(mdd80), 1.0)
    return {
        "n": int(len(rt)), "x80": round(float(nav80[-1]), 2), "x30": round(float(nav30[-1]), 2),
        "ex3_80": round(ex3_80, 2), "mdd80": round(mdd80, 2), "cal80": round(cal80, 2),
        "wr80": round(float((rt > 0).mean() * 100.0), 1) if len(rt) else 0.0,
        "ex300_80_pp": round((float(nav80[-1]) - c3_nav) * 100.0, 1),
    }


def make_regime_rank_fn(prio_map: dict, reg_by_buy_dt: dict, mode: str, thr: float, boost_prio: float = 4.8):
    base_fn = s2b.make_custom_rank_key(prio_map, "s4_default", None)
    ranglu = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
    def _rk(r: dict, dt: str = "", m=None) -> tuple:
        sid = str(r["sid"])
        if sid in ranglu and mode != "none":
            info = reg_by_buy_dt.get(str(r["buy_date"])[:10], {})
            val = info.get(mode, np.nan)
            if np.isfinite(val) and val >= thr:
                # Promote 20cm to boost_prio (e.g., 4.8 beats s_1to2=5.0, or 3.5 beats s_2to3=4.0)
                r2 = dict(r)
                pm2 = dict(prio_map)
                pm2[sid] = boost_prio
                return s2b.make_custom_rank_key(pm2, "s4_default", None)(r2, dt, m)
        return base_fn(r, dt, m)
    return _rk


def main() -> None:
    t0 = time.time()
    reg = build_mkt_regime_table()
    reg.to_csv(OUT_DIR / "h5_daily_mkt_turnover_regime.csv", index=False)
    att = pd.read_parquet(ATT_DIR / "unified_all11_attention_pit_full.parquet")
    df_u = att[att["is_pass"]].merge(reg[["sig_date", "mkt_t", "ma5", "ma60_ratio", "ma5_60_ratio", "pct_250d"]], on="sig_date", how="left")

    # 1. Stratified analysis across 5Y & 2Y (relative & absolute regimes)
    b_abs = [("<0.8T", 0.0, 0.8), ("0.8-1.5T", 0.8, 1.5), ("1.5-2.2T", 1.5, 2.2), (">=2.2T", 2.2, 99.0)]
    b_rel_ma = [("<0.85x", 0.0, 0.85), ("0.85-1.00x", 0.85, 1.00), ("1.00-1.15x", 1.00, 1.15), (">=1.15x", 1.15, 99.0)]
    b_pct = [("Q1(<25%)", 0.0, 0.25), ("Q2(25-50%)", 0.25, 0.50), ("Q3(50-75%)", 0.50, 0.75), ("Q4(>=75%)", 0.75, 1.01)]
    st_res = pd.concat([
        strat_regime_breakdown(df_u, "mkt_t", b_abs),
        strat_regime_breakdown(df_u, "ma60_ratio", b_rel_ma),
        strat_regime_breakdown(df_u, "pct_250d", b_pct),
    ], ignore_index=True)
    st_res.to_csv(OUT_DIR / "h5_stratified_regime_stats.csv", index=False)
    print(f"Saved stratified stats ({len(st_res)} rows) in {time.time()-t0:.1f}s")

    # 2. Exact S4.3 Live C2 single-slot merged simulation
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}
    d30 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), 8.0)
    d80 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), 8.0)
    # Attach T-1 regime to d30/d80 via sig_date = prev_m[buy_date]
    reg_m = reg.set_index("sig_date")[["mkt_t", "ma5", "ma60_ratio", "ma5_60_ratio", "pct_250d"]].to_dict("index")
    reg_buy = {bd: reg_m.get(sd, {}) for bd, sd in prev_m.items()}
    for d in (d30, d80):
        d["mkt_t"] = [reg_buy.get(str(x)[:10], {}).get("mkt_t", np.nan) for x in d["buy_date"]]
        d["ma60_ratio"] = [reg_buy.get(str(x)[:10], {}).get("ma60_ratio", np.nan) for x in d["buy_date"]]
        d["pct_250d"] = [reg_buy.get(str(x)[:10], {}).get("pct_250d", np.nan) for x in d["buy_date"]]

    ranglu_sids = {"s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11"}
    tests = [("BASE_S43_LIVE", None, None, "none", 0.0, 13.0)]
    for col, thrs in [("mkt_t", [1.3, 1.5, 1.7, 1.9]), ("ma60_ratio", [0.85, 0.90, 0.95, 1.00]), ("pct_250d", [0.25, 0.35, 0.50])]:
        for t in thrs:
            tests.append((f"Veto20cm_{col}<{t}", col, t, "none", 0.0, 13.0))
    for col, thrs in [("mkt_t", [2.0, 2.2, 2.5]), ("ma60_ratio", [1.05, 1.10, 1.15]), ("pct_250d", [0.65, 0.75])]:
        for t in thrs:
            for bp in (4.8, 3.5):
                tests.append((f"Boost20cm_{col}>={t}_p{bp}", col, None, col, t, bp))

    m_rows = []
    for nm, v_col, v_thr, b_col, b_thr, bp in tests:
        x30, x80 = d30.copy(), d80.copy()
        if v_col is not None:
            m30 = ~(x30["sid"].isin(ranglu_sids) & (x30[v_col] < v_thr))
            m80 = ~(x80["sid"].isin(ranglu_sids) & (x80[v_col] < v_thr))
            x30, x80 = x30[m30].reset_index(drop=True), x80[m80].reset_index(drop=True)
        rk_fn = make_regime_rank_fn(s4.S42_PRIO, reg_buy, b_col, b_thr, bp)
        r30, r80 = s2b.run_9strat_slot_sim(assets, x30, x80, rk_fn, lo_dt="2025-02-13", hi_dt="2026-12-03")
        s25 = summarize_80_30(r30, r80, "2025-02-13", "2025-12-31")
        s26a = summarize_80_30(r30, r80, "2026-01-01", "2026-09-30")
        s26b = summarize_80_30(r30, r80, "2026-10-15", "2026-12-03")
        s26 = summarize_80_30(r30, r80, "2026-01-01", "2026-12-03")
        sf = summarize_80_30(r30, r80, "2025-02-13", "2026-12-03")
        m_rows.append({
            "scheme": nm, "n25": s25["n"], "x80_25": s25["x80"], "mdd25": s25["mdd80"],
            "n26a": s26a["n"], "x80_26a": s26a["x80"], "n26b": s26b["n"], "x80_26b": s26b["x80"],
            "n26": s26["n"], "x80_26": s26["x80"], "ex3_26": s26["ex3_80"], "mdd26": s26["mdd80"], "wr26": s26["wr80"],
            "x80_2y": sf["x80"], "x30_2y": sf["x30"], "ex3_2y": sf["ex3_80"], "mdd_2y": sf["mdd80"], "cal_2y": sf["cal80"],
        })
    res_df = pd.DataFrame(m_rows)
    res_df.to_csv(OUT_DIR / "h5_s43_merged_regime_sim.csv", index=False)
    print(res_df.to_string(index=False))
    print(f"H5 Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
