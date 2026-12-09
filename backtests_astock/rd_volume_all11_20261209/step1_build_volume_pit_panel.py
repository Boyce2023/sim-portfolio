#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_volume_pit_panel.py — Build strictly-PIT 4-class volume panels for S4.3 all-11 + duli_4b + 5m morning audit."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
M5_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"


def build_all11_volume_pit(sfc: pd.DataFrame, mkt_amt: pd.Series, u_path: Path, out_name: str, cutoff: str = "2026-12-09") -> pd.DataFrame:
    u = pd.read_parquet(u_path)
    u = u[u["buy_date"] <= cutoff].copy().reset_index(drop=True)
    c6s = set(u["code6"].astype(str).str.zfill(6))
    sub = sfc[(sfc["date"] <= cutoff) & sfc["code6"].isin(c6s)].sort_values(["code6", "date"]).reset_index(drop=True)
    g = sub.groupby("code6", sort=False)
    sub["prev_amt_yi"] = g["amt_yi"].shift(1)
    sub["prev_turn_pct"] = g["turn_pct"].shift(1)
    sub["amt_5d_mean_incl"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=2).mean())
    sub["amt_5d_mean_ex"] = g["amt_yi"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    sub["amt_20d_mean_ex"] = g["amt_yi"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    sub["mkt_amt_yi"] = sub["date"].map(mkt_amt)

    keep_cols = [
        "date", "code6", "amt_yi", "prev_amt_yi", "turn_pct", "prev_turn_pct",
        "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi",
        "amt_20d_mean", "amt_20d_mean_ex", "amt_5d_mean_incl", "amt_5d_mean_ex",
        "turn_20d_mean", "mkt_amt_yi", "open_ret", "ret", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    ]
    m = u.merge(sub[keep_cols].drop_duplicates(["date", "code6"]), left_on=["sig_date", "code6"], right_on=["date", "code6"], how="left")
    m = m.drop(columns=["date"], errors="ignore")
    # Remove duplicate suffixes if real_free_mcap_yi already existed in u
    if "real_free_mcap_yi_y" in m.columns:
        m["real_free_mcap_yi"] = m["real_free_mcap_yi_y"].fillna(m.get("real_free_mcap_yi_x"))
        m = m.drop(columns=["real_free_mcap_yi_x", "real_free_mcap_yi_y"], errors="ignore")

    m["amt_mkt_bps"] = m["amt_yi"] / m["mkt_amt_yi"].replace(0, np.nan) * 10000.0
    m["real_turn"] = m["amt_yi"] / m["real_free_mcap_yi"].replace(0, np.nan) * 100.0
    m["turn_diff_pp"] = m["real_turn"] - m["turn_pct"]
    m["amt_ratio_20d"] = m["amt_yi"] / m["amt_20d_mean"].replace(0, np.nan)
    m["amt_ratio_20d_ex"] = m["amt_yi"] / m["amt_20d_mean_ex"].replace(0, np.nan)
    m["amt_ratio_5d_incl"] = m["amt_yi"] / m["amt_5d_mean_incl"].replace(0, np.nan)
    m["amt_ratio_5d_ex"] = m["amt_yi"] / m["amt_5d_mean_ex"].replace(0, np.nan)
    m["amt_ratio_1d"] = m["amt_yi"] / m["prev_amt_yi"].replace(0, np.nan)
    m["turn_ratio_20d"] = m["turn_pct"] / m["turn_20d_mean"].replace(0, np.nan)
    m.to_parquet(OUT_DIR / out_name, index=False)
    return m


def attach_5m_morning_audit(df: pd.DataFrame) -> pd.DataFrame:
    """For intraday buy_hhmm > 925, check pre-fill cumulative 5m amount strictly < buy_hhmm."""
    intra = df[df["is_pass"] & (df["buy_hhmm"] > 925) & (df["buy_date"] <= "2026-11-13")].copy()
    if intra.empty:
        return pd.DataFrame()
    pairs = set(zip(intra["code6"], intra["buy_date"]))
    m5 = pd.read_parquet(M5_PQ, columns=["c6", "date", "hhmm_int", "amount"])
    m5["c6"] = m5["c6"].astype(str).str.zfill(6)
    m5["date"] = m5["date"].astype(str).str[:10]
    m5 = m5[m5["c6"].isin(set(intra["code6"])) & m5["date"].isin(set(intra["buy_date"]))].copy()
    by_pair = {k: g for k, g in m5.groupby(["c6", "date"], sort=False)}
    morn_amts, first30_amts = [], []
    for r in intra.itertuples(index=False):
        g = by_pair.get((r.code6, r.buy_date))
        if g is None or g.empty:
            morn_amts.append(np.nan); first30_amts.append(np.nan); continue
        pre_amt = float(g.loc[g["hhmm_int"] < int(r.buy_hhmm), "amount"].sum()) / 1e8
        f30_amt = float(g.loc[g["hhmm_int"] <= 1000, "amount"].sum()) / 1e8
        morn_amts.append(pre_amt if pre_amt > 0 else np.nan)
        first30_amts.append(f30_amt if f30_amt > 0 else np.nan)
    intra["morn_prefill_amt_yi"] = morn_amts
    intra["morn_first30_amt_yi"] = first30_amts
    intra["morn_prefill_ratio_sig"] = intra["morn_prefill_amt_yi"] / intra["amt_yi"].replace(0, np.nan)
    intra["morn_f30_ratio_sig"] = intra["morn_first30_amt_yi"] / intra["amt_yi"].replace(0, np.nan)
    return intra


def build_duli4b_panel(sfc: pd.DataFrame, mkt_amt: pd.Series) -> pd.DataFrame:
    """Build 2021-2026 pure 4-board break-board panel (adjusted returns + exact 4-class T & T-1 volume)."""
    is_10 = sfc["code6"].str.startswith(("00", "60"))
    s10 = sfc[is_10].sort_values(["code6", "date"]).reset_index(drop=True)
    g = s10.groupby("code6", sort=False)
    for col, nm in [("streak", "prev_streak"), ("amt_yi", "prev_amt_yi"), ("turn_pct", "prev_turn_pct"),
                    ("real_free_mcap_yi", "prev_rfm"), ("amt_20d_mean", "prev_amt20")]:
        s10[nm] = g[col].shift(1)
    s10["amt_5d_ex"] = g["amt_yi"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    s10["amt_20d_ex"] = g["amt_yi"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())

    # Future qfq adjusted returns (T+1..T+4) strictly for outcome evaluation
    for k in (1, 2, 3, 4):
        s10[f"fwd{k}_adj_c"] = g["adj_close"].shift(-k)
        s10[f"fwd{k}_zt"] = g["is_zt"].shift(-k)
        s10[f"fwd{k}_dt"] = g["is_dt"].shift(-k)
    s10["fwd1_adj_hi"] = g["high"].shift(-1) / g["qfq_factor"].shift(-1).replace(0, np.nan)
    s10["fwd1_adj_op"] = g["open"].shift(-1) / g["qfq_factor"].shift(-1).replace(0, np.nan)

    sub = s10[
        (~s10["is_st"]) & (s10["prev_streak"] == 4) & (~s10["is_zt"]) & (~s10["is_dt"])
        & (s10["zdjk_active"] == 0) & (s10["halt_10d"] == 0) & s10["fwd1_adj_c"].notna()
    ].copy()
    sub["op_ret"] = sub["open_ret"] * 100.0
    sub["hi_ret"] = (sub["high"] / sub["pre_close"] - 1.0) * 100.0
    sub["cl_ret"] = sub["ret"] * 100.0
    sub["mkt_amt_yi"] = sub["date"].map(mkt_amt)
    sub["real_turn"] = sub["amt_yi"] / sub["real_free_mcap_yi"].replace(0, np.nan) * 100.0
    sub["prev_real_turn"] = sub["prev_amt_yi"] / sub["prev_rfm"].replace(0, np.nan) * 100.0
    sub["amt_ratio_20d"] = sub["amt_yi"] / sub["amt_20d_mean"].replace(0, np.nan)
    sub["amt_ratio_20d_ex"] = sub["amt_yi"] / sub["amt_20d_ex"].replace(0, np.nan)
    sub["amt_ratio_5d_ex"] = sub["amt_yi"] / sub["amt_5d_ex"].replace(0, np.nan)
    sub["amt_ratio_1d"] = sub["amt_yi"] / sub["prev_amt_yi"].replace(0, np.nan)

    # Outcomes (net of 0.15% round-trip friction to align with duli_4b_v1_spec, plus 0.30% check)
    sub["t1_cl_ret"] = (sub["fwd1_adj_c"] / sub["adj_close"] - 1.0) * 100.0
    sub["t1_hi_ret"] = (sub["fwd1_adj_hi"] / sub["adj_close"] - 1.0) * 100.0
    sub["t1_op_ret"] = (sub["fwd1_adj_op"] / sub["adj_close"] - 1.0) * 100.0
    # ZT ride proxy up to D4 (if T+1 ZT hold until non-ZT <= D4; if DT wait up to D4)
    ride_rets = []
    for r in sub.itertuples(index=False):
        exit_ac = r.fwd1_adj_c
        if bool(r.fwd1_zt) or bool(r.fwd1_dt):
            for k in (2, 3, 4):
                ac_k = getattr(r, f"fwd{k}_adj_c")
                zt_k = getattr(r, f"fwd{k}_zt")
                dt_k = getattr(r, f"fwd{k}_dt")
                if pd.isna(ac_k):
                    break
                exit_ac = ac_k
                if (not bool(zt_k)) and (not bool(dt_k)):
                    break
        ride_rets.append((exit_ac / r.adj_close - 1.0 - 0.0015) * 100.0)
    sub["zt_ride_net15"] = ride_rets
    sub["t1_net30"] = sub["t1_cl_ret"] - 0.30
    sub.to_parquet(OUT_DIR / "duli_4b_volume_pit.parquet", index=False)
    return sub


def main() -> None:
    t0 = time.time()
    cols = [
        "date", "code6", "name", "is_st", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "open_ret", "ret", "amt_yi", "turn_pct", "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi",
        "amt_20d_mean", "turn_20d_mean", "is_zt", "is_yizi", "is_dt", "streak",
        "zdjk_active", "halt_10d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    mkt_amt = sfc.groupby("date", sort=False)["amt_yi"].sum()

    m_full = build_all11_volume_pit(sfc, mkt_amt, ATT_DIR / "unified_all11_attention_pit_full.parquet", "unified_all11_volume_pit.parquet", "2026-12-09")
    m_trunc = build_all11_volume_pit(sfc, mkt_amt, ATT_DIR / "unified_all11_attention_pit_trunc_20241231.parquet", "unified_all11_volume_pit_trunc2024.parquet", "2024-12-31")

    # Zero-drift truncation check
    f24 = m_full[m_full["buy_date"] <= "2024-12-31"].sort_values(["strategy", "buy_date", "code6"]).reset_index(drop=True)
    t24 = m_trunc.sort_values(["strategy", "buy_date", "code6"]).reset_index(drop=True)
    assert len(f24) == len(t24), f"Row mismatch: {len(f24)} vs {len(t24)}"
    vcols = ["amt_yi", "real_turn", "turn_pct", "amt_ratio_20d", "amt_ratio_5d_ex", "amt_ratio_1d", "amt_mkt_bps"]
    max_drifts = {}
    for c in vcols:
        a = pd.to_numeric(f24[c], errors="coerce").to_numpy(float)
        b = pd.to_numeric(t24[c], errors="coerce").to_numpy(float)
        d = np.nanmax(np.abs(np.where(np.isnan(a) & np.isnan(b), 0.0, a - b)))
        if d > 1e-6 or np.isnan(d):
            max_drifts[c] = float(d)
    print(f"PIT 2024-12-31 trunc check (n={len(f24)}): {'ZERO_DRIFT PASS' if not max_drifts else max_drifts}")

    intra = attach_5m_morning_audit(m_full)
    if not intra.empty:
        intra.to_parquet(OUT_DIR / "intraday_5m_morning_audit.parquet", index=False)
        print(f"5m morning pre-fill audit rows={len(intra)} | valid_prefill={intra['morn_prefill_amt_yi'].notna().sum()}")

    d4 = build_duli4b_panel(sfc, mkt_amt)
    print(f"duli_4b_volume_pit rows={len(d4)} (2025={sum(d4['date'].str[:4]=='2025')}, 2026={sum(d4['date'].str[:4]=='2026')}, Oct15+={sum(d4['date']>='2026-10-15')})")
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
