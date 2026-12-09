"""Build strict-PIT 2021-01-04 -> 2026-12-08 daily panel for Seesaw B-End Joint Audit."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SF_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
DP_PQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
EV_PQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet"
ETF_PQ = ROOT / "sim-portfolio/backtests_astock2/rd050_etf_auction_6strat_20261127/etf_pit_daily.parquet"
OLD_PQ = ROOT / "sim-portfolio/backtests_astock2/midboard_wipeout_vs_beta_seesaw_20261208/daily_seesaw_panel.parquet"


def build_panel(cutoff: str | None = None) -> pd.DataFrame:
    cols = [
        "date", "code6", "is_st", "board_type", "open", "high", "close",
        "pre_close", "adj_close", "ret", "open_ret", "amt_yi", "is_zt", "is_yizi",
        "streak", "fund_cnt", "top50_pm_cnt",
    ]
    filters = [("date", "<=", cutoff)] if cutoff else None
    sf = pd.read_parquet(SF_PQ, columns=cols, filters=filters)
    sf = sf.sort_values(["code6", "date"]).reset_index(drop=True)

    g = sf.groupby("code6", sort=False)
    sf["prev_date"] = g["date"].shift(1)
    sf["prev_streak"] = g["streak"].shift(1).fillna(0).astype("int16")
    sf["prev_is_st"] = g["is_st"].shift(1).fillna(False).astype(bool)
    sf["prev_amt"] = g["amt_yi"].shift(1).fillna(0.0)
    sf["prev_fc"] = g["fund_cnt"].shift(1).fillna(0)
    sf["prev_pm"] = g["top50_pm_cnt"].shift(1).fillna(0)

    dates = sorted(sf["date"].unique())
    d2i = {d: i for i, d in enumerate(dates)}
    sf["di"] = sf["date"].map(d2i)
    sf["pdi"] = sf["prev_date"].map(d2i)
    ok_prev = (sf["di"] - sf["pdi"] == 1)

    ew_ret = sf.groupby("date")["ret"].mean()
    mkt_amt = sf.groupby("date")["amt_yi"].sum()

    inst = sf[ok_prev & (~sf["is_st"]) & (sf["prev_fc"] >= 30) & (sf["prev_pm"] >= 3)].copy()
    inst["rk_amt"] = inst.groupby("date")["prev_amt"].rank(ascending=False, method="first")
    top50 = inst[inst["rk_amt"] <= 50]
    top50_ret = top50.groupby("date")["ret"].mean()
    top50_amt_sh = top50.groupby("date")["amt_yi"].sum() / mkt_amt

    is10 = sf["board_type"].isin(["SH10", "SZ10"])
    c34 = sf[ok_prev & (~sf["is_st"]) & (~sf["prev_is_st"]) & is10 & (sf["prev_streak"].isin([3, 4]))].copy()
    c34["touch_zt"] = c34["high"] / c34["pre_close"].clip(lower=1e-4) >= 1.095
    c34["buyable"] = (~c34["is_yizi"]) & (c34["open_ret"] < 0.095) & (c34["open"] > 0)
    agg34 = c34.groupby("date").agg(
        cand34_cnt=("code6", "count"),
        promo34_cnt=("is_zt", "sum"),
        touch34_cnt=("touch_zt", "sum"),
        buyable34_cnt=("buyable", "sum"),
        buyable34_promo=("is_zt", lambda s: int(s[c34.loc[s.index, "buyable"]].sum())),
    )

    dp = pd.read_parquet(DP_PQ)
    dp = dp[dp["date"] >= "2021-01-01"].copy()
    if cutoff:
        dp = dp[dp["date"] <= cutoff].copy()
    dp = dp.sort_values("date").drop_duplicates("date").set_index("date")

    panel = pd.DataFrame(index=dates)
    panel.index.name = "date"
    panel["ew_ret"] = ew_ret
    panel["mkt_amt"] = mkt_amt
    panel["top50_ret"] = top50_ret
    panel["top50_amt_sh"] = top50_amt_sh
    panel["top50_amt_sh_q75_120d"] = panel["top50_amt_sh"].rolling(120, min_periods=40).quantile(0.75)

    dp_cols = [
        "csi300_open", "csi300_close", "csi300_cc_ret",
        "csi1000_open", "csi1000_close", "csi1000_cc_ret",
        "sse50_open", "sse50_close", "sse50_cc_ret",
        "up_ratio", "ew_cc_ret", "amount_ratio_20d", "bench_dd_60d", "bench_dd_250d",
        "etf_nt_weighted_flow_yi", "etf_nt_weighted_flow_5d_yi", "etf_amt_spike_20d",
        "etf22_amt_spike", "core10_amt_spike", "v3_score_live", "v3_score_eod",
    ]
    panel = panel.join(dp[dp_cols], how="left").join(agg34, how="left")
    panel["c3_ret"] = panel["csi300_cc_ret"]
    panel["c3_close"] = panel["csi300_close"]
    panel["c3_ma20"] = panel["csi300_close"].rolling(20, min_periods=20).mean()
    panel["c3_ma60"] = panel["csi300_close"].rolling(60, min_periods=60).mean()
    panel["c1k_ma20"] = panel["csi1000_close"].rolling(20, min_periods=20).mean()
    panel["c1k_dd60"] = panel["csi1000_close"] / panel["csi1000_close"].rolling(60, min_periods=10).max() - 1.0
    panel["ew_dd20_dp"] = (1.0 + panel["ew_ret"].fillna(0.0)).cumprod()
    panel["ew_dd20_dp"] = panel["ew_dd20_dp"] / panel["ew_dd20_dp"].rolling(20, min_periods=5).max() - 1.0

    for c in ["cand34_cnt", "promo34_cnt", "touch34_cnt", "buyable34_cnt", "buyable34_promo"]:
        panel[c] = panel[c].fillna(0).astype(int)
    panel["promo34_rate"] = np.where(panel["cand34_cnt"] > 0, panel["promo34_cnt"] / panel["cand34_cnt"], np.nan)
    panel["bomb34_rate"] = np.where(panel["touch34_cnt"] > 0, (panel["touch34_cnt"] - panel["promo34_cnt"]) / panel["touch34_cnt"], np.nan)
    panel["etf_spk_max"] = np.maximum(panel["etf_amt_spike_20d"].fillna(0.0), panel["etf22_amt_spike"].fillna(0.0))

    ev = pd.read_parquet(EV_PQ, columns=["event_date", "tradable_date", "market_rescue_signal"])
    ev = ev[ev["tradable_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")].copy()
    if cutoff:
        ev = ev[(ev["tradable_date"].astype(str) <= cutoff) & (ev["event_date"].astype(str) <= cutoff)]
    p2_dates = set(ev.loc[ev["market_rescue_signal"] == 2, "tradable_date"].astype(str))
    panel["p2_day"] = panel.index.isin(p2_dates).astype(int)
    panel["p2_5td"] = panel["p2_day"].rolling(6, min_periods=1).max().fillna(0).astype(int)

    # ETF 510300 & 512100 open/close up to 2026-11-26
    etf = pd.read_parquet(ETF_PQ, columns=["dt", "code", "open_qfq", "close_qfq"])
    if cutoff:
        etf = etf[etf["dt"] <= cutoff]
    for code, tag in [("510300", "etf300"), ("512100", "etf1000")]:
        sub = etf[etf["code"] == code].drop_duplicates("dt").set_index("dt").sort_index()
        panel[f"{tag}_open"] = sub["open_qfq"]
        panel[f"{tag}_close"] = sub["close_qfq"]

    if cutoff is None:
        panel.to_parquet(OUT_DIR / "joint_daily_panel.parquet")
        old = pd.read_parquet(OLD_PQ)
        common = [d for d in panel.index.intersection(old.index) if d <= "2026-12-02"]
        assert (panel.loc[common, "cand34_cnt"] == old.loc[common, "cand34_cnt"]).all()
        assert (panel.loc[common, "promo34_cnt"] == old.loc[common, "promo34_cnt"]).all()
        assert np.nanmax(np.abs(panel.loc[common, "c3_ret"] - old.loc[common, "c3_ret"])) < 1e-12
        print(f"Saved joint_daily_panel.parquet: {panel.shape}, {panel.index[0]} -> {panel.index[-1]}, parity OK.")
    return panel


if __name__ == "__main__":
    build_panel()
