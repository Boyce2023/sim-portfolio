"""Build strict-PIT 5.9Y daily panel for Mid-Board (3/4B) Wipeout vs Beta/Trend Seesaw Audit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/midboard_wipeout_vs_beta_seesaw_20261208"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_panel() -> pd.DataFrame:
    cols = [
        "date", "code6", "is_st", "board_type", "open", "high", "close",
        "pre_close", "ret", "open_ret", "amt_yi", "is_zt", "is_yizi",
        "streak", "fund_cnt", "top50_pm_cnt",
    ]
    sf = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet", columns=cols)
    sf = sf.sort_values(["code6", "date"]).reset_index(drop=True)

    # Strict causal T-1 fields & T+1 open for realistic D15 buy-open-to-next-open returns
    g = sf.groupby("code6", sort=False)
    sf["prev_date"] = g["date"].shift(1)
    sf["prev_streak"] = g["streak"].shift(1).fillna(0).astype("int16")
    sf["prev_is_st"] = g["is_st"].shift(1).fillna(False)
    sf["prev_amt"] = g["amt_yi"].shift(1).fillna(0.0)
    sf["prev_fc"] = g["fund_cnt"].shift(1).fillna(0)
    sf["prev_pm"] = g["top50_pm_cnt"].shift(1).fillna(0)
    sf["next_open"] = g["open"].shift(-1)
    sf["next_close"] = g["close"].shift(-1)
    sf["next_date"] = g["date"].shift(-1)

    dates = sorted(sf["date"].unique())
    d2i = {d: i for i, d in enumerate(dates)}
    sf["di"] = sf["date"].map(d2i)
    sf["pdi"] = sf["prev_date"].map(d2i)
    sf["ndi"] = sf["next_date"].map(d2i)
    # Require consecutive trading days for valid T-1 -> T -> T+1 transition
    ok_prev = (sf["di"] - sf["pdi"] == 1)
    ok_next = (sf["ndi"] - sf["di"] == 1)

    # 1. All-A equal-weight & Top-50 institutional mega-cap (selected causally on T-1)
    ew_ret = sf.groupby("date")["ret"].mean()
    mkt_amt = sf.groupby("date")["amt_yi"].sum()

    inst_pool = sf[ok_prev & (~sf["is_st"]) & (sf["prev_fc"] >= 30) & (sf["prev_pm"] >= 3)].copy()
    inst_pool["rk_amt"] = inst_pool.groupby("date")["prev_amt"].rank(ascending=False, method="first")
    top50 = inst_pool[inst_pool["rk_amt"] <= 50]
    top50_ret = top50.groupby("date")["ret"].mean()
    top50_amt_sh = top50.groupby("date")["amt_yi"].sum() / mkt_amt

    # 2. Mid-tier 3/4-board candidates (10cm non-ST, streak 3 or 4 on T-1)
    is10 = sf["board_type"].isin(["SH10", "SZ10"])
    c34 = sf[ok_prev & (~sf["is_st"]) & (~sf["prev_is_st"]) & is10 & (sf["prev_streak"].isin([3, 4]))].copy()
    c34["touch_zt"] = (c34["high"] / c34["pre_close"].clip(lower=1e-4) >= 1.095)
    c34["buyable"] = (~c34["is_yizi"]) & (c34["open_ret"] < 0.095) & (c34["open"] > 0)
    c34["ret_o2no"] = np.where(ok_next.loc[c34.index] & c34["buyable"] & (c34["next_open"] > 0),
                               c34["next_open"] / c34["open"] - 1.0, np.nan)
    c34["ret_o2nc"] = np.where(ok_next.loc[c34.index] & c34["buyable"] & (c34["next_close"] > 0),
                               c34["next_close"] / c34["open"] - 1.0, np.nan)

    agg34 = c34.groupby("date").agg(
        cand34_cnt=("code6", "count"),
        promo34_cnt=("is_zt", "sum"),
        touch34_cnt=("touch_zt", "sum"),
        buyable34_cnt=("buyable", "sum"),
        buyable34_promo=("is_zt", lambda s: int(s[c34.loc[s.index, "buyable"]].sum())),
        ret34_o2no=("ret_o2no", "mean"),
        ret34_o2nc=("ret_o2nc", "mean"),
    )

    # 3. CSI300 & Mainline reflexivity
    c3 = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet")
    dcol = "date" if "date" in c3.columns else c3.columns[0]
    ccol = "close" if "close" in c3.columns else [c for c in c3.columns if "close" in c.lower()][0]
    c3["date"] = pd.to_datetime(c3[dcol]).dt.strftime("%Y-%m-%d")
    c3 = c3.sort_values("date").drop_duplicates("date")
    c3["c3_ret"] = c3[ccol].pct_change()
    c3["c3_ma20"] = c3[ccol].rolling(20).mean()
    c3["c3_ma60"] = c3[ccol].rolling(60).mean()
    c3["c3_above_ma20"] = (c3[ccol] > c3["c3_ma20"]).astype(int)
    c3["reg_dual"] = ((c3[ccol] > c3["c3_ma20"]) & (c3[ccol] > c3["c3_ma60"])).astype(int)
    c3 = c3.set_index("date")[[ccol, "c3_ret", "c3_above_ma20", "reg_dual"]].rename(columns={ccol: "c3_close"})

    mr = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet",
                         columns=["trade_date", "theme_layer", "amt_surge_20d", "amt_share"])
    mr_sw = mr[mr["theme_layer"] == "SW2"] if "SW2" in mr["theme_layer"].unique() else mr
    mr_top = mr_sw.groupby("trade_date")["amt_surge_20d"].quantile(0.95).rename("mainline_surge_p95")

    panel = pd.DataFrame(index=dates)
    panel.index.name = "date"
    panel["ew_ret"] = ew_ret
    panel["mkt_amt"] = mkt_amt
    panel["top50_ret"] = top50_ret
    panel["top50_amt_sh"] = top50_amt_sh
    panel = panel.join(c3, how="left").join(agg34, how="left").join(mr_top, how="left")
    for c in ["cand34_cnt", "promo34_cnt", "touch34_cnt", "buyable34_cnt", "buyable34_promo"]:
        panel[c] = panel[c].fillna(0).astype(int)
    panel["promo34_rate"] = np.where(panel["cand34_cnt"] > 0, panel["promo34_cnt"] / panel["cand34_cnt"], np.nan)
    panel["bomb34_rate"] = np.where(panel["touch34_cnt"] > 0, (panel["touch34_cnt"] - panel["promo34_cnt"]) / panel["touch34_cnt"], np.nan)
    panel["scissor_1d"] = panel["c3_ret"] - panel["ew_ret"]
    panel["c3_r5"] = (1 + panel["c3_ret"]).rolling(5).apply(np.prod, raw=True) - 1
    panel["ew_r5"] = (1 + panel["ew_ret"]).rolling(5).apply(np.prod, raw=True) - 1
    panel["scissor_5d"] = panel["c3_r5"] - panel["ew_r5"]
    panel["top50_scissor_1d"] = panel["top50_ret"] - panel["ew_ret"]
    panel["top50_r5"] = (1 + panel["top50_ret"]).rolling(5).apply(np.prod, raw=True) - 1
    panel["top50_scissor_5d"] = panel["top50_r5"] - panel["ew_r5"]
    panel.to_parquet(OUT_DIR / "daily_seesaw_panel.parquet")
    print(f"Saved panel: {panel.shape}, {panel.index[0]} -> {panel.index[-1]}")
    return panel


if __name__ == "__main__":
    build_panel()
