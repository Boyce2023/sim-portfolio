#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 3a: Enrich 64 complete weeks with strict PIT sig_date features, tradable returns, CSI300 & S4.3 overlap."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_danghongburang_20261209"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
PB_PQ = SIM / "data/v3_deps/policy_bottom_daily_pit_2016_2026.parquet"
IDX_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
ZSXQ_FEAT_PQ = SIM / "data/feature_store/zsxq_stock_pit_features.parquet"
MR_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
U11_PQ = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209/unified_all11_attention_pit_full.parquet"

sys.path.insert(0, str(SIM / "scripts"))
sys.path.insert(0, str(SIM / "backtests_astock2/v4_wave0_data_builders"))
import astock_attention_pit_helper as ah  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402


def build_csi300_map() -> dict[str, float]:
    pb = pd.read_parquet(PB_PQ, columns=["date", "csi300_close"])
    pb["date"] = pb["date"].astype(str).str[:10]
    m = dict(zip(pb["date"], pb["csi300_close"].astype(float)))
    idx = json.load(open(IDX_JSON))["sh000300"]
    for dt, val in idx.items():
        if dt not in m:
            m[dt] = float(val)
    return m


def sim_exits_for_pick(sub: pd.DataFrame, all_dates: list[str], g_full: pd.DataFrame, entry_date: str, week_end: str) -> dict:
    """Compute realistic buyable flag + 4 tradable exit returns (gross) with limit-down exit roll."""
    pos = sub[sub["date"] >= entry_date].sort_values("date")
    if pos.empty or pos.iloc[0]["date"] != entry_date:
        return {"has_buy_bar": False}
    b0 = pos.iloc[0]
    yizi = bool(b0["is_yizi"]) if pd.notna(b0["is_yizi"]) else False
    open_lu = bool(pd.notna(b0["open_ret"]) and b0["open_ret"] >= (0.194 if str(b0["code6"]).startswith(("30", "688", "689")) else 0.094))
    ao0 = float(b0["ao"])
    if not (ao0 > 0):
        return {"has_buy_bar": False}

    # Helper to execute sell on target date idx in g_full (deferring if locked limit-down)
    gf = g_full[g_full["date"] >= entry_date].sort_values("date").reset_index(drop=True)
    def sell_at_idx(k: int) -> tuple[float, str]:
        k = min(k, len(gf) - 1)
        while k < len(gf) - 1:
            row = gf.iloc[k]
            is_dt = bool(row["is_dt"]) if pd.notna(row["is_dt"]) else False
            locked_dt = is_dt and (abs(float(row["high"]) - float(row["low"])) <= 1e-4)
            if not locked_dt:
                break
            k += 1
        return float(gf.iloc[k]["ac"]) / ao0 - 1.0, str(gf.iloc[k]["date"])

    # E1: week_end close
    fri_rows = gf[gf["date"] <= week_end]
    k_fri = len(fri_rows) - 1
    e1_ret, e1_dt = sell_at_idx(k_fri)
    # E2: T+1 close
    e2_ret, e2_dt = sell_at_idx(1) if len(gf) >= 2 else (e1_ret, e1_dt)
    # E3: T+2 close
    e3_ret, e3_dt = sell_at_idx(2) if len(gf) >= 3 else (e1_ret, e1_dt)

    # E4a: Causal daily close TP>=8% or SL<=-5% or drawdown 3pp from peak>=5%
    e4_ret, e4_dt = e1_ret, e1_dt
    peak_c = float(b0["ac"]) / ao0 - 1.0
    for k in range(1, k_fri + 1):
        cr = float(gf.iloc[k]["ac"]) / ao0 - 1.0
        if cr >= 0.08 or cr <= -0.05 or (peak_c >= 0.05 and cr <= peak_c - 0.03):
            e4_ret, e4_dt = sell_at_idx(k)
            break
        peak_c = max(peak_c, cr)

    # E4b: Conservative intraday bracket (+8% TP / -5% SL on T+1..week_end, worst-case SL first if both hit same day)
    e4i_ret, e4i_dt = e1_ret, e1_dt
    for k in range(1, k_fri + 1):
        row = gf.iloc[k]
        or_k = float(row["ao"]) / ao0 - 1.0
        hr_k = float(row["ah"]) / ao0 - 1.0
        lr_k = float(row["al"]) / ao0 - 1.0
        is_dt = bool(row["is_dt"]) if pd.notna(row["is_dt"]) else False
        locked_dt = is_dt and (abs(float(row["high"]) - float(row["low"])) <= 1e-4)
        if locked_dt:
            continue
        if or_k >= 0.08 or or_k <= -0.05:
            e4i_ret, e4i_dt = or_k, str(row["date"])
            break
        if lr_k <= -0.05:
            e4i_ret, e4i_dt = -0.05, str(row["date"])
            break
        if hr_k >= 0.08:
            e4i_ret, e4i_dt = 0.08, str(row["date"])
            break

    return {
        "has_buy_bar": True, "is_yizi_buy": yizi, "is_open_lu": open_lu,
        "buy_open_ret": float(b0["open_ret"]) if pd.notna(b0["open_ret"]) else np.nan,
        "buy_intraday_ret": float(b0["ac"]) / ao0 - 1.0,
        "e1_gross": e1_ret, "e1_exit": e1_dt,
        "e2_gross": e2_ret, "e2_exit": e2_dt,
        "e3_gross": e3_ret, "e3_exit": e3_dt,
        "e4_gross": e4_ret, "e4_exit": e4_dt,
        "e4i_gross": e4i_ret, "e4i_exit": e4i_dt,
    }

def load_all_prices(codes: set[str]):
    cols = ["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
            "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
            "ret_5d", "ret_20d", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "lhb_inst_net_yi",
            "zdjk_active", "fund_cnt_strict_pit"]
    sfc = pq.read_table(SFC_PQ, columns=cols, filters=[("date", ">=", "2022-12-01")]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    all_dates = sorted(sfc["date"].unique())
    # Market-wide equal-weight open_ret & intraday_ret per day for TV broadcast effect baseline
    mkt_daily = sfc.groupby("date")[["open_ret", "intraday_ret", "ret"]].mean().rename(
        columns={"open_ret": "mkt_ew_open_ret", "intraday_ret": "mkt_ew_intraday_ret", "ret": "mkt_ew_ret"}
    )
    sfc_sub = sfc[sfc["code6"].isin(codes)].copy()
    del sfc
    sfc_sub["ao"] = sfc_sub["open"] / sfc_sub["qfq_factor"]
    sfc_sub["ah"] = sfc_sub["high"] / sfc_sub["qfq_factor"]
    sfc_sub["al"] = sfc_sub["low"] / sfc_sub["qfq_factor"]
    sfc_sub["ac"] = sfc_sub["close"] / sfc_sub["qfq_factor"]

    # Supplement missing dates from a_daily (e.g. 689009 pre-2026-09)
    ad = pq.read_table(AD_PQ, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"],
                       filters=[("date", ">=", pd.Timestamp("2022-12-01"))]).to_pandas()
    ad["date"] = ad["date"].astype(str).str[:10]
    ad["code6"] = ad["ticker"].astype(str).str[:6].str.zfill(6)
    ad = ad[ad["code6"].isin(codes)].copy().sort_values(["code6", "date"])
    ad["qfq_factor"] = ad["qfq_factor"].fillna(ad["close"] / ad["adj_close"]).fillna(1.0)
    ad["ao"] = ad["open"] / ad["qfq_factor"]
    ad["ah"] = ad["high"] / ad["qfq_factor"]
    ad["al"] = ad["low"] / ad["qfq_factor"]
    ad["ac"] = ad["close"] / ad["qfq_factor"]
    ad["pac"] = ad.groupby("code6")["ac"].shift(1)
    ad["ret"] = ad["ac"] / ad["pac"] - 1.0
    ad["open_ret"] = ad["ao"] / ad["pac"] - 1.0
    ad["intraday_ret"] = ad["ac"] / ad["ao"] - 1.0
    ad["is_yizi"] = (ad["open"] == ad["low"]) & (ad["open"] == ad["high"]) & (ad["open_ret"] >= 0.04)
    ad["is_dt"] = (ad["close"] / ad["pac"] - 1.0 <= -0.095) & (ad["close"] == ad["low"])
    existing = set(zip(sfc_sub["date"], sfc_sub["code6"]))
    ad_extra = ad[~ad.apply(lambda r: (r["date"], r["code6"]) in existing, axis=1)].copy()
    panel = pd.concat([sfc_sub, ad_extra], ignore_index=True).sort_values(["code6", "date"]).reset_index(drop=True)
    return panel, mkt_daily, all_dates


def attach_pit_features(df: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # 1. SFC sig_date features
    sig_cols = ["date", "code6", "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
                "ret_5d", "ret_20d", "is_zt", "streak", "zt_cnt_20d", "lhb_inst_net_yi", "zdjk_active", "fund_cnt_strict_pit"]
    sp = panel[sig_cols].drop_duplicates(["date", "code6"]).rename(columns={
        c: f"sig_{c}" for c in sig_cols if c not in ("date", "code6")
    })
    out = out.merge(sp, left_on=["sig_date", "code6"], right_on=["date", "code6"], how="left").drop(columns=["date"], errors="ignore")

    # 2. C2 Attention (strictly via astock_attention_pit_helper per sig_date)
    c2_rows = []
    for sd, g in out[out["code6"].notna() & out["sig_date"].notna()].groupby("sig_date"):
        codes = set(g["code6"].astype(str))
        sv_m = ah.load_2to3_survey_org60(sd, codes)
        l2_m = ah.load_l2_attention_pit(sd, codes)
        for c6 in codes:
            d = l2_m.get(c6, {})
            c2_rows.append({
                "sig_date": sd, "code6": c6, "c2_sv_org_60d": sv_m.get(c6, 0),
                "c2_fund_same_chg": d.get("fund_same_chg", 0.0),
                "c2_hn_chg_pct": d.get("hn_chg_pct", 0.0),
                "c2_brok_orgs90": d.get("brok_orgs90", 0.0),
            })
    if c2_rows:
        out = out.merge(pd.DataFrame(c2_rows), on=["sig_date", "code6"], how="left")

    # 3. ZSXQ stock PIT features (sig_date)
    target_c6 = set(out["code6"].dropna().astype(str))
    zf = pq.read_table(ZSXQ_FEAT_PQ, columns=["trade_date", "code6", "eod_indep_cnt", "eod_focused_indep_cnt", "eod_all_z60"]).to_pandas()
    zf["trade_date"] = zf["trade_date"].astype(str).str[:10]
    zf["code6"] = zf["code6"].astype(str).str.zfill(6)
    zf = zf[zf["code6"].isin(target_c6)].rename(columns={
        "eod_indep_cnt": "zsxq_indep_cnt", "eod_focused_indep_cnt": "zsxq_foc_cnt", "eod_all_z60": "zsxq_z60"
    })
    out = out.merge(zf, left_on=["sig_date", "code6"], right_on=["trade_date", "code6"], how="left").drop(columns=["trade_date"], errors="ignore")

    # 4. SW2 & Mainline Table 2 on sig_date
    _, sw2_to_sw1, sw2_hist = td.load_pit_sw2_table("2026-12-09")
    out["sw2"] = [td.resolve_stock_sw2_asof(sw2_hist, str(c), str(sd)) if pd.notna(c) and pd.notna(sd) else None
                  for c, sd in zip(out["code6"], out["sig_date"])]
    out["sw1"] = out["sw2"].map(sw2_to_sw1)
    mr = pq.read_table(MR_PQ, columns=["trade_date", "theme_layer", "theme_name", "score_track1_info", "score_track2_money",
                                        "score_track3_static", "score_track4_reflex", "quadrant", "amt_share", "F_zt_breadth_2d"],
                       filters=[("theme_layer", "==", "SW2"), ("trade_date", ">=", "2022-12-01")]).to_pandas()
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr = mr.drop(columns=["theme_layer"]).rename(columns={
        "score_track1_info": "mr_t1_info", "score_track2_money": "mr_t2_money",
        "score_track3_static": "mr_t3_static", "score_track4_reflex": "mr_t4_reflex",
        "quadrant": "mr_quadrant", "amt_share": "mr_amt_share", "F_zt_breadth_2d": "mr_zt_breadth_2d"
    })
    out = out.merge(mr, left_on=["sig_date", "sw2"], right_on=["trade_date", "theme_name"], how="left").drop(columns=["trade_date", "theme_name"], errors="ignore")

    # 5. S4.3 Unified 11-strategy overlap (exact sig_date/buy_date AND same-week [sig_date-4d..buy_date])
    u11 = pd.read_parquet(U11_PQ, columns=["strategy", "buy_date", "sig_date", "code6", "base_score", "is_pass", "ret_30"])
    u11["code6"] = u11["code6"].astype(str).str.zfill(6)
    u11["sig_date"] = u11["sig_date"].astype(str).str[:10]
    u11["buy_date"] = u11["buy_date"].astype(str).str[:10]
    u_by_c = {c: g for c, g in u11.groupby("code6")}
    s43_exact, s43_wk, s43_strats, s43_pass, s43_score = [], [], [], [], []
    for r in out.itertuples():
        g = u_by_c.get(str(r.code6)) if pd.notna(r.code6) else None
        if g is None or pd.isna(r.sig_date):
            s43_exact.append(False); s43_wk.append(False); s43_strats.append(""); s43_pass.append(False); s43_score.append(np.nan)
            continue
        m_ex = g[(g["sig_date"] == r.sig_date) | (g["buy_date"] == r.buy_date)]
        sd_lo = (pd.Timestamp(r.sig_date) - pd.Timedelta(days=4)).strftime("%Y-%m-%d")
        m_wk = g[(g["buy_date"] >= sd_lo) & (g["buy_date"] <= r.week_end)]
        s43_exact.append(not m_ex.empty)
        s43_wk.append(not m_wk.empty)
        ref = m_ex if not m_ex.empty else m_wk
        s43_strats.append(",".join(sorted(ref["strategy"].unique())) if not ref.empty else "")
        s43_pass.append(bool(ref["is_pass"].any()) if not ref.empty else False)
        s43_score.append(float(ref["base_score"].max()) if not ref.empty else np.nan)
    out["in_s43_exact"] = s43_exact
    out["in_s43_week"] = s43_wk
    out["s43_strategies"] = s43_strats
    out["s43_is_pass"] = s43_pass
    out["s43_base_score"] = s43_score
    return out

def process_subset(df_in: pd.DataFrame, panel: pd.DataFrame, mkt_daily: pd.DataFrame, all_dates: list[str], c300: dict[str, float]) -> pd.DataFrame:
    d = df_in.copy()
    d["code6"] = d["code6"].apply(lambda x: str(int(float(x))).zfill(6) if pd.notna(x) else None)
    d2i = {dt: i for i, dt in enumerate(all_dates)}
    by_c = {c: g for c, g in panel.groupby("code6")}

    rec_rows = []
    for r in d.itertuples():
        ws, we = str(r.week_start), str(r.week_end)
        wk_days = [dt for dt in all_dates if ws <= dt <= we]
        buy_dt = wk_days[0] if wk_days else ws
        sig_dt = all_dates[d2i[buy_dt] - 1] if buy_dt in d2i and d2i[buy_dt] > 0 else None
        era_dt = wk_days[1] if (we <= "2024-04-15" and len(wk_days) >= 3) else buy_dt

        base_info = {
            "buy_date": buy_dt, "sig_date": sig_dt, "era_buy_date": era_dt,
            "has_buy_bar": False, "is_yizi_buy": False, "is_open_lu": False,
            "buy_open_ret": np.nan, "buy_intraday_ret": np.nan,
            "e1_gross": np.nan, "e2_gross": np.nan, "e3_gross": np.nan, "e4_gross": np.nan, "e4i_gross": np.nan,
            "e1_exit": None, "e2_exit": None, "e3_exit": None, "e4_exit": None,
            "era_e1_gross": np.nan, "era_e1_yizi": False,
        }
        if not r.is_cash and pd.notna(r.code6):
            gf = by_c.get(r.code6)
            if gf is not None:
                sub_wk = gf[(gf["date"] >= buy_dt) & (gf["date"] <= we)]
                ex = sim_exits_for_pick(sub_wk, all_dates, gf, buy_dt, we)
                base_info.update(ex)
                if era_dt != buy_dt:
                    sub_era = gf[(gf["date"] >= era_dt) & (gf["date"] <= we)]
                    ex_era = sim_exits_for_pick(sub_era, all_dates, gf, era_dt, we)
                    base_info["era_e1_gross"] = ex_era.get("e1_gross", np.nan)
                    base_info["era_e1_yizi"] = ex_era.get("is_yizi_buy", False)
                else:
                    base_info["era_e1_gross"] = base_info["e1_gross"]
                    base_info["era_e1_yizi"] = base_info["is_yizi_buy"]

        # Matched-window CSI300 return (sig_date close -> exit_date close)
        c0 = c300.get(sig_dt) if sig_dt else None
        for tag, edt in (("e1", base_info["e1_exit"] or we), ("e2", base_info["e2_exit"]), ("e3", base_info["e3_exit"]), ("e4", base_info["e4_exit"])):
            c1 = c300.get(edt) if edt else None
            base_info[f"c300_{tag}"] = (c1 / c0 - 1.0) if (c0 and c1) else np.nan
        # Also Monday open -> Friday close CSI300? Keep sig_date->exit_date as primary SSOT
        if buy_dt in mkt_daily.index:
            mr = mkt_daily.loc[buy_dt]
            base_info["mkt_ew_open_ret"] = float(mr["mkt_ew_open_ret"])
            base_info["mkt_ew_intraday_ret"] = float(mr["mkt_ew_intraday_ret"])
        else:
            base_info["mkt_ew_open_ret"] = np.nan
            base_info["mkt_ew_intraday_ret"] = np.nan
        rec_rows.append(base_info)

    rdf = pd.DataFrame(rec_rows)
    merged = pd.concat([d.reset_index(drop=True), rdf.reset_index(drop=True)], axis=1)
    # Net returns after 30bps & 80bps round-trip
    for tag in ("e1", "e2", "e3", "e4", "e4i", "era_e1"):
        merged[f"{tag}_net30"] = merged[f"{tag}_gross"] - 0.0030
        merged[f"{tag}_net80"] = merged[f"{tag}_gross"] - 0.0080
    return attach_pit_features(merged, panel)


def main():
    t0 = time.time()
    raw = pd.read_csv(OUT_DIR / "audit_parsed_picks_clean.csv")
    cset = {str(int(float(x))).zfill(6) for x in raw["code6"].dropna().unique()}
    print(f"Loading panel for {len(cset)} unique stocks...")
    panel, mkt_daily, all_dates = load_all_prices(cset)
    c300 = build_csi300_map()

    comp = raw[raw["week_status"] == "COMPLETE"].copy()
    top5 = raw[raw["week_status"] == "TOP5_ONLY"].copy()
    e_comp = process_subset(comp, panel, mkt_daily, all_dates, c300)
    e_top5 = process_subset(top5, panel, mkt_daily, all_dates, c300)

    e_comp.to_parquet(OUT_DIR / "enriched_complete_picks.parquet", index=False)
    e_top5.to_parquet(OUT_DIR / "enriched_top5only_picks.parquet", index=False)
    print(f"Done in {time.time()-t0:.1f}s | complete={len(e_comp)} ({e_comp['week_end'].nunique()} wks) | top5only={len(e_top5)} ({e_top5['week_end'].nunique()} wks)")
    act = e_comp[~e_comp["is_cash"] & e_comp["has_buy_bar"]]
    yizi_n = int(act["is_yizi_buy"].sum())
    print(f"Active with buy_bar={len(act)}, yizi_unbuyable={yizi_n} ({yizi_n/len(act)*100:.2f}%), tradable={len(act)-yizi_n}")
    tr = act[~act["is_yizi_buy"]]
    print(f"Quick E1 net30 mean={tr['e1_net30'].mean()*100:+.2f}%, WR={(tr['e1_net30']>0).mean()*100:.1f}% | E2(T+1)={tr['e2_net30'].mean()*100:+.2f}% | E4(trail)={tr['e4_net30'].mean()*100:+.2f}%")


if __name__ == "__main__":
    main()
