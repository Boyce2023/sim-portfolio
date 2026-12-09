#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_unified_attention_pit.py — Official S4.2 11-strategy backbone + strictly-PIT 9-dim capital attention."""
from __future__ import annotations
import bisect, os, pickle, sys, time
from collections import defaultdict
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
sys.path.insert(0, str(SIM / "backtests_astock2/l47_new_attention_3src_20261209"))
import attention_pit_lib as apl  # noqa: E402

B1_PATH = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl"
S41_PATH = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204/_cache/s41_11strat_datasets.pkl"
FG_PQ = SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet"
ZSXQ_PQ = SIM / "backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet"
BROK_PQ = SIM / "data/a_broker_reports_5y_pit.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"


def load_official_s42_all11() -> pd.DataFrame:
    b1 = pickle.load(open(B1_PATH, "rb"))
    s41 = pickle.load(open(S41_PATH, "rb"))
    cal = [str(x)[:10] for x in b1["cal"]]
    prev_m = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    next_m = {cal[i]: cal[i + 1] for i in range(len(cal) - 1)}
    c3_nav = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(b1["c300"], dtype=float))), index=cal).to_dict()

    # 1. Official 8 non-fangong permanent strategies from S41 df30_9 + df80_9 (100% exact production baseline!)
    d30 = s41["df30_9"].copy()
    d80 = s41["df80_9"].copy()
    for d in (d30, d80):
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)
    d80_m = d80.drop_duplicates(["strategy", "buy_date", "code6"]).set_index(["strategy", "buy_date", "code6"])["net_ret"].to_dict()

    rows = []
    d30_act = d30[(d30["strategy"] != "jiushi") & (~d30["is_untrig"].fillna(False).astype(bool))].copy()
    d30_act["ret_80"] = [d80_m.get((s, bd, c), float(r) - 0.005) for s, bd, c, r in zip(d30_act["strategy"], d30_act["buy_date"], d30_act["code6"], d30_act["net_ret"])]
    d30_act["sid_std"] = "s_" + d30_act["strategy"].astype(str)
    rows.append(pd.DataFrame({
        "strategy": d30_act["sid_std"].to_numpy(),
        "buy_date": d30_act["buy_date"].to_numpy(),
        "sig_date": d30_act["buy_date"].map(prev_m).to_numpy(),
        "exit_date": d30_act["exit_date"].to_numpy(),
        "code6": d30_act["code6"].to_numpy(),
        "name": d30_act["name"].astype(str).to_numpy(),
        "base_score": pd.to_numeric(d30_act["score"], errors="coerce").fillna(0.0).to_numpy(float),
        "is_pass": np.ones(len(d30_act), dtype=bool),
        "ret_30": pd.to_numeric(d30_act["net_ret"], errors="coerce").to_numpy(float),
        "ret_80": pd.to_numeric(d30_act["ret_80"], errors="coerce").to_numpy(float),
        "buy_hhmm": pd.to_numeric(d30_act["buy_hhmm"], errors="coerce").fillna(925).astype(int).to_numpy(),
        "tie_val": pd.to_numeric(d30_act["tie_amt_bps"], errors="coerce").fillna(0.0).to_numpy(float),
        "tier": d30_act["tier"].astype(str).to_numpy(),
    }))

    # 2. s_fangong full 20cm eligible pool across all 18 official waves (for Top-3 basket rerank!)
    fg = pd.read_parquet(FG_PQ)
    fg = fg[(fg["in_tape17"].astype(bool) | fg["is_live_holdout"].astype(bool)) & (fg["p_gate"] == 0)].copy()
    if fg["ret_h5"].isna().any():
        sf_px = pd.read_parquet(SFC_PQ, columns=["date", "code6", "open", "close"])
        sf_px["date"] = sf_px["date"].astype(str).str[:10]; sf_px["code6"] = sf_px["code6"].astype(str).str.zfill(6)
        op_m = dict(zip(sf_px.loc[sf_px["date"] == "2026-11-30", "code6"], sf_px.loc[sf_px["date"] == "2026-11-30", "open"]))
        cl_m = dict(zip(sf_px.loc[sf_px["date"] == "2026-12-04", "code6"], sf_px.loc[sf_px["date"] == "2026-12-04", "close"]))
        for idx_r in fg.index[fg["ret_h5"].isna() & (fg["t0_date"].astype(str).str[:10] == "2026-11-27")]:
            c6 = str(fg.at[idx_r, "code6"]).zfill(6)
            o1, c5 = op_m.get(c6, 0.0), cl_m.get(c6, 0.0)
            if o1 > 0 and c5 > 0:
                fg.at[idx_r, "ret_h5"] = c5 / (o1 * 1.002) - 1.0 - 0.003
                fg.at[idx_r, "exit_date_h5"] = "2026-12-04"
    fg = fg[fg["ret_h5"].notna()].copy()
    rows.append(pd.DataFrame({
        "strategy": "s_fangong",
        "buy_date": fg["buy_date"].astype(str).str[:10].to_numpy(),
        "sig_date": fg["t0_date"].astype(str).str[:10].to_numpy(),
        "exit_date": fg["exit_date_h5"].astype(str).str[:10].to_numpy(),
        "code6": fg["code6"].astype(str).str.zfill(6).to_numpy(),
        "name": fg["name"].astype(str).to_numpy(),
        "base_score": pd.to_numeric(fg["M4_PureTape_Integer"], errors="coerce").fillna(0.0).to_numpy(float),
        "is_pass": np.ones(len(fg), dtype=bool),
        "ret_30": pd.to_numeric(fg["ret_h5"], errors="coerce").to_numpy(float),
        "ret_80": pd.to_numeric(fg["ret_h5"], errors="coerce").to_numpy(float) - 0.005,
        "buy_hhmm": 925, "tie_val": pd.to_numeric(fg["amt20_yi"], errors="coerce").fillna(0.0).to_numpy(float),
        "tier": "s_fangong",
    }))

    # 3. Tier 0 Dual-Core (s_5ban & s_duli_20cm — strictly evaluated in valid July+ regime!)
    d5 = s41["df_5b"].copy()
    d5 = d5[(d5["mkt"] == "SZ") & (d5["yizi_cnt_5b"].fillna(0) < 3)].copy()
    bd5 = d5["buy_date"].astype(str).str[:10]
    rows.append(pd.DataFrame({
        "strategy": "s_5ban", "buy_date": bd5.to_numpy(), "sig_date": d5["signal_date"].astype(str).str[:10].to_numpy(),
        "exit_date": d5["exit_date"].astype(str).str[:10].to_numpy(), "code6": d5["code6"].astype(str).str.zfill(6).to_numpy(),
        "name": d5["name"].astype(str).to_numpy(), "base_score": 100.0, "is_pass": (bd5 >= "2026-07-01").to_numpy(bool),
        "ret_30": pd.to_numeric(d5["net_ret"], errors="coerce").to_numpy(float),
        "ret_80": pd.to_numeric(d5["net_ret_080"], errors="coerce").to_numpy(float),
        "buy_hhmm": 925, "tie_val": pd.to_numeric(d5["amt_yi_sig"], errors="coerce").fillna(0.0).to_numpy(float), "tier": "s_5ban",
    }))
    d20 = s41["df_d20"].copy()
    bd20 = d20["buy_date"].astype(str).str[:10]
    rows.append(pd.DataFrame({
        "strategy": "s_duli_20cm", "buy_date": bd20.to_numpy(), "sig_date": d20["signal_date"].astype(str).str[:10].to_numpy(),
        "exit_date": d20["exit_date"].astype(str).str[:10].to_numpy(), "code6": d20["code6"].astype(str).str.zfill(6).to_numpy(),
        "name": d20["name"].astype(str).to_numpy(), "base_score": pd.to_numeric(d20["rank_score"], errors="coerce").fillna(0.0).to_numpy(float),
        "is_pass": (bd20 >= "2026-07-01").to_numpy(bool),
        "ret_30": pd.to_numeric(d20["net_ret"], errors="coerce").to_numpy(float),
        "ret_80": pd.to_numeric(d20["net_ret_080"], errors="coerce").to_numpy(float),
        "buy_hhmm": 925, "tie_val": pd.to_numeric(d20["amt_yi"], errors="coerce").fillna(0.0).to_numpy(float), "tier": "s_duli_20cm",
    }))

    full = pd.concat(rows, ignore_index=True)
    full = full[full["sig_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$") & full["ret_30"].notna() & (full["sig_date"] < full["buy_date"])]
    full = full.drop_duplicates(["strategy", "buy_date", "code6"], keep="first").reset_index(drop=True)
    full["c300_ret"] = (full["exit_date"].map(c3_nav) / full["sig_date"].map(c3_nav) - 1.0).fillna(0.0)
    return full


def attach_all9_attention_pit(df: pd.DataFrame, cutoff: str = "2026-12-09") -> pd.DataFrame:
    out = df[df["buy_date"] <= cutoff].copy().reset_index(drop=True)
    n = len(out)
    sd_arr = out["sig_date"].astype(str).to_numpy()
    c6_arr = out["code6"].astype(str).str.zfill(6).to_numpy()
    ord_arr = pd.to_datetime(sd_arr).map(pd.Timestamp.toordinal).to_numpy()
    row_idx = np.arange(n, dtype=np.int64)
    uniq_c6 = set(c6_arr)

    # 1. ZSXQ (2025-05-15..2026-12 complete window, eod_trade_date <= sig_date <= cutoff)
    zdf = pd.read_parquet(ZSXQ_PQ, columns=["eod_trade_date", "pit_listed_tickers", "n_pit_tickers", "is_empty_or_ad", "is_recap", "is_cluster_head"])
    zdf = zdf[(~zdf["is_empty_or_ad"].fillna(False)) & zdf["eod_trade_date"].notna() & (zdf["n_pit_tickers"] >= 1)]
    zdf = zdf[zdf["eod_trade_date"].astype(str).str[:10] <= cutoff]
    any_m, foc_m = defaultdict(list), defaultdict(list)
    for dt_s, tks_s, ntk, rc, ch in zip(zdf["eod_trade_date"].astype(str), zdf["pit_listed_tickers"].astype(str),
                                        zdf["n_pit_tickers"].to_numpy(), zdf["is_recap"].fillna(False).to_numpy(), zdf["is_cluster_head"].fillna(False).to_numpy()):
        do = pd.Timestamp(dt_s[:10]).toordinal()
        is_f = (not rc) and bool(ch) and (1 <= ntk <= 6)
        for c in tks_s.split(","):
            cc = c.strip().zfill(6)
            if cc in uniq_c6:
                any_m[cc].append(do)
                if is_f: foc_m[cc].append(do)
    for mp in (any_m, foc_m):
        for c in mp: mp[c].sort()
    g_a, c30_a, c7_a, g_f, c30_f = np.full(n, 9999, np.int32), np.zeros(n, np.int16), np.zeros(n, np.int16), np.full(n, 9999, np.int32), np.zeros(n, np.int16)
    for i, (c, do) in enumerate(zip(c6_arr, ord_arr)):
        arr = any_m.get(c)
        if arr:
            k = bisect.bisect_right(arr, do)
            if k > 0:
                g_a[i] = do - arr[k - 1]
                c30_a[i] = k - bisect.bisect_left(arr, do - 30, 0, k)
                c7_a[i] = k - bisect.bisect_left(arr, do - 7, 0, k)
        arrf = foc_m.get(c)
        if arrf:
            k = bisect.bisect_right(arrf, do)
            if k > 0:
                g_f[i] = do - arrf[k - 1]
                c30_f[i] = k - bisect.bisect_left(arrf, do - 30, 0, k)
    out["zsxq_win"] = (out["sig_date"] >= "2025-05-15").astype(np.int8)
    out["zsxq_gap_any"], out["zsxq_cnt30_any"], out["zsxq_cnt7_any"] = g_a, c30_a, c7_a
    out["zsxq_gap_foc"], out["zsxq_cnt30_foc"] = g_f, c30_f

    # 2. Broker reports PIT (publish_date <= sig_date <= cutoff)
    br = pd.read_parquet(BROK_PQ, columns=["publish_date", "code", "org_name"])
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    br = br[br["c6"].isin(uniq_c6) & (br["publish_date"].astype(str).str[:10] <= cutoff)].copy()
    br["do"] = pd.to_datetime(br["publish_date"], errors="coerce").map(lambda x: x.toordinal() if pd.notna(x) else 0)
    br = br[br["do"] > 0].sort_values(["c6", "do"])
    br_by = {c: (g["do"].to_numpy(np.int32), g["org_name"].astype(str).to_numpy()) for c, g in br.groupby("c6", sort=False)}
    bgap, bcnt90, borg90 = np.full(n, 9999, np.int32), np.zeros(n, np.int16), np.zeros(n, np.int16)
    for i, (c, do) in enumerate(zip(c6_arr, ord_arr)):
        rec = br_by.get(c)
        if rec is None: continue
        da, oa = rec
        k = int(np.searchsorted(da, do, side="right"))
        if k > 0:
            bgap[i] = do - int(da[k - 1])
            lo = int(np.searchsorted(da[:k], do - 90, side="left"))
            bcnt90[i] = k - lo
            borg90[i] = len(set(oa[lo:k]))
    out["brok_gap"], out["brok_cnt90"], out["brok_orgs90"] = bgap, bcnt90, borg90

    # 3-5 & 9. SFC PIT: LHB rolling 60d, ZT 60d, Fund (regular + strict), Top50 PM, Vol surge, Margin 20d
    sfc_cols = ["date", "code6", "zt_cnt_60d", "zt_cnt_20d", "lhb_listed", "lhb_inst_net_yi",
                "amt_yi", "amt_20d_mean", "rzye_yi", "real_free_mcap_yi", "fund_cnt", "fund_cnt_qoq", "top50_pm_cnt",
                "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt"]
    sfc = pd.read_parquet(SFC_PQ, columns=sfc_cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]; sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[(sfc["date"] <= cutoff) & sfc["code6"].isin(uniq_c6)].sort_values(["code6", "date"]).reset_index(drop=True)
    gs = sfc.groupby("code6", sort=False)
    sfc["lhb_cnt60"] = gs["lhb_listed"].transform(lambda s: (s.fillna(0) > 0).astype(int).rolling(60, min_periods=1).sum())
    sfc["lhb_inst_cnt60"] = gs["lhb_inst_net_yi"].transform(lambda s: (s.fillna(0) != 0).astype(int).rolling(60, min_periods=1).sum())
    sfc["lhb_inst_net60_yi"] = gs["lhb_inst_net_yi"].transform(lambda s: s.fillna(0.0).rolling(60, min_periods=1).sum())
    sfc["amt_ratio20"] = sfc["amt_yi"] / sfc["amt_20d_mean"].replace(0, np.nan)
    sfc["rzye_chg20"] = gs["rzye_yi"].pct_change(20, fill_method=None)
    keep_s = ["date", "code6", "zt_cnt_60d", "zt_cnt_20d", "lhb_cnt60", "lhb_inst_cnt60", "lhb_inst_net60_yi",
              "amt_ratio20", "rzye_chg20", "real_free_mcap_yi", "fund_cnt", "fund_cnt_qoq", "top50_pm_cnt",
              "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt"]
    out = out.merge(sfc[keep_s].drop_duplicates(["date", "code6"]), left_on=["sig_date", "code6"], right_on=["date", "code6"], how="left").drop(columns=["date"])

    # 6-8. New 3 PIT sources via attention_pit_lib (strictly <= sig_date <= cutoff)
    rfm = out["real_free_mcap_yi"].fillna(50.0).to_numpy(np.float32)
    for k, v in apl.attach_holder_num_pit(sd_arr, c6_arr, row_idx, cutoff).items():
        out[k] = v
    for k, v in apl.attach_block_trade_pit(sd_arr, c6_arr, row_idx, rfm, cutoff).items():
        out[k] = v
    sv_d, _ = apl.attach_inst_survey_pit(sd_arr, c6_arr, row_idx, cutoff)
    for k, v in sv_d.items():
        out[k] = v
    return out


def main() -> None:
    t0 = time.time()
    cutoff = sys.argv[1] if len(sys.argv) > 1 else "2026-12-09"
    df_all = load_official_s42_all11()
    df_att = attach_all9_attention_pit(df_all, cutoff=cutoff)
    tag = "full" if cutoff >= "2026-12-01" else f"trunc_{cutoff.replace('-','')}"
    out_pq = OUT_DIR / f"unified_all11_attention_pit_{tag}.parquet"
    df_att.to_parquet(out_pq, index=False)
    print(f"Saved {out_pq.name} ({len(df_att)} rows) in {time.time()-t0:.1f}s | cutoff={cutoff}")
    for st, g in df_att.groupby("strategy", sort=False):
        gp = g[g["is_pass"]]
        print(f"  {st:16s} | pass={len(gp):4d} days={gp['buy_date'].nunique():3d} avg={gp['ret_30'].mean()*100:+6.2f}% WR={(gp['ret_30']>0).mean()*100:5.1f}% | {gp['buy_date'].min()}..{gp['buy_date'].max()}")


if __name__ == "__main__":
    main()
