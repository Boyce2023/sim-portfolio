#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m3_pit_features.py — Compute strictly causal PIT features (ZERO look-ahead!)
for all unique (code6, sig_date) pairs in all_pending_and_attn_trades.parquet.
Sources:
  1. a_concept_business_pit.parquet (mainop purity, emerging year add, IR/broker mentions)
  2. a_fundamentals_pit_2015_2026.parquet (rev YoY/accel, GM chg, turnaround; NO PE/PB/PS!)
  3. stock_flow_chip_pit.parquet + sw_2021_pit_clean.parquet (fund_cnt, real_free_mcap, causal 60d SW2 excess corr)
  4. attention_pit/ (inst_survey, holder_num, block_trade — strictly pit_avail_date <= sig_date)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock/rd_sector_v4_and_infoblind_20261223/w3_pending8_and_nearmiss"


def _norm6(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.split(".").str[0].str.zfill(6)


def _add_concept_biz_pit(pairs: pd.DataFrame) -> pd.DataFrame:
    cb = pd.read_parquet(
        SIM / "data/a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "report_date", "code", "item_name",
                 "revenue_pct", "gross_margin", "is_emerging_year_add", "mainop_type"],
    )
    cb["code6"] = _norm6(cb["code"])
    cb["pit_d"] = pd.to_datetime(cb["pit_avail_date"].astype(str).str[:10], errors="coerce")
    need = set(pairs["code6"].unique())
    cb = cb[cb["code6"].isin(need) & cb["pit_d"].notna()].copy()

    # 1. MAINOP_PRODUCT_PIT: latest report_date available <= sig_date
    mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
    mp["rpt_d"] = mp["report_date"].astype(str).str[:10]
    mp["is_other"] = mp["item_name"].astype(str).str.contains("其他|补充|抵消", na=False)
    mp_by_c = {c: g.sort_values("pit_d") for c, g in mp.groupby("code6", sort=False)}

    # 2. KPL_CONCEPT_FIRST_ADD_PIT
    kp = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].copy()
    kp_by_c = {c: g.sort_values("pit_d") for c, g in kp.groupby("code6", sort=False)}

    # 3. IR_REPORT_CONCEPT_MENTION_PIT
    ir = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"].copy()
    ir_by_c = {c: g.sort_values("pit_d") for c, g in ir.groupby("code6", sort=False)}

    res = []
    for c6, sd_str in zip(pairs["code6"], pairs["sig_date"]):
        sd = pd.Timestamp(sd_str)
        top1_pct, n_items, top1_gm, has_biz = np.nan, 0, np.nan, False
        g = mp_by_c.get(c6)
        if g is not None:
            sub = g[g["pit_d"] <= sd]
            if not sub.empty:
                latest_rpt = sub["rpt_d"].max()
                lr = sub[sub["rpt_d"] == latest_rpt]
                has_biz = True
                n_items = int(lr["item_name"].nunique())
                lr_clean = lr[~lr["is_other"]]
                if not lr_clean.empty and lr_clean["revenue_pct"].notna().any():
                    idx = lr_clean["revenue_pct"].idxmax()
                    top1_pct = float(lr_clean.loc[idx, "revenue_pct"])
                    gm_v = lr_clean.loc[idx, "gross_margin"]
                    top1_gm = float(gm_v) if pd.notna(gm_v) else np.nan
                elif lr["revenue_pct"].notna().any():
                    top1_pct = float(lr["revenue_pct"].max())

        kpl_cnt, em_1y, em_any = 0, False, False
        gk = kp_by_c.get(c6)
        if gk is not None:
            subk = gk[gk["pit_d"] <= sd]
            if not subk.empty:
                kpl_cnt = int(subk["item_name"].nunique())
                em_any = bool(subk["is_emerging_year_add"].fillna(False).any())
                subk_1y = subk[subk["pit_d"] >= sd - pd.Timedelta(days=365)]
                em_1y = bool(subk_1y["is_emerging_year_add"].fillna(False).any())

        ir_90, ir_20 = 0, 0
        gi = ir_by_c.get(c6)
        if gi is not None:
            subi = gi[(gi["pit_d"] <= sd) & (gi["pit_d"] > sd - pd.Timedelta(days=90))]
            ir_90 = int(len(subi))
            ir_20 = int((subi["pit_d"] > sd - pd.Timedelta(days=20)).sum())

        res.append((top1_pct, n_items, top1_gm, has_biz, kpl_cnt, em_1y, em_any, ir_90, ir_20))

    cols = ["pit_mainop_top1_pct", "pit_mainop_n_items", "pit_mainop_gm", "pit_has_biz",
            "pit_kpl_concept_cnt", "pit_emerging_add_1y", "pit_emerging_add_any",
            "pit_ir_mention_90d", "pit_ir_mention_20d"]
    return pd.DataFrame(res, columns=cols, index=pairs.index)


def _add_fundamentals_pit(pairs: pd.DataFrame) -> pd.DataFrame:
    fu = pd.read_parquet(
        SIM / "data/a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "YSTZ", "YSHZ",
                 "SJLTZ", "PARENT_NETPROFIT", "XSMLL", "TOTAL_OPERATE_INCOME"],
    )
    fu["code6"] = _norm6(fu["SECURITY_CODE"])
    need = set(pairs["code6"].unique())
    fu = fu[fu["code6"].isin(need)].copy()
    fu["not_d"] = pd.to_datetime(fu["NOTICE_DATE"], errors="coerce")
    fu["rpt_d"] = pd.to_datetime(fu["REPORTDATE"], errors="coerce")
    fu = fu[fu["not_d"].notna() & fu["rpt_d"].notna()].sort_values(["code6", "rpt_d", "not_d"])
    fu_by_c = {c: g for c, g in fu.groupby("code6", sort=False)}

    res = []
    for c6, sd_str in zip(pairs["code6"], pairs["sig_date"]):
        sd = pd.Timestamp(sd_str)
        g = fu_by_c.get(c6)
        rev_yoy = rev_qoq = rev_accel = np_yoy = gm = gm_chg = np.nan
        np_turn = False
        is_loss = None
        if g is not None:
            sub = g[g["not_d"] <= sd]
            if not sub.empty:
                # Deduplicate by report date keeping latest notice <= sd
                sub = sub.drop_duplicates("rpt_d", keep="last").sort_values("rpt_d")
                cur = sub.iloc[-1]
                rev_yoy = float(cur["YSTZ"]) if pd.notna(cur["YSTZ"]) else np.nan
                rev_qoq = float(cur["YSHZ"]) if pd.notna(cur["YSHZ"]) else np.nan
                np_yoy = float(cur["SJLTZ"]) if pd.notna(cur["SJLTZ"]) else np.nan
                gm = float(cur["XSMLL"]) if pd.notna(cur["XSMLL"]) else np.nan
                np_val = float(cur["PARENT_NETPROFIT"]) if pd.notna(cur["PARENT_NETPROFIT"]) else np.nan
                is_loss = bool(np_val < 0) if np.isfinite(np_val) else None
                if len(sub) >= 2:
                    prv = sub.iloc[-2]
                    if pd.notna(cur["YSTZ"]) and pd.notna(prv["YSTZ"]):
                        rev_accel = float(cur["YSTZ"] - prv["YSTZ"])
                    if pd.notna(cur["XSMLL"]) and pd.notna(prv["XSMLL"]):
                        gm_chg = float(cur["XSMLL"] - prv["XSMLL"])
                    if pd.notna(cur["PARENT_NETPROFIT"]) and pd.notna(prv["PARENT_NETPROFIT"]):
                        np_turn = bool(cur["PARENT_NETPROFIT"] > 0 and prv["PARENT_NETPROFIT"] <= 0)
        res.append((rev_yoy, rev_qoq, rev_accel, np_yoy, gm, gm_chg, np_turn, is_loss))

    cols = ["pit_rev_yoy", "pit_rev_qoq", "pit_rev_accel", "pit_np_yoy",
            "pit_gm", "pit_gm_chg", "pit_np_turnaround", "pit_is_loss"]
    return pd.DataFrame(res, columns=cols, index=pairs.index)


def _add_attention_pit(pairs: pd.DataFrame) -> pd.DataFrame:
    need = set(pairs["code6"].unique())
    sv = pd.read_parquet(
        SIM / "data/attention_pit/inst_survey_pit_2021_2026.parquet",
        columns=["code6", "pit_avail_date", "org_cnt", "fund_org_cnt"],
    )
    sv["code6"] = _norm6(sv["code6"])
    sv = sv[sv["code6"].isin(need)].copy()
    sv["pit_d"] = pd.to_datetime(sv["pit_avail_date"].astype(str).str[:10], errors="coerce")
    sv_by_c = {c: g.sort_values("pit_d") for c, g in sv.dropna(subset=["pit_d"]).groupby("code6", sort=False)}

    hn = pd.read_parquet(
        SIM / "data/attention_pit/holder_num_pit_2021_2026.parquet",
        columns=["code6", "pit_avail_date", "holder_num_chg_pct"],
    )
    hn["code6"] = _norm6(hn["code6"])
    hn = hn[hn["code6"].isin(need)].copy()
    hn["pit_d"] = pd.to_datetime(hn["pit_avail_date"].astype(str).str[:10], errors="coerce")
    hn_by_c = {c: g.sort_values("pit_d") for c, g in hn.dropna(subset=["pit_d"]).groupby("code6", sort=False)}

    bt = pd.read_parquet(
        SIM / "data/attention_pit/block_trade_pit_2021_2026.parquet",
        columns=["code6", "pit_avail_date", "premium_ratio", "is_inst_buyer"],
    )
    bt["code6"] = _norm6(bt["code6"])
    bt = bt[bt["code6"].isin(need)].copy()
    bt["pit_d"] = pd.to_datetime(bt["pit_avail_date"].astype(str).str[:10], errors="coerce")
    bt_by_c = {c: g.sort_values("pit_d") for c, g in bt.dropna(subset=["pit_d"]).groupby("code6", sort=False)}

    res = []
    for c6, sd_str in zip(pairs["code6"], pairs["sig_date"]):
        sd = pd.Timestamp(sd_str)
        sv30, sv90, svf30 = 0.0, 0.0, 0.0
        gs = sv_by_c.get(c6)
        if gs is not None:
            sub = gs[(gs["pit_d"] <= sd) & (gs["pit_d"] > sd - pd.Timedelta(days=90))]
            sv90 = float(sub["org_cnt"].fillna(0).sum())
            sub30 = sub[sub["pit_d"] > sd - pd.Timedelta(days=30)]
            sv30 = float(sub30["org_cnt"].fillna(0).sum())
            svf30 = float(sub30["fund_org_cnt"].fillna(0).sum())

        hchg = np.nan
        gh = hn_by_c.get(c6)
        if gh is not None:
            subh = gh[gh["pit_d"] <= sd]
            if not subh.empty:
                v = subh.iloc[-1]["holder_num_chg_pct"]
                hchg = float(v) if pd.notna(v) else np.nan

        bt_cnt, bt_inst, bt_prem = 0, 0, np.nan
        gb = bt_by_c.get(c6)
        if gb is not None:
            subb = gb[(gb["pit_d"] <= sd) & (gb["pit_d"] > sd - pd.Timedelta(days=20))]
            bt_cnt = int(len(subb))
            bt_inst = int(subb["is_inst_buyer"].fillna(False).sum())
            if not subb.empty and subb["premium_ratio"].notna().any():
                bt_prem = float(subb["premium_ratio"].mean())

        res.append((sv30, sv90, svf30, hchg, bt_cnt, bt_inst, bt_prem))

    cols = ["pit_survey_org_30d", "pit_survey_org_90d", "pit_survey_fund_30d",
            "pit_holder_chg_pct", "pit_bt_cnt_20d", "pit_bt_inst_buy_20d", "pit_bt_prem_20d"]
    return pd.DataFrame(res, columns=cols, index=pairs.index)


def _add_flow_and_excorr60(pairs: pd.DataFrame) -> pd.DataFrame:
    """Load stock_flow_chip_pit (minimal cols) for exact T-1 snapshot + causal 60d SW2 excess corr."""
    cols_sfc = [
        "date", "code6", "ret", "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt",
        "real_free_mcap_yi", "amt_20d_mean", "turn_20d_mean", "zt_cnt_60d",
        "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "margin_elig", "rz_amt_share",
        "ret_20d", "ret_60d", "amt_yi",
    ]
    sfc = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=cols_sfc,
        filters=[("date", ">=", "2020-09-01")],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = _norm6(sfc["code6"])
    sfc = sfc.drop_duplicates(["date", "code6"], keep="last")

    # 1. Exact (code6, sig_date) point snapshot (no look-ahead!)
    snap_cols = [c for c in cols_sfc if c not in ("date", "code6", "ret")]
    pair_key = pairs[["code6", "sig_date"]].rename(columns={"sig_date": "date"})
    snap = pair_key.merge(sfc[["date", "code6"] + snap_cols], on=["date", "code6"], how="left")
    snap = snap.drop(columns=["date", "code6"])
    snap.columns = [f"pit_{c}" for c in snap.columns]
    snap.index = pairs.index

    # 2. Causal 60d rolling SW2 excess correlation (stock_ret - mkt_eq) vs (sw2_eq_ex_self - mkt_eq)
    sw = pd.read_parquet(
        SIM / "data/v3_deps/sw_2021_pit_clean.parquet",
        columns=["code", "sw2", "start_date", "end_date"],
    )
    sw = sw[sw["sw2"].notna()].copy()
    sw["code6"] = _norm6(sw["code"])
    sw["start_date"] = sw["start_date"].astype(str).str[:10]
    sw["end_date"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]

    # Build date x code ret matrix for fast correlation slicing
    dates = sorted(sfc["date"].unique())
    date_idx = {d: i for i, d in enumerate(dates)}
    # Market equal-weight daily return
    mkt_ret = sfc.groupby("date")["ret"].mean().reindex(dates).to_numpy(dtype=np.float64)

    # Map SW2 per unique (code6, sig_date) causally (start_date <= sig_date <= end_date)
    sw_by_c = {c: g.sort_values("start_date") for c, g in sw.groupby("code6", sort=False)}
    pair_sw2 = []
    for c6, sd in zip(pairs["code6"], pairs["sig_date"]):
        gs = sw_by_c.get(c6)
        hit = None
        if gs is not None:
            sub = gs[(gs["start_date"] <= sd) & (gs["end_date"] >= sd)]
            if not sub.empty:
                hit = str(sub.iloc[-1]["sw2"])
        pair_sw2.append(hit)
    sw2_needed = {s for s in pair_sw2 if s is not None}

    # Build sw2 -> codes dict using latest known membership? No! Strictly PIT: assign sw2 per pair's sig_date using sw_le
    # For efficiency, precompute daily SW2 equal-weight mean & count using a vectorized join per period (2021-07-30 split!)
    # Actually pivot only needed target stocks + compute sw2 mean via sw latest<=date snapshot per quarter (fast & causal!)
    sfc_ret = sfc[["date", "code6", "ret"]].dropna(subset=["ret"]).copy()
    # Assign causal SW2 using exact start_date <= date <= end_date via merge_asof!
    sw_ev = sw[sw["sw2"].isin(sw2_needed)][["code6", "sw2", "start_date"]].sort_values("start_date")
    # Also retain all codes in needed sw2s to compute clean sw2 mean
    sw_codes = set(sw_ev["code6"].unique())
    sub_ret = sfc_ret[sfc_ret["code6"].isin(sw_codes)].sort_values("date")
    sub_ret["dt_ts"] = pd.to_datetime(sub_ret["date"])
    sw_ev_ts = sw_ev.copy()
    sw_ev_ts["dt_ts"] = pd.to_datetime(sw_ev_ts["start_date"])
    # Check end_date validity by merging end_date too
    sw_all = sw[sw["sw2"].isin(sw2_needed)][["code6", "sw2", "start_date", "end_date"]].copy()
    sw_all["dt_ts"] = pd.to_datetime(sw_all["start_date"])
    sw_all = sw_all.sort_values("dt_ts")
    sub_ret = pd.merge_asof(sub_ret, sw_all, on="dt_ts", by="code6", direction="backward")
    sub_ret = sub_ret[sub_ret["sw2"].notna() & (sub_ret["date"] <= sub_ret["end_date"])]
    sw2_daily = sub_ret.groupby(["sw2", "date"])["ret"].agg(["sum", "count"]).reset_index()
    sw2_sum_piv = sw2_daily.pivot(index="date", columns="sw2", values="sum").reindex(dates)
    sw2_cnt_piv = sw2_daily.pivot(index="date", columns="sw2", values="count").reindex(dates)

    # Stock ret matrix only for target pair codes
    tgt_codes = sorted(set(pairs["code6"].unique()))
    sr_tgt = sfc_ret[sfc_ret["code6"].isin(tgt_codes)]
    sr_piv = sr_tgt.pivot(index="date", columns="code6", values="ret").reindex(dates)
    sr_arr = sr_piv.to_numpy(dtype=np.float64)
    c_to_j = {c: j for j, c in enumerate(sr_piv.columns)}
    sw_sum_arr = sw2_sum_piv.to_numpy(dtype=np.float64)
    sw_cnt_arr = sw2_cnt_piv.to_numpy(dtype=np.float64)
    sw_to_k = {s: k for k, s in enumerate(sw2_sum_piv.columns)}

    ex_corr60 = np.full(len(pairs), np.nan, dtype=np.float64)
    for idx_row, (c6, sd, s2) in enumerate(zip(pairs["code6"], pairs["sig_date"], pair_sw2)):
        if s2 is None or c6 not in c_to_j or s2 not in sw_to_k:
            continue
        di = date_idx.get(sd)
        if di is None or di < 30:
            continue
        lo = max(0, di - 59)
        hi = di + 1  # strictly <= sig_date
        j = c_to_j[c6]
        k = sw_to_k[s2]
        r_stk = sr_arr[lo:hi, j]
        r_mkt = mkt_ret[lo:hi]
        s_sum = sw_sum_arr[lo:hi, k]
        s_cnt = sw_cnt_arr[lo:hi, k]
        # Exclude self from SW2 average
        valid = np.isfinite(r_stk) & np.isfinite(r_mkt) & np.isfinite(s_sum) & (s_cnt >= 3)
        if valid.sum() < 25:
            continue
        x = r_stk[valid] - r_mkt[valid]
        y = (s_sum[valid] - r_stk[valid]) / (s_cnt[valid] - 1.0) - r_mkt[valid]
        sx, sy = np.std(x), np.std(y)
        if sx > 1e-8 and sy > 1e-8:
            ex_corr60[idx_row] = float(np.corrcoef(x, y)[0, 1])

    snap["pit_sw2"] = pair_sw2
    snap["pit_ind_ex_corr60"] = ex_corr60
    return snap


def build_pit_features() -> pd.DataFrame:
    trades = pd.read_parquet(OUT_DIR / "all_pending_and_attn_trades.parquet", columns=["code6", "sig_date"])
    pairs = trades.drop_duplicates(["code6", "sig_date"]).sort_values(["sig_date", "code6"]).reset_index(drop=True)
    print(f"[m3] unique (code6, sig_date) pairs: {len(pairs)}")

    print("[m3] adding a_concept_business_pit ...")
    f_cb = _add_concept_biz_pit(pairs)
    print("[m3] adding a_fundamentals_pit ...")
    f_fu = _add_fundamentals_pit(pairs)
    print("[m3] adding attention_pit ...")
    f_at = _add_attention_pit(pairs)
    print("[m3] adding stock_flow_chip_pit + causal 60d SW2 excess corr ...")
    f_fl = _add_flow_and_excorr60(pairs)

    out = pd.concat([pairs, f_cb, f_fu, f_at, f_fl], axis=1)
    out_pq = OUT_DIR / "pit_features_joined.parquet"
    out.to_parquet(out_pq, index=False)
    print(f"[m3] saved {out_pq} shape={out.shape}")
    for col in ["pit_mainop_top1_pct", "pit_rev_yoy", "pit_ind_ex_corr60", "pit_fund_cnt_strict_pit", "pit_survey_org_90d", "pit_holder_chg_pct"]:
        nn = out[col].notna().mean() * 100
        print(f"  coverage {col}: {nn:.1f}%")
    return out


if __name__ == "__main__":
    build_pit_features()
