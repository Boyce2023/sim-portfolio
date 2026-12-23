#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Strict-PIT 2Y end-to-end backtest of exact production plugin code:
(1) jiadian_chuhai_v1.py (4 reviewed segs vs 3 unreviewed segs)
(2) robotics_v2.py (V1 quant+underlined vs V2 +catalysts)."""
from __future__ import annotations
import json, re, sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"))
from rd082_c1_mean_vs_median_2y import load_csi300, DAILY_PQ
from sector_pickers import jiadian_chuhai_v1 as jd_mod, robotics_v2 as rb_mod

POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
DELIST_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
ZSXQ_PQ = ROOT / "sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet"
ZSXQ_TEXT_PQ = ROOT / "sim-portfolio/data/zsxq_unified_ssot_pit.parquet"
BROKER_PQ = ROOT / "sim-portfolio/data/a_broker_reports_5y_pit.parquet"
NOTICES_DB = rb_mod.NOTICES_DB
IR_QA_DB = rb_mod.IR_QA_DB
COST = 1.20


def rank_pct(arr):
    out = np.full(len(arr), 0.5, dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() <= 1:
        return out
    out[ok] = pd.Series(arr[ok]).rank(pct=True).to_numpy()
    return out


def load_env(codes):
    dfs = []
    for p in (DAILY_PQ, DELIST_PQ):
        if p.exists():
            d = (pl.scan_parquet(p).select(["ticker", "date", "open", "high", "low", "close", "amount", "qfq_factor"])
                 .filter((pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-06-01"))
                 .with_columns([pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"), pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                                pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q")])
                 .with_columns([(pl.col("open") / pl.col("q")).alias("ao"), (pl.col("high") / pl.col("q")).alias("ah"),
                                (pl.col("low") / pl.col("q")).alias("al"), (pl.col("close") / pl.col("q")).alias("ac")])
                 .select(["c", "dt", "ao", "ah", "al", "ac", "amount"]).collect(engine="streaming").to_pandas())
            dfs.append(d)
    px = pd.concat(dfs, ignore_index=True).drop_duplicates(["c", "dt"]).sort_values(["c", "dt"])
    mkt = (pl.scan_parquet(DAILY_PQ).select(["ticker", "date", "close", "qfq_factor"])
           .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01")
           .with_columns([pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"), pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                          (pl.col("close") / pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0)).alias("ac")])
           .sort(["c", "dt"]).with_columns((pl.col("ac") / pl.col("ac").shift(1).over("c") - 1).alias("r"))
           .filter((pl.col("r") > -0.25) & (pl.col("r") < 0.25)).group_by("dt").agg(pl.col("r").mean().alias("mr"))
           .sort("dt").collect(engine="streaming").to_pandas().set_index("dt")["mr"])
    sfc = (pl.scan_parquet(SFC_PQ).select(["date", "code6", "name", "is_st", "amt_20d_mean", "real_free_mcap_yi", "fund_hold_pct_float"])
           .filter((pl.col("code6").is_in(codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01"))
           .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
           .collect(engine="streaming").to_pandas())
    zf = (pl.scan_parquet(ZSXQ_PQ).select(["trade_date", "code6", "eod_indep_cnt"])
          .filter((pl.col("code6").is_in(codes)) & (pl.col("trade_date") >= "2024-09-01") & (pl.col("eod_indep_cnt") > 0))
          .collect(engine="streaming").to_pandas())
    br = (pl.scan_parquet(BROKER_PQ).select(["publish_date", "code"])
          .filter((pl.col("code").is_in(codes)) & (pl.col("publish_date") >= "2024-06-01"))
          .collect(engine="streaming").to_pandas())
    return px, mkt, sfc, zf, br


def preindex_text_events(codes, nm_map, rx_dict, include_not_ir=False):
    cset = set(codes); nms_all = set(nm_map.values())
    ev = {k: {c: [] for c in codes} for k in rx_dict}
    z = (pl.scan_parquet(ZSXQ_TEXT_PQ)
         .filter((~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head")) & (pl.col("eod_trade_date") >= "2024-11-01") & (pl.col("n_pit_tickers") > 0))
         .select(["eod_trade_date", "n_pit_tickers", "pit_listed_tickers", "full_clean_text"]).collect(engine="streaming"))
    for r in z.iter_rows(named=True):
        tks = [x.strip()[:6] for x in (r["pit_listed_tickers"] or "").split(",") if x.strip()[:6] in cset]
        if not tks: continue
        dt_s = r["eod_trade_date"]; txt = r["full_clean_text"] or ""; ntk = int(r["n_pit_tickers"])
        for c in set(tks):
            nm = nm_map.get(c, "")
            if ntk <= 3: snip = txt
            else:
                lns = [ln for ln in re.split(r"[\n。；]", txt) if (nm and nm in ln) or (c in ln)]
                good = [ln for ln in lns if sum(1 for x in nms_all if x in ln) <= 2]
                if not good: continue
                snip = " ".join(good)
            if include_not_ir and not rb_mod.RX_RB.search(snip): continue
            for k, rx in rx_dict.items():
                if rx.search(snip): ev[k][c].append(dt_s)
    if include_not_ir:
        ev["not_deal"] = {c: [] for c in codes}
        ev["ir_yes"] = {c: [] for c in codes}
        ev["ir_no"] = {c: [] for c in codes}
        ph = ",".join("?" * len(codes))
        con = sqlite3.connect(f"file:{NOTICES_DB}?mode=ro", uri=True)
        for c, d, ttl in con.execute(f"SELECT sec_code, trade_date_avail, title FROM notices WHERE sec_code IN ({ph}) AND trade_date_avail >= '2024-11-01'", codes).fetchall():
            if re.search(r"定点|中标|重大合同|框架协议|供货|并购|收购|合资", ttl or ""):
                ev["not_deal"][c].append(d)
        con.close()
        con = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
        for c, d, ttl, ft in con.execute(f"SELECT sec_code, trade_date_avail, title, full_text FROM ir_qa WHERE sec_code IN ({ph}) AND trade_date_avail >= '2024-11-01'", codes).fetchall():
            t = (ttl or "") + " " + (ft or "")
            if not rb_mod.RX_RB.search(t): continue
            if (rb_mod.RX_DEEP.search(t) or rb_mod.RX_MID.search(t)) and not rb_mod.RX_SHAL.search(t): ev["ir_yes"][c].append(d)
            elif rb_mod.RX_SHAL.search(t): ev["ir_no"][c].append(d)
        con.close()
    for k in ev:
        for c in ev[k]: ev[k][c].sort()
    return ev


def has_ev(arr, lo, hi):
    import bisect
    return bisect.bisect_right(arr, hi) > bisect.bisect_left(arr, lo)


def cnt_ev(arr, lo, hi):
    import bisect
    return bisect.bisect_right(arr, hi) - bisect.bisect_left(arr, lo)


def run_plugin_audit(l1_name, mode, seg_to_codes, csi):
    segs = list(seg_to_codes.keys())
    codes = sorted({c for cs in seg_to_codes.values() for c in cs})
    px, mkt, sfc, zf, br = load_env(codes)
    po = px.pivot_table(index="dt", columns="c", values="ao")
    pc = px.pivot_table(index="dt", columns="c", values="ac")
    ph = px.pivot_table(index="dt", columns="c", values="ah")
    pl_m = px.pivot_table(index="dt", columns="c", values="al")
    pa = px.pivot_table(index="dt", columns="c", values="amount")
    pr = pc.pct_change(fill_method=None)
    vr5_m = pa.rolling(5, min_periods=3).mean() / pa.rolling(20, min_periods=10).mean()
    r20_m = pc / pc.shift(20) - 1.0
    r60_m = pc / pc.shift(60) - 1.0
    sfc_idx = sfc.set_index(["dt", "code6"])
    nm_map = sfc.sort_values("date").groupby("code6")["name"].last().to_dict()
    z_dates = {c: sorted(g["trade_date"].unique().tolist()) for c, g in zf.groupby("code6")}
    b_dates = {c: sorted(g["publish_date"].tolist()) for c, g in br.groupby("code")}
    dts = list(pc.index)

    if mode == "jiadian":
        ev = preindex_text_events(codes, nm_map, {"ov": jd_mod.RX_OV, "ern": jd_mod.RX_ERN, "pol": jd_mod.RX_POL}, False)
    else:
        ev = preindex_text_events(codes, nm_map, {"ov": rb_mod.RX_OV, "dm": rb_mod.RX_DM, "mid": rb_mod.RX_MID, "newc": rb_mod.RX_NEW}, True)

    recs = []
    for seg, cs in seg_to_codes.items():
        cs_ok = [c for c in cs if c in pc.columns]
        seg_r = pr[cs_ok].mean(axis=1); seg_vr = vr5_m[cs_ok].mean(axis=1)
        last_w = -99
        for i, td in enumerate(dts):
            if td < "2025-01-02" or td > "2026-12-10" or i + 1 >= len(dts): continue
            mk = mkt.get(td, np.nan)
            if not (np.isfinite(mk) and np.isfinite(seg_r.iat[i]) and np.isfinite(seg_vr.iat[i])): continue
            if (seg_r.iat[i] - mk) * 100 >= 1.5 and seg_vr.iat[i] >= 1.15 and (i - last_w) >= 8:
                last_w = i; bi = i + 1; bd = dts[bi]
                lo45 = (pd.Timestamp(td) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
                lo60 = dts[max(0, i - 59)]
                lo120 = (pd.Timestamp(td) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
                rows = []
                for c in cs_ok:
                    p0, o1 = pc.at[td, c], po.at[bd, c]
                    if not (np.isfinite(p0) and p0 > 0 and np.isfinite(o1) and o1 > 0): continue
                    gap = (o1 / p0 - 1) * 100
                    lim = 19.2 if c.startswith(("30", "68")) else 9.2
                    if gap >= lim: continue
                    if (td, c) in sfc_idx.index:
                        sr = sfc_idx.loc[(td, c)]
                        if isinstance(sr, pd.DataFrame): sr = sr.iloc[-1]
                        if bool(sr["is_st"]): continue
                        fm = float(sr["real_free_mcap_yi"]) if pd.notna(sr["real_free_mcap_yi"]) else np.nan
                        a20 = float(sr["amt_20d_mean"]) if pd.notna(sr["amt_20d_mean"]) else np.nan
                        fh = float(sr["fund_hold_pct_float"]) if pd.notna(sr["fund_hold_pct_float"]) else 0.0
                    else:
                        fm, a20, fh = np.nan, np.nan, 0.0
                    e5, e10, e20 = min(bi + 4, len(dts) - 1), min(bi + 9, len(dts) - 1), min(bi + 19, len(dts) - 1)
                    rows.append(dict(
                        code=c, name=nm_map.get(c, c), gap=gap, fm=fm, a20=a20, fh=fh,
                        vr5=float(vr5_m.at[td, c]) if pd.notna(vr5_m.at[td, c]) else np.nan,
                        r20=float(r20_m.at[td, c]) if pd.notna(r20_m.at[td, c]) else np.nan,
                        r60=float(r60_m.at[td, c]) if pd.notna(r60_m.at[td, c]) else np.nan,
                        zd60=cnt_ev(z_dates.get(c, []), lo60, td), br120=cnt_ev(b_dates.get(c, []), lo120, td),
                        d5=(pc.at[dts[e5], c] / o1 - 1) * 100, d10=(pc.at[dts[e10], c] / o1 - 1) * 100, d20=(pc.at[dts[e20], c] / o1 - 1) * 100,
                    ))
                if len(rows) < 4: continue
                df = pd.DataFrame(rows)
                eff_k = min(3, len(df))
                liq = df.fm.ge(20) & df.a20.ge(1.0)
                if liq.sum() < eff_k: liq = df.fm.ge(15) & df.a20.ge(0.8)
                if liq.sum() < eff_k: liq = pd.Series(True, index=df.index)
                co, c10, c20 = csi.get(bd, (np.nan, np.nan))[0], csi.get(dts[e10], (np.nan, np.nan))[1], csi.get(dts[e20], (np.nan, np.nan))[1]
                cr10 = (c10 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c10) else np.nan
                cr20 = (c20 / co - 1) * 100 if np.isfinite(co) and co > 0 and np.isfinite(c20) else np.nan

                if mode == "jiadian":
                    cm = liq & (~df.name.isin(jd_mod.FS_BAD_OEM))
                    if cm.sum() < eff_k: cm = liq
                    cand = df[cm].copy().reset_index(drop=True)
                    g_sc = np.where((cand.gap >= 0) & (cand.gap < 2), 0.50, np.where(cand.gap >= 2, -1.0, -0.15))
                    sc_base = (0.55 * (np.isfinite(cand.fm) & (cand.fm >= 40)).astype(float)
                               + 0.55 * (np.isfinite(cand.vr5) & (cand.vr5 < 1.5)).astype(float)
                               + 0.55 * ((~np.isfinite(cand.r20)) | (cand.r20 < 0.08)).astype(float) + g_sc
                               + 0.90 * (cand.zd60 >= 15).astype(float) - 0.30 * (cand.zd60 <= 3).astype(float)
                               + 0.85 * cand.name.isin(jd_mod.FS_UNDERLINED).astype(float)
                               + 0.40 * cand.name.isin(jd_mod.FS_INST_CORE).astype(float)
                               + 0.55 * cand.name.isin(jd_mod.FS_YOUZI_CORE).astype(float))
                    sc_full = sc_base.copy()
                    for idx_i, rr in cand.iterrows():
                        if has_ev(ev["ern"][rr.code], lo45, td): sc_full[idx_i] += 0.30
                        if has_ev(ev["ov"][rr.code], lo45, td): sc_full[idx_i] += 0.20
                        if has_ev(ev["pol"][rr.code], lo45, td): sc_full[idx_i] -= 0.40
                    t_base = cand.assign(sc=sc_base).sort_values("sc", ascending=False).head(eff_k)
                    t_full = cand.assign(sc=sc_full).sort_values("sc", ascending=False).head(eff_k)
                    recs.append(dict(seg=seg, rev=seg in jd_mod.REV4, yr=bd[:4], p10=df.d10.mean(), p20=df.d20.mean(),
                                     b10=t_base.d10.mean(), b20=t_base.d20.mean(), f10=t_full.d10.mean(), f20=t_full.d20.mean(),
                                     f10_net=t_full.d10.mean() - COST - cr10, f20_net=t_full.d20.mean() - COST - cr20))
                else:
                    cm = liq & (df.br120 < 7) & (~df.name.isin(rb_mod.FEISHU_EXCLUDE_NMS))
                    if cm.sum() < eff_k: cm = liq & (~df.name.isin(rb_mod.FEISHU_EXCLUDE_NMS))
                    if cm.sum() < eff_k: cm = liq
                    cand = df[cm].copy().reset_index(drop=True)
                    r60_a = cand.r60.to_numpy(dtype=float)
                    q75 = np.nanpercentile(r60_a, 75) if np.isfinite(r60_a).sum() >= 4 else 999.0
                    not_s60 = ((~np.isfinite(r60_a)) | (r60_a <= q75)).astype(float)
                    sc_v1 = (1.0 * rank_pct(cand.gap.to_numpy(float)) + 0.6 * rank_pct(cand.vr5.to_numpy(float))
                             + 0.5 * (np.isfinite(cand.fm) & (cand.fm <= 120)).astype(float) + 0.4 * not_s60
                             + 0.3 * (cand.br120 == 0).astype(float) - 0.8 * (cand.br120 >= 7).astype(float)
                             - 0.4 * (cand.zd60 >= 20).astype(float) - 0.3 * (np.isfinite(cand.fh) & (cand.fh >= 10)).astype(float)
                             + 0.15 * cand.name.isin(rb_mod.FEISHU_UNDERLINED_NMS).astype(float))
                    sc_v2 = sc_v1.copy()
                    for idx_i, rr in cand.iterrows():
                        ov = has_ev(ev["ov"][rr.code], lo45, td); dm = has_ev(ev["dm"][rr.code], lo45, td)
                        if ov and not dm: sc_v2[idx_i] += 0.30
                        elif ov: sc_v2[idx_i] += 0.15
                        elif dm: sc_v2[idx_i] -= 0.25
                        if (rr.zd60 <= 5 or has_ev(ev["newc"][rr.code], lo45, td)) and has_ev(ev["mid"][rr.code], lo45, td): sc_v2[idx_i] += 0.35
                        if has_ev(ev["not_deal"][rr.code], lo45, td): sc_v2[idx_i] += 0.35
                        if has_ev(ev["ir_yes"][rr.code], lo45, td): sc_v2[idx_i] += 0.30
                        elif has_ev(ev["ir_no"][rr.code], lo45, td): sc_v2[idx_i] -= 0.30
                    t1 = cand.assign(sc=sc_v1).sort_values("sc", ascending=False).head(eff_k)
                    t2 = cand.assign(sc=sc_v2).sort_values("sc", ascending=False).head(eff_k)
                    recs.append(dict(seg=seg, rev=True, yr=bd[:4], p10=df.d10.mean(), p20=df.d20.mean(),
                                     b10=t1.d10.mean(), b20=t1.d20.mean(), f10=t2.d10.mean(), f20=t2.d20.mean(),
                                     f10_net=t2.d10.mean() - COST - cr10, f20_net=t2.d20.mean() - COST - cr20))
    rd = pd.DataFrame(recs)
    print(f"\n=== 现网插件端到端 2Y 实测：{l1_name} ({mode}) 波次={len(rd)} ===")
    slices = [("全L1", rd), ("2025", rd[rd.yr == "2025"]), ("2026", rd[rd.yr == "2026"])]
    if mode == "jiadian":
        slices += [("已审4环节", rd[rd.rev]), ("未审3环节", rd[~rd.rev])]
    for lbl, g in slices:
        if len(g) == 0: continue
        print(f"  {lbl:8} n={len(g):3d} | 无催化版 D10超池={(g.b10-g.p10).mean():+5.2f}% D20超池={(g.b20-g.p20).mean():+5.2f}% | 现网完整版 D10={g.f10.mean():+5.2f}%(超池{(g.f10-g.p10).mean():+5.2f}%,净超300 {g.f10_net.mean():+5.2f}%) D20={g.f20.mean():+5.2f}%(超池{(g.f20-g.p20).mean():+5.2f}%,净超300 {g.f20_net.mean():+5.2f}%) | 催化增量D20={(g.f20-g.b20).mean():+5.2f}%")


if __name__ == "__main__":
    pools = json.loads(POOLS_JSON.read_text())
    csi = load_csi300()
    jd_segs = {s["seg"]: [str(c)[:6] for c in s["codes"]] for s in pools["l1_segments"]["家电家居与轻工纺服出海"]}
    rb_segs = {s["seg"]: [str(c)[:6] for c in s["codes"]] for s in pools["l1_segments"]["人形机器人与具身智能"]}
    run_plugin_audit("家电家居与轻工纺服出海", "jiadian", jd_segs, csi)
    run_plugin_audit("人形机器人与具身智能", "robotics", rb_segs, csi)
