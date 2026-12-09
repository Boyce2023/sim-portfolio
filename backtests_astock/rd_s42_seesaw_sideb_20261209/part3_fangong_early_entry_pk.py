#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part3_fangong_early_entry_pk.py — Exact M4 head-to-head audit: Original T0_TAPE vs V2/V3 early entry (2-4d lead) & ablation."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent

PB_PARQ = SIM / "data/v3_deps/policy_bottom_daily_pit_2016_2026.parquet"
PANEL_PARQ = SIM / "backtests_astock2/midboard_wipeout_vs_beta_seesaw_20261208/daily_seesaw_panel.parquet"
FEAT_PARQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
FUND_PARQ = SIM / "data/a_fundamentals_pit_2015_2026.parquet"
IDX_JSON = SIM / "data/rd049_index_kline_cache.json"

def build_market_panel() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    pb = pd.read_parquet(PB_PARQ)
    pb["date"] = pb["date"].astype(str).str[:10]
    pb = pb.set_index("date").sort_index()
    pan = pd.read_parquet(PANEL_PARQ)
    pan.index = pan.index.astype(str).str[:10]

    feat = pq.read_table(
        FEAT_PARQ,
        columns=["date","code6","name","is_st","listed_days","open","high","low","close","pre_close",
                 "ret","open_ret","amt_yi","amt_20d_mean","float_mv_yi","is_zt","is_yizi","is_dt"]
    ).to_pandas()
    feat["date"] = feat["date"].astype(str).str[:10]
    feat = feat.sort_values(["code6","date"])
    g = feat.groupby("code6", sort=False)
    feat["hi60_pre"] = g["high"].transform(lambda s: s.rolling(60, min_periods=20).max()).shift(1)
    feat["hi20_pre"] = g["high"].transform(lambda s: s.rolling(20, min_periods=10).max()).shift(1)
    feat["ma5_pre"] = g["close"].transform(lambda s: s.rolling(5, min_periods=5).mean()).shift(1)
    feat["amt20_pre"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=10).mean()).shift(1)
    feat["r1_m1"] = g["ret"].shift(1)
    feat["dd60_pre"] = feat["pre_close"] / feat["hi60_pre"] - 1.0
    feat["dd20_pre"] = feat["pre_close"] / feat["hi20_pre"] - 1.0
    feat["bias5_pre"] = feat["pre_close"] / feat["ma5_pre"] - 1.0
    feat["amtr20"] = feat["amt_yi"] / feat["amt20_pre"].replace(0, np.nan)
    feat["t1_open"] = g["open"].shift(-1)
    feat["t1_open_ret"] = g["open_ret"].shift(-1)
    feat["t1_yizi"] = g["is_yizi"].shift(-1).fillna(False)
    for h in (1, 3, 5, 8):
        feat[f"t{h}_close"] = g["close"].shift(-h)
        feat[f"t{h}_dt"] = g["is_dt"].shift(-h).fillna(False)
    feat["t6_open"] = g["open"].shift(-6)

    non_bj = (~feat["code6"].str.startswith(("8","4","92"))) & (~feat["is_st"].eq(True))
    mkt_f = feat[non_bj].groupby("date").agg(ew_ret_f=("ret","mean"), up_ratio_f=("ret", lambda s: (s > 0).mean()))
    p = pan.join(mkt_f, how="left")
    for col in ("chinext_cc_ret","csi300_cc_ret","csi1000_cc_ret","up_ratio","ew_dd60","csi300_dd60"):
        if col in pb.columns:
            p[col] = pb[col].reindex(p.index)
    # Fill post-PB dates (late Nov-Dec 2026) from rd049_index_kline_cache.json + feat
    ik = json.load(open(IDX_JSON))
    for secid, nm in [("sz399006","chinext"),("sh000300","csi300"),("sh000852","csi1000")]:
        if secid in ik:
            s = pd.Series({str(k)[:10]: float(v) for k, v in ik[secid].items()}).sort_index()
            sr = s.pct_change()
            p[f"{nm}_cc_ret"] = p[f"{nm}_cc_ret"].fillna(sr.reindex(p.index))
            if nm == "csi300":
                dd = s / s.rolling(60, min_periods=10).max() - 1.0
                p["csi300_dd60"] = p["csi300_dd60"].fillna(dd.reindex(p.index))
    p["up_ratio"] = p["up_ratio"].fillna(p["up_ratio_f"])
    ew_nav = (1.0 + p["ew_ret"].fillna(p["ew_ret_f"]).fillna(0.0)).cumprod()
    p["ew_dd60"] = p["ew_dd60"].fillna(ew_nav / ew_nav.rolling(60, min_periods=10).max() - 1.0)
    p["pre_ew_dd60"] = p["ew_dd60"].shift(1).rolling(3, min_periods=1).min()
    p["pre_c3_dd60"] = p["csi300_dd60"].shift(1).rolling(3, min_periods=1).min()
    c3_nav = (1.0 + p["csi300_cc_ret"].fillna(p["c3_ret"]).fillna(0.0)).cumprod()
    p["c3_fwd5"] = c3_nav.shift(-5) / c3_nav - 1.0
    p["is_tb_wipe"] = (p["cand34_cnt"] >= 3) & (p["promo34_cnt"] == 0) & (p["c3_ret"] <= 0)
    p["is_any_wipe"] = (p["cand34_cnt"] >= 3) & (p["promo34_cnt"] == 0)
    p["tb_5d"] = p["is_tb_wipe"].rolling(5, min_periods=1).max().fillna(0).astype(int)
    p["wipe_5d"] = p["is_any_wipe"].rolling(5, min_periods=1).max().fillna(0).astype(int)

    df_f = pd.read_parquet(FUND_PARQ, columns=["ticker","PUBLISHNAME","NOTICE_DATE"]).sort_values("NOTICE_DATE").drop_duplicates("ticker", keep="last")
    sw2_map = dict(zip(df_f["ticker"].astype(str).str[:6], df_f["PUBLISHNAME"].fillna("未知").astype(str)))
    return p, feat, sw2_map

def score_day_m4(feat_day: pd.DataFrame, sw2_map: dict[str, str], cost: float = 0.003) -> dict | None:
    if feat_day.empty:
        return None
    non_bj = feat_day[(~feat_day["code6"].str.startswith(("8","4","92"))) & (~feat_day["is_st"].eq(True))].copy()
    non_bj["sw2"] = non_bj["code6"].map(sw2_map).fillna("未知")
    sw_valid = non_bj[non_bj["sw2"] != "未知"]
    sw_br = sw_valid.groupby("sw2")["ret"].apply(lambda s: (s >= 0.05).mean() if len(s) >= 3 else 0.0).to_dict()
    sw_rk = sw_valid.groupby("sw2")["ret"].rank(pct=True)
    rk_map = dict(zip(sw_valid["code6"], sw_rk))

    sub = feat_day[feat_day["code6"].str.startswith(("300","301","688","689")) & (~feat_day["is_st"].eq(True))].copy()
    sub = sub[(sub["listed_days"] >= 30) & (sub["close"] >= 1.5) & (sub["amt_20d_mean"] >= 2.0)]
    rng = np.maximum(sub["high"] - sub["low"], 1e-6)
    sub["upsh"] = (sub["high"] - np.maximum(sub["open"], sub["close"])) / rng
    sub = sub[(sub["dd60_pre"] <= -0.20) & (sub["ret"] >= 0.05) & (sub["upsh"] < 0.25) & (~sub["t1_yizi"]) & (sub["t1_open_ret"] >= -0.03) & (sub["t1_open_ret"] < 0.06)].copy()
    if sub.empty:
        return None
    b5 = sub["bias5_pre"].fillna(0.0)
    r1m = sub["r1_m1"].fillna(0.0)
    d20 = sub["dd20_pre"].fillna(0.0)
    p1 = np.where(b5 <= -0.08, 4, np.where(b5 <= -0.04, 2, np.where(b5 > 0.01, -2, 0))) + np.where(r1m <= -0.03, 2, np.where(r1m > 0.03, -2, 0)) + np.where(d20 <= -0.25, 2, 0)
    r1_pts = np.clip(np.floor(sub["ret"] * 100.0) - 5, 0, 15)
    up = sub["upsh"]
    amtr = sub["amtr20"].fillna(1.0)
    p2 = r1_pts + np.where(sub["ret"] >= 0.197, 3, 0) + np.where(up <= 0.05, 3, np.where(up <= 0.12, 1, np.where(up >= 0.18, -3, 0))) + np.where((amtr >= 1.2) & (amtr <= 4.5), 2, np.where(amtr < 0.8, -1, 0))
    in_rk = sub["code6"].map(rk_map).fillna(0.5)
    sbr = sub["code6"].map(sw2_map).map(sw_br).fillna(0.0)
    p3 = np.where(in_rk >= 0.90, 3, np.where(in_rk >= 0.75, 1, np.where(in_rk < 0.40, -2, 0))) + np.where(sbr >= 0.45, 2, 0)
    gap = sub["t1_open_ret"]
    lfmv = np.log(np.maximum(sub["float_mv_yi"].fillna(50.0), 0.1))
    p6 = np.where((gap >= -0.025) & (gap <= 0.035), 3, np.where(gap >= 0.05, -2, 0)) + np.where(lfmv <= 4.3, 2, np.where(lfmv >= 5.5, -2, 0))
    sub["m4"] = 60 + p1 + p2 + p3 + p6 + np.minimum(sub["amt_20d_mean"], 50.0) * 1e-4

    def _ret_h(df_s: pd.DataFrame, h: int) -> float:
        ex = np.where(df_s[f"t{h}_dt"], df_s["t6_open"].fillna(df_s[f"t{h}_close"]) if h == 5 else df_s[f"t{h}_close"], df_s[f"t{h}_close"])
        return float(np.nanmean(ex / (df_s["t1_open"] * 1.002) - 1.0 - cost))

    top3 = sub.sort_values("m4", ascending=False).head(3)
    return {
        "n_pool": len(sub), "top3": [f"{r.code6}{r.name}" for r in top3.itertuples()],
        "m4_h1": _ret_h(top3, 1), "m4_h3": _ret_h(top3, 3), "m4_h5": _ret_h(top3, 5), "m4_h8": _ret_h(top3, 8),
        "pool_h5": _ret_h(sub, 5),
    }

def run_cooldown(p: pd.DataFrame, mask: pd.Series, cd: int = 8) -> list[str]:
    dts = list(p.index)
    out, last = [], -999
    m = mask.fillna(False).to_numpy(bool)
    for i, d in enumerate(dts):
        if m[i] and (i - last > cd):
            out.append(d); last = i
    return out

def main() -> None:
    p, feat, sw2_map = build_market_panel()
    p = p[(p.index >= "2021-11-15") & (p.index <= "2026-12-01")].copy()
    all_dts = list(p.index)
    d2i = {d: i for i, d in enumerate(all_dts)}

    deep = (p["pre_ew_dd60"] <= -0.06) | (p["pre_c3_dd60"] <= -0.06)
    orig_m = ((p["chinext_cc_ret"] >= 0.035) | (p["csi300_cc_ret"] >= 0.025) | (p["csi1000_cc_ret"] >= 0.035)) & (p["up_ratio"] >= 0.82) & deep
    v2_m = (p["tb_5d"] == 1) & (p["up_ratio"] >= 0.80) & (p["ew_ret"] >= 0.015) & deep
    v3_m = (p["wipe_5d"] == 1) & (p["up_ratio"] >= 0.82) & ((p["csi1000_cc_ret"] >= 0.020) | (p["ew_ret"] >= 0.020)) & deep
    slow2_nowipe = (p["up_ratio"] >= 0.80) & (p["ew_ret"] >= 0.015) & deep
    slow3_nowipe = (p["up_ratio"] >= 0.82) & ((p["csi1000_cc_ret"] >= 0.020) | (p["ew_ret"] >= 0.020)) & deep

    strats = {
        "A_原版反攻(T0_TAPE)": orig_m,
        "B_团灭慢涨V2(独立跑)": v2_m,
        "C_团灭中涨V3(独立跑)": v3_m,
        "D_原版OR_V2(先手抢跑8日冷却)": orig_m | v2_m,
        "E_原版OR_V3(先手抢跑8日冷却)": orig_m | v3_m,
        "F_消融_原版OR纯慢涨V2无团灭": orig_m | slow2_nowipe,
        "G_消融_原版OR纯中涨V3无团灭": orig_m | slow3_nowipe,
    }
    trig_map = {k: run_cooldown(p, m, 8) for k, m in strats.items()}
    need_dts = sorted({d for v in trig_map.values() for d in v} | set(p.index[v2_m | v3_m | orig_m | slow2_nowipe | slow3_nowipe]))
    feat_by_d = {d: g for d, g in feat[feat["date"].isin(need_dts)].groupby("date", sort=False)}
    cache = {d: score_day_m4(feat_by_d.get(d, pd.DataFrame()), sw2_map, 0.003) for d in need_dts}

    def summ(dts: list[str]) -> dict:
        rows = [(d, cache[d]["m4_h5"], cache[d]["m4_h3"], cache[d]["pool_h5"], float(p.loc[d, "c3_fwd5"])) for d in dts if cache.get(d)]
        df = pd.DataFrame(rows, columns=["dt","h5","h3","pool","c3"])
        d3y = df[df["dt"] >= "2024-01-01"]; d26 = df[df["dt"] >= "2026-01-01"]
        comp = float(np.prod(1.0 + df["h5"]) - 1.0) if len(df) else 0.0
        ex = float((df["h5"] - df["c3"]).mean()) if len(df) else 0.0
        return {
            "n": len(df), "avg5": round(df["h5"].mean()*100,2), "med5": round(df["h5"].median()*100,2),
            "wr5": round((df["h5"]>0).mean()*100,1), "comp5": round(comp*100,1), "min5": round(df["h5"].min()*100,2),
            "ex300": round(ex*100,2), "pool5": round(df["pool"].mean()*100,2),
            "n3y": len(d3y), "avg3y": round(d3y["h5"].mean()*100,2) if len(d3y) else 0.0, "wr3y": round((d3y["h5"]>0).mean()*100,1) if len(d3y) else 0.0,
            "n26": len(d26), "avg26": round(d26["h5"].mean()*100,2) if len(d26) else 0.0, "wr26": round((d26["h5"]>0).mean()*100,1) if len(d26) else 0.0,
        }

    print("=== 1. 精确 M4_PureTape_Integer Top3 收益与胜率总对比 (2021-11-15 至 2026-12-01, 30bps) ===")
    res_tbl = {}
    for k, dts in trig_map.items():
        s = summ(dts); res_tbl[k] = {"stats": s, "dates": dts}
        print(f"  {k:28s} | N={s['n']:2d} 均={s['avg5']:+6.2f}% 中位={s['med5']:+6.2f}% 胜={s['wr5']:5.1f}% 复利={s['comp5']:+7.1f}% 最差={s['min5']:+6.2f}% 超300={s['ex300']:+6.2f}% 池均={s['pool5']:+5.2f}% | 3Y({s['n3y']:2d})={s['avg3y']:+6.2f}%/{s['wr3y']:4.1f}% | 26({s['n26']:2d})={s['avg26']:+6.2f}%/{s['wr26']:4.1f}%")

    orig_dts = trig_map["A_原版反攻(T0_TAPE)"]
    print(f"\n=== 2. 原版反攻实测触发日 (N={len(orig_dts)}): {orig_dts} ===")
    for tag, m_extra in [("V2_团灭慢涨", v2_m), ("V3_团灭中涨", v3_m), ("纯慢涨V2无团灭", slow2_nowipe)]:
        edts = run_cooldown(p, m_extra & (~orig_m), 8)
        early_pairs, after_pairs, solo = [], [], []
        for ed in edts:
            ei = d2i[ed]
            nxt = [od for od in orig_dts if 0 < d2i[od] - ei <= 6]
            prv = [od for od in orig_dts if 0 < ei - d2i[od] <= 6]
            if not cache.get(ed): continue
            if nxt:
                od = nxt[0]
                early_pairs.append((ed, od, d2i[od]-ei, cache[ed]["m4_h5"]*100, cache[od]["m4_h5"]*100, cache[ed]["pool_h5"]*100, cache[od]["pool_h5"]*100, cache[ed]["top3"], cache[od]["top3"]))
            elif prv:
                od = prv[0]
                after_pairs.append((ed, od, ei-d2i[od], cache[ed]["m4_h5"]*100, cache[od]["m4_h5"]*100))
            else:
                solo.append((ed, cache[ed]["m4_h5"]*100, cache[ed]["pool_h5"]*100, cache[ed]["top3"]))
        print(f"\n--- [{tag}] 拆解 (总非同日触发={len(edts)}: 抢跑原版={len(early_pairs)}, 原版后滞后={len(after_pairs)}, 纯独立未遇原版={len(solo)}) ---")
        if early_pairs:
            print(f"  [抢跑原版前1-6天] 抢跑均={np.mean([x[3] for x in early_pairs]):+.2f}% 胜={np.mean([x[3]>0 for x in early_pairs])*100:.1f}% (池均={np.mean([x[5] for x in early_pairs]):+.2f}%) VS 等原版均={np.mean([x[4] for x in early_pairs]):+.2f}% 胜={np.mean([x[4]>0 for x in early_pairs])*100:.1f}% (池均={np.mean([x[6] for x in early_pairs]):+.2f}%)")
            for ep in early_pairs:
                print(f"    提前{ep[2]}天: {ep[0]}({ep[3]:+.2f}%, 池{ep[5]:+.2f}%) vs 原版{ep[1]}({ep[4]:+.2f}%, 池{ep[6]:+.2f}%) | 差={ep[3]-ep[4]:+.2f}pp")
        if solo:
            print(f"  [纯独立未遇原版] N={len(solo)} 均={np.mean([x[1] for x in solo]):+.2f}% 胜={np.mean([x[1]>0 for x in solo])*100:.1f}% (池均={np.mean([x[2] for x in solo]):+.2f}%)")
            for s in solo:
                print(f"    独立日: {s[0]} M4={s[1]:+.2f}% 池={s[2]:+.2f}% {s[3]}")
    (OUT_DIR / "part3_fangong_early_entry_pk.json").write_text(json.dumps(res_tbl, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
