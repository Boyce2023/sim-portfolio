#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_tgb_v1_4track_audit.py — 4-Track PIT Accuracy Backtest for Taoguba KOL Structured Views (V1)."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/taoguba_kol_v1_accuracy_audit_20261210"
OUT.mkdir(parents=True, exist_ok=True)

SV_PQ = SIM / "data/tgb_kol_structured_views.parquet"
MV_PQ = SIM / "data/tgb_kol_market_theme_views.parquet"
ROSTER_JSON = SIM / "data/tgb_kol_roster.json"
SCORECARD_JSON = SIM / "data/tgb_kol_confidence_scorecard.json"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
S44_LEDGER = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit/fm_trade_ledger_s44.csv"
FEE_RT = 0.0080  # D15 strict 80bps roundtrip

sys.path.insert(0, str(SIM / "scripts"))
from tgb_kol_scorecard_lib import atomic_write_json, build_scorecard


def load_market_and_prices(min_dt: str, target_codes: set[str]):
    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    c300_px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw.items()}
    c300_dts = sorted(c300_px.keys())
    c300_ret = {c300_dts[i]: (c300_px[c300_dts[i]] / c300_px[c300_dts[i - 1]] - 1.0) for i in range(1, len(c300_dts)) if c300_px[c300_dts[i - 1]] > 0}

    cols = ["date", "code6", "board_type", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "amt_yi", "streak"]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["date"] >= min_dt].copy()

    # Daily market breadth for Track 3
    sfc_m = sfc[sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].sort_values(["code6", "date"])
    same_p = sfc_m["code6"] == sfc_m["code6"].shift(1)
    sfc_m["prev_zt"] = same_p & sfc_m["is_zt"].shift(1).eq(True)
    dm = sfc_m.groupby("date").agg(
        mkt_n=("code6", "count"),
        up_n=("ret", lambda x: int((x > 0).sum())),
        zt_n=("is_zt", "sum"),
        dt_n=("is_dt", "sum"),
        amt_t=("amt_yi", lambda x: float(x.sum()) / 10000.0),
    ).sort_index()
    dm["up_ratio"] = dm["up_n"] / dm["mkt_n"].clip(lower=1) * 100.0
    dm["prev_zt_prem"] = sfc_m[sfc_m["prev_zt"]].groupby("date")["ret"].mean() * 100.0
    dm["c300_ret%"] = pd.Series(c300_ret) * 100.0

    # Per-stock lookup for target_codes
    sub = sfc[sfc["code6"].isin(target_codes)].sort_values(["code6", "date"], kind="mergesort")
    px_by_c = {}
    for c6, g in sub.groupby("code6", sort=False):
        dts = g["date"].tolist()
        px_by_c[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "ac": g["adj_close"].to_numpy(float),
            "qfq": g["qfq_factor"].fillna(1.0).to_numpy(float),
            "ret": g["ret"].fillna(0.0).to_numpy(float), "open_ret": g["open_ret"].fillna(0.0).to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool), "is_yizi": g["is_yizi"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "amt": g["amt_yi"].fillna(0.0).to_numpy(float),
            "is_20": str(c6).startswith(("30", "68")),
        }
    return px_by_c, dm, c300_px


def resolve_pit_views(sv: pd.DataFrame) -> pd.DataFrame:
    """Strictly keep PIT open-tradable non-recap views; resolve same-(kol, buy_date, code6) comment overrides."""
    d = sv.copy()
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["target_buy_date"] = d["target_buy_date"].astype(str).str[:10]
    d["pub_dt"] = d["pub_dt"].astype(str)
    # Hard PIT gate: tradable_at_open == True AND valid 6-digit A-share code
    m = (
        d["tradable_at_open"].fillna(False).astype(bool)
        & (~d["is_hindsight_recap"].fillna(True).astype(bool))
        & d["code6"].str.match(r"^(00|60|30|68)\d{4}$")
    )
    d = d[m].sort_values(["kol", "target_buy_date", "code6", "pub_dt"], kind="mergesort")
    # Latest pre-09:24 fragment overrides earlier fragments for same (kol, buy_date, code6)
    d = d.drop_duplicates(["kol", "target_buy_date", "code6"], keep="last").reset_index(drop=True)
    return d


def eval_stock_outcomes(df: pd.DataFrame, px_by_c: dict, c300_px: dict[str, float]) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        c6, bd = r.code6, r.target_buy_date
        dc = px_by_c.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        k = dc["d2i"][bd]
        n = len(dc["dates"])
        if k < 1 or dc["amt"][k] <= 0 or dc["open"][k] <= 0 or dc["close"][k] <= 0:
            continue
        op_ret = float(dc["open_ret"][k])
        zt_lim = 0.195 if dc["is_20"] else 0.096
        dt_lim = -0.195 if dc["is_20"] else -0.096
        unbuyable_zt = bool(dc["is_yizi"][k] and dc["is_zt"][k]) or (op_ret >= zt_lim)
        unbuyable_dt = bool(dc["is_yizi"][k] and dc["is_dt"][k]) or (op_ret <= dt_lim)

        # Adjusted open on D0
        ratio_oc = dc["open"][k] / dc["close"][k]
        ao_k = dc["ac"][k] * ratio_oc

        # D0 full day ret (from T-1 close -> D0 close), D0->D1 close, D0->D3 close (holder/warning perspective)
        d0_ret = float(dc["ret"][k]) * 100.0
        d1_hold = (dc["ac"][k + 1] / dc["ac"][k - 1] - 1.0) * 100.0 if k + 1 < n else np.nan
        d3_hold = (dc["ac"][min(k + 3, n - 1)] / dc["ac"][k - 1] - 1.0) * 100.0 if k + 2 < n else np.nan

        # Tradable buy at D0 open -> sell D1 close (defer if D1 is yizi DT) minus 80bps
        r_t1, r_t3, ex300_t1, ex300_t3 = np.nan, np.nan, np.nan, np.nan
        if k + 1 < n and ao_k > 0:
            ex_i = k + 1
            while ex_i < n - 1 and bool(dc["is_yizi"][ex_i] and dc["is_dt"][ex_i]):
                ex_i += 1
            r_t1 = ((dc["ac"][ex_i] / ao_k) * (1.0 - FEE_RT) - 1.0) * 100.0
            d_prev, d_ex = dc["dates"][k - 1], dc["dates"][ex_i]
            if d_prev in c300_px and d_ex in c300_px and c300_px[d_prev] > 0:
                ex300_t1 = r_t1 - (c300_px[d_ex] / c300_px[d_prev] - 1.0) * 100.0
        if k + 3 < n and ao_k > 0:
            ex3 = k + 3
            while ex3 < n - 1 and bool(dc["is_yizi"][ex3] and dc["is_dt"][ex3]):
                ex3 += 1
            r_t3 = ((dc["ac"][ex3] / ao_k) * (1.0 - FEE_RT) - 1.0) * 100.0
            d_prev, d_ex3 = dc["dates"][k - 1], dc["dates"][ex3]
            if d_prev in c300_px and d_ex3 in c300_px and c300_px[d_prev] > 0:
                ex300_t3 = r_t3 - (c300_px[d_ex3] / c300_px[d_prev] - 1.0) * 100.0

        # Mechanical trigger condition matching (strictly causal at 09:25 open!)
        tc = str(r.trigger_condition)
        tp = str(r.trigger_polarity)
        if tc == "strong_to_strong" or tp == "open_up_strong":
            cond_met = (op_ret >= 0.020) and (not unbuyable_zt)
        elif tc == "weak_to_strong" or tp == "open_flat_red":
            cond_met = (op_ret >= 0.0) and (not unbuyable_zt)
        elif tc == "dip_support" or tp == "open_deep_dip":
            cond_met = (op_ret <= 0.0) and (not unbuyable_dt)
        else:
            cond_met = not unbuyable_zt

        rows.append({
            "kol": r.kol, "tier": r.tier, "buy_date": bd, "code6": c6, "stock_name": r.stock_name,
            "match_source": r.match_source, "stance": r.stance, "delta_type": r.delta_type,
            "trigger_condition": tc, "trigger_polarity": tp, "conviction": getattr(r, "conviction", ""),
            "op_ret%": round(op_ret * 100.0, 2), "buyable": (not unbuyable_zt), "cond_met": bool(cond_met),
            "d0_ret%": round(d0_ret, 2), "d1_hold%": round(d1_hold, 2) if pd.notna(d1_hold) else np.nan,
            "d3_hold%": round(d3_hold, 2) if pd.notna(d3_hold) else np.nan,
            "r_t1%": round(r_t1, 2) if pd.notna(r_t1) else np.nan,
            "r_t3%": round(r_t3, 2) if pd.notna(r_t3) else np.nan,
            "ex300_t1%": round(ex300_t1, 2) if pd.notna(ex300_t1) else np.nan,
            "ex300_t3%": round(ex300_t3, 2) if pd.notna(ex300_t3) else np.nan,
        })
    return pd.DataFrame(rows)


def _agg_bull(sub: pd.DataFrame) -> dict:
    s = sub[sub["buyable"] & sub["r_t1%"].notna()]
    if s.empty:
        return {"n": 0, "days": 0, "wr%": np.nan, "dew_t1%": np.nan, "ex300_t1%": np.nan, "dew_t3%": np.nan, "bl7%": np.nan}
    g1 = s.groupby("buy_date")["r_t1%"].mean()
    ge = s.groupby("buy_date")["ex300_t1%"].mean()
    g3 = s.groupby("buy_date")["r_t3%"].mean()
    r1 = s["r_t1%"].to_numpy(float)
    return {
        "n": int(len(s)), "days": int(len(g1)),
        "wr%": round(float((r1 > 0).mean() * 100.0), 1),
        "dew_t1%": round(float(g1.mean()), 2),
        "ex300_t1%": round(float(ge.mean()), 2) if ge.notna().any() else np.nan,
        "dew_t3%": round(float(g3.mean()), 2) if g3.notna().any() else np.nan,
        "bl7%": round(float((r1 <= -7.0).mean() * 100.0), 1),
    }


def _agg_bear(sub: pd.DataFrame) -> dict:
    s = sub[sub["d0_ret%"].notna()]
    if s.empty:
        return {"bear_n": 0, "avoid_wr%": np.nan, "d0_avg%": np.nan, "d1_avg%": np.nan, "drop5%": np.nan}
    r0 = s["d0_ret%"].to_numpy(float)
    r1 = s["d1_hold%"].dropna().to_numpy(float)
    return {
        "bear_n": int(len(s)),
        "avoid_wr%": round(float((r0 < 0).mean() * 100.0), 1),
        "d0_avg%": round(float(r0.mean()), 2),
        "d1_avg%": round(float(r1.mean()), 2) if len(r1) else np.nan,
        "drop5%": round(float((r0 <= -5.0).mean() * 100.0), 1),
    }


def run_tracks(out_df: pd.DataFrame, mv: pd.DataFrame, dm: pd.DataFrame) -> dict:
    as_of_close = str(dm.index.max())
    RECENT_CUT = (pd.Timestamp(as_of_close) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    print(f"Rolling window: as_of_close={as_of_close}, RECENT_CUT={RECENT_CUT} (30 calendar days)", flush=True)
    # --- Track 1: Overall stance & trigger condition & match_source breakdown ---
    print("\n=== [TRACK 1] 全部 PIT 观点按立场 / 条件 / 来源拆解 (扣80bps, 2026.05-12) ===")
    for lbl, m in [
        ("bullish_buy(直接看多可买)", out_df["stance"] == "bullish_buy"),
        ("conditional_watch(条件满足cond_met)", (out_df["stance"] == "conditional_watch") & out_df["cond_met"]),
        ("conditional_watch(条件未满足)", (out_df["stance"] == "conditional_watch") & (~out_df["cond_met"])),
        ("正向合计(buy+watch条件满足)", (out_df["stance"] == "bullish_buy") | ((out_df["stance"] == "conditional_watch") & out_df["cond_met"])),
        (f"正向-仅近30天(>={RECENT_CUT[5:]})", ((out_df["stance"] == "bullish_buy") | ((out_df["stance"] == "conditional_watch") & out_df["cond_met"])) & (out_df["buy_date"] >= RECENT_CUT)),
        ("正向-外号/暗语(alias_llm)", ((out_df["stance"] == "bullish_buy") | ((out_df["stance"] == "conditional_watch") & out_df["cond_met"])) & (out_df["match_source"] == "alias_llm")),
        ("正向-评论/图片OCR(comment+ocr)", ((out_df["stance"] == "bullish_buy") | ((out_df["stance"] == "conditional_watch") & out_df["cond_met"])) & (out_df["match_source"].isin(["comment", "ocr"]))),
        ("neutral_anchor(中性锚定)", out_df["stance"] == "neutral_anchor"),
    ]:
        st = _agg_bull(out_df[m])
        print(f"  {lbl:34s}: n={st['n']:4d} days={st['days']:3d} wr={st['wr%']}% dew_t1={st['dew_t1%']}% ex300={st['ex300_t1%']}% dew_t3={st['dew_t3%']}% bl7={st['bl7%']}%")

    # --- Track 2: Bearish / Sold warning accuracy ---
    print("\n=== [TRACK 2] 看空避坑与清仓警示准确率 (次日真实跌跌幅) ===")
    for lbl, m in [
        ("bearish_avoid(明确看空避坑)", out_df["stance"] == "bearish_avoid"),
        ("sold_exit(发帖提示已清仓)", out_df["stance"] == "sold_exit"),
        (f"看空+清仓-近30天(>={RECENT_CUT[5:]})", out_df["stance"].isin(["bearish_avoid", "sold_exit"]) & (out_df["buy_date"] >= RECENT_CUT)),
        ("对照: 正向看多票次日涨跌(d0_ret)", out_df["stance"].isin(["bullish_buy", "conditional_watch"])),
    ]:
        sb = _agg_bear(out_df[m])
        print(f"  {lbl:34s}: n={sb['bear_n']:4d} 下跌命中={sb['avoid_wr%']}% 次日均涨跌={sb['d0_avg%']}% 两日均={sb['d1_avg%']}% 跌超5%={sb['drop5%']}%")

    # --- Track 3: Market regime call accuracy ---
    m_pit = mv[mv["tradable_at_open"].fillna(False).astype(bool)].copy()
    m_pit["buy_date"] = m_pit["target_buy_date"].astype(str).str[:10]
    m_pit = m_pit.sort_values(["kol", "buy_date", "pub_dt"]).drop_duplicates(["kol", "buy_date"], keep="last")
    m_pit = m_pit.merge(dm.reset_index().rename(columns={"date": "buy_date"}), on="buy_date", how="inner")
    print("\n=== [TRACK 3] 大盘情绪节奏预判准确率 (全体KOL汇总) ===")
    for rc in ["repair_attack", "chop", "diverge_fade", "ice_defense"]:
        x = m_pit[m_pit["regime_call"] == rc]
        if x.empty:
            continue
        print(f"  {rc:15s}: n={len(x):3d} 次日上涨占比={x['up_ratio'].mean():5.1f}% 昨涨停溢价={x['prev_zt_prem'].mean():+5.2f}% 沪深300={x['c300_ret%'].mean():+5.2f}% 涨停家数={x['zt_n'].mean():5.1f}")

    # --- Track 4: Resonance & Anti-Warning Overlay on Active S4.4 Passed Trades ---
    s44_p = SIM / "backtests_astock/rd_pre_board_washout_20261210/s44_all_strategies_washout_trades.csv"
    if s44_p.exists():
        s44 = pd.read_csv(s44_p, dtype={"code6": str})
        s44["buy_date"] = s44["buy_date"].astype(str).str[:10]
        s44["code6"] = s44["code6"].str.zfill(6)
        min_v_dt = str(out_df["buy_date"].min())
        s44 = s44[(s44["buy_date"] >= min_v_dt) & (s44["buy_date"] <= "2026-12-03")].copy()
        pos_df = out_df[(out_df["stance"] == "bullish_buy") | ((out_df["stance"] == "conditional_watch") & out_df["cond_met"])]
        neg_df = out_df[out_df["stance"].isin(["bearish_avoid", "sold_exit"])]
        pos_cnt = pos_df.groupby(["buy_date", "code6"])["kol"].nunique().to_dict()
        neg_cnt = neg_df.groupby(["buy_date", "code6"])["kol"].nunique().to_dict()
        s44["pos_kols"] = [pos_cnt.get((r.buy_date, r.code6), 0) for r in s44.itertuples()]
        s44["neg_kols"] = [neg_cnt.get((r.buy_date, r.code6), 0) for r in s44.itertuples()]
        print(f"\n=== [TRACK 4] S4.4 全部策略过线单({min_v_dt}..12-03, n={len(s44)}) × 淘股吧结构化观点叠加 (扣80bps) ===")
        for lbl, m in [
            ("无人点名(pos=0,neg=0)", (s44["pos_kols"] == 0) & (s44["neg_kols"] == 0)),
            ("至少1位KOL正向看好(pos>=1)", s44["pos_kols"] >= 1),
            ("2位以上KOL正向共振(pos>=2)", s44["pos_kols"] >= 2),
            ("被KOL看空/清仓警示(neg>=1)", s44["neg_kols"] >= 1),
            ("仅被看空且无看好(neg>=1,pos=0)", (s44["neg_kols"] >= 1) & (s44["pos_kols"] == 0)),
        ]:
            x = s44[m]
            if x.empty:
                continue
            r = x["net_ret"].to_numpy(float) * 100.0
            print(f"  {lbl:30s}: n={len(x):3d} wr={(r>0).mean()*100:5.1f}% avg={r.mean():+6.2f}% bl7={(r<=-7).mean()*100:4.1f}% nav={np.prod(1+r/100):6.2f}x")

    # --- Recency-Weighted KOL Leaderboard (60% Recent 30d + 40% Earlier) ---
    pos_all = out_df[(out_df["stance"] == "bullish_buy") | ((out_df["stance"] == "conditional_watch") & out_df["cond_met"])]
    bear_all = out_df[out_df["stance"].isin(["bearish_avoid", "sold_exit"])]
    # Per-KOL regime spread: up_ratio(repair_attack) - up_ratio(diverge_fade|ice_defense)
    reg_sp = {}
    for k, g in m_pit.groupby("kol"):
        att = g[g["regime_call"] == "repair_attack"]["up_ratio"]
        dfn = g[g["regime_call"].isin(["diverge_fade", "ice_defense"])]["up_ratio"]
        if len(att) >= 2 and len(dfn) >= 2:
            reg_sp[k] = round(float(att.mean() - dfn.mean()), 1)

    lb_rows = []
    for kol in sorted(out_df["kol"].unique()):
        p_k = pos_all[pos_all["kol"] == kol]
        b_k = bear_all[bear_all["kol"] == kol]
        st_all = _agg_bull(p_k)
        st_rec = _agg_bull(p_k[p_k["buy_date"] >= RECENT_CUT])
        st_ear = _agg_bull(p_k[p_k["buy_date"] < RECENT_CUT])
        sb = _agg_bear(b_k)
        tier = str(out_df.loc[out_df["kol"] == kol, "tier"].iloc[0])
        # Recency-weighted score: 60% recent dew_t1 + 40% earlier dew_t1 (fallback if one side missing)
        r_v, e_v = st_rec["dew_t1%"], st_ear["dew_t1%"]
        if pd.notna(r_v) and pd.notna(e_v):
            w_sc = round(0.60 * r_v + 0.40 * e_v, 2)
        elif pd.notna(r_v):
            w_sc = round(float(r_v), 2)
        elif pd.notna(e_v):
            w_sc = round(float(e_v), 2)
        else:
            w_sc = np.nan
        # Auto classify keeper tag per Buwen's directive
        if st_all["n"] >= 5 and pd.notna(r_v) and r_v >= 1.0 and (pd.isna(e_v) or e_v >= 0.0):
            tag = "常青稳健"
        elif st_rec["n"] >= 3 and pd.notna(r_v) and r_v >= 1.0 and pd.notna(e_v) and e_v < 0.0:
            tag = "近期黑马"
        elif (sb["bear_n"] >= 5 and pd.notna(sb["d0_avg%"]) and sb["d0_avg%"] <= -0.8) or (reg_sp.get(kol, 0.0) >= 12.0):
            tag = "避坑/节奏专才"
        elif st_all["n"] >= 5 and pd.notna(w_sc) and w_sc <= -0.8:
            tag = "反指/噪音淘汰"
        else:
            tag = "样本偏少/中性观察"
        lb_rows.append({
            "kol": kol, "orig_tier": tier, "tag": tag, "w60_40%": w_sc,
            "all_n": st_all["n"], "all_wr%": st_all["wr%"], "all_t1%": st_all["dew_t1%"], "all_ex300%": st_all["ex300_t1%"],
            "ear_n": st_ear["n"], "ear_t1%": e_v,
            "rec30_n": st_rec["n"], "rec30_wr%": st_rec["wr%"], "rec30_t1%": r_v,
            "bear_n": sb["bear_n"], "bear_d0%": sb["d0_avg%"], "avoid_wr%": sb["avoid_wr%"],
            "reg_sp_pp": reg_sp.get(kol, np.nan),
        })
    roster = json.loads(ROSTER_JSON.read_text(encoding="utf-8")) if ROSTER_JSON.exists() else []
    scorecard = build_scorecard(out_df, m_pit, roster, as_of_close, RECENT_CUT)
    atomic_write_json(SCORECARD_JSON, scorecard)
    for row in lb_rows:
        km = scorecard["kols"].get(row["kol"], {})
        row["bull_g"] = km.get("attack_bull", {}).get("grade", "C")
        row["bear_g"] = km.get("avoid_bear", {}).get("grade", "C")
        row["reg_g"] = km.get("regime_timing", {}).get("grade", "C")
    lb = pd.DataFrame(lb_rows).sort_values(["w60_40%", "rec30_t1%"], ascending=[False, False], na_position="last")
    lb.to_csv(OUT / "tgb_kol_v1_4track_leaderboard.csv", index=False)
    out_df.to_csv(OUT / "tgb_kol_v1_pit_outcomes.csv", index=False)
    print("\n=== [KOL 近期加权总榜 (60%近30天 + 40%早期, 扣80bps)] ===")
    print(lb.to_string(index=False))
    print(f"\n=== [3-Track Scorecard SSOT -> {SCORECARD_JSON} (as_of={as_of_close}, n={scorecard['n_kols']})] ===")
    for dim, lbl in (("attack_bull", "进攻看多"), ("avoid_bear", "避坑看空"), ("regime_timing", "大盘节奏")):
        ts = scorecard["tier_summary"][dim]
        print(f"  {lbl}: A={ts['A']} | B={ts['B']} | C({len(ts['C'])}) | D({len(ts['D'])})={ts['D']}")
    return scorecard


def main() -> None:
    t0 = time.time()
    sv = pd.read_parquet(SV_PQ)
    mv = pd.read_parquet(MV_PQ)
    pit = resolve_pit_views(sv)
    print(f"Loaded SV={len(sv):,} -> strict PIT non-recap unique views={len(pit):,} ({pit['kol'].nunique()} KOLs, {pit['target_buy_date'].min()}..{pit['target_buy_date'].max()})", flush=True)
    min_dt = str(pit["target_buy_date"].min())
    px_by_c, dm, c300_px = load_market_and_prices(min_dt, set(pit["code6"].unique()))
    out_df = eval_stock_outcomes(pit, px_by_c, c300_px)
    print(f"Evaluated {len(out_df):,} tradeable PIT outcomes in {time.time()-t0:.1f}s", flush=True)
    run_tracks(out_df, mv, dm)
    print(f"\nDONE 4-Track Audit in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
