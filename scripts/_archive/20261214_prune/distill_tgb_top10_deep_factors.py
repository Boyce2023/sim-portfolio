#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Deep strict-PIT (T-1) factor anatomy, hold/sell trigger, and regime timing for 26年官方年赛 Top 10."""
from __future__ import annotations

import json, os, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
TRADES_JSON = SIM / "data/tgb_annual_match_2026_top10_trades.json"
T1_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
T2_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
TM_PQ = SIM / "data/local_stock_theme_master.parquet"
OUT_PARQ = SIM / "data/tgb_annual_top10_buys_enriched.parquet"
OUT_JSON = SIM / "data/tgb_annual_top10_deep_factors.json"


def _fmt_d(dn) -> str:
    s = str(dn or "")
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 and s.isdigit() else s[:10]


def _load_t1_and_market() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Load Table 1 (>=2026-04-01), compute exact T-1 strict-PIT columns + same-day cross-sectional ranks."""
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi", "lock_top10_pct",
        "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "dist_ma60", "turn_20d_mean", "amt_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct",
        "margin_elig", "rzjme_yi", "rz_amt_share", "reg_risk_10d", "zdjk_active", "tox_90d",
        "fund_cnt_strict_pit", "top50_pm_cnt", "fund_hold_pct_float",
    ]
    t1 = pq.read_table(T1_PQ, columns=cols, filters=[("date", ">=", "2026-04-01")]).to_pandas()
    t1["date"] = t1["date"].astype(str).str[:10]
    t1["code6"] = t1["code6"].astype(str).str.zfill(6)
    t1 = t1.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # Cross-sectional percentile ranks per trading day (computed BEFORE shifting to T-1!)
    t1["amt_pct_rk"] = t1.groupby("date")["amt_yi"].rank(pct=True)
    t1["ret20_pct_rk"] = t1.groupby("date")["ret_20d"].rank(pct=True)
    t1["turn_pct_rk"] = t1.groupby("date")["turn_pct"].rank(pct=True)
    t1["amt_ratio_20d"] = np.where(t1["amt_20d_mean"] > 0, t1["amt_yi"] / t1["amt_20d_mean"], np.nan)
    t1["turn_ratio_20d"] = np.where(t1["turn_20d_mean"] > 0, t1["turn_pct"] / t1["turn_20d_mean"], np.nan)

    # Market daily breadth & regime table (for T-1 regime timing and T0 relative strength)
    shsz = t1[t1["mkt"] != "30cm"]
    mkt = shsz.groupby("date").agg(
        mkt_n=("code6", "count"),
        mkt_amt_yi=("amt_yi", "sum"),
        mkt_med_ret=("ret", "median"),
        mkt_adv_pct=("ret", lambda s: float((s > 0).mean() * 100.0)),
        mkt_zt_cnt=("is_zt", "sum"),
        mkt_dt_cnt=("is_dt", "sum"),
        mkt_20cm_zt=("is_zt", lambda s: int((s & (shsz.loc[s.index, "mkt"] == "20cm")).sum())),
    ).sort_index()
    mkt["mkt_amt_ratio_20d"] = mkt["mkt_amt_yi"] / mkt["mkt_amt_yi"].rolling(20, min_periods=5).mean()
    # Shift market features by 1 day for strict T-1 regime lookup on date d
    mkt_t1 = mkt.shift(1).add_prefix("t1_")
    mkt_all = mkt.join(mkt_t1)
    cal = sorted(mkt.index.tolist())
    prev_d_map = {cal[i]: cal[i - 1] for i in range(1, len(cal))}

    # Strict T-1 shifted features per code6 + T+1 next-day stock features (for hold/sell audit ONLY)
    g = t1.groupby("code6", sort=False)
    shift_cols = [
        "ret", "amt_yi", "amt_pct_rk", "amt_ratio_20d", "turn_pct", "turn_pct_rk", "turn_ratio_20d",
        "float_mv_yi", "real_free_mcap_yi", "lock_top10_pct", "ret_5d", "ret_10d", "ret_20d",
        "ret20_pct_rk", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
        "is_zt", "streak", "zt_cnt_20d", "zt_cnt_60d", "lhb_listed", "lhb_inst_net_yi",
        "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "margin_elig", "rzjme_yi",
        "rz_amt_share", "reg_risk_10d", "zdjk_active", "tox_90d", "fund_cnt_strict_pit",
        "top50_pm_cnt", "fund_hold_pct_float", "amt_20d_mean",
    ]
    for c in shift_cols:
        t1[f"t1_{c}"] = g[c].shift(1)
    # 5-day trailing LHB listed & inst net sum ending T-1
    t1["t1_lhb_5d_cnt"] = g["lhb_listed"].transform(lambda s: s.astype(float).shift(1).rolling(5, min_periods=1).sum())
    t1["t1_lhb_inst_5d_yi"] = g["lhb_inst_net_yi"].transform(lambda s: s.fillna(0.0).shift(1).rolling(5, min_periods=1).sum())
    t1["t0_amt_ratio_20d"] = np.where(t1["t1_amt_20d_mean"] > 0, t1["amt_yi"] / t1["t1_amt_20d_mean"], np.nan)
    # Next-day (T+1) stock bars for HOLD vs SELL rule discovery
    t1["n1_open_ret"] = g["open_ret"].shift(-1)
    t1["n1_ret"] = g["ret"].shift(-1)
    t1["n1_intraday_ret"] = g["intraday_ret"].shift(-1)
    t1["n1_is_zt"] = g["is_zt"].shift(-1)
    return t1, mkt_all, prev_d_map


def _load_t2_mainline() -> tuple[dict[str, set[str]], dict[tuple[str, str], dict]]:
    """Load stock->themes mapping and Table 2 daily mainline scores & Top-5/Top-10 rank flags."""
    tm = pd.read_parquet(TM_PQ, columns=["code6", "primary_theme", "secondary_themes", "sw1", "sw2"])
    code_themes: dict[str, set[str]] = defaultdict(set)
    code_sw1: dict[str, str] = {}
    for c6, pt, st, sw1, sw2 in zip(tm["code6"], tm["primary_theme"], tm["secondary_themes"], tm["sw1"], tm["sw2"]):
        c = str(c6).zfill(6)
        if pd.notna(sw1) and str(sw1).strip():
            code_sw1[c] = str(sw1).strip()
        for v in (pt, sw2):
            if pd.notna(v) and str(v).strip():
                code_themes[c].add(str(v).strip())
        if pd.notna(st) and str(st).strip():
            for p in re.split(r"[,;|/、]+", str(st)):
                if p.strip():
                    code_themes[c].add(p.strip())

    t2 = pq.read_table(
        T2_PQ,
        columns=["trade_date", "theme_layer", "theme_id", "score_track4_reflex", "score_track2_money", "amt_surge_20d", "quadrant"],
        filters=[("trade_date", ">=", "2026-04-01")],
    ).to_pandas()
    t2["trade_date"] = t2["trade_date"].astype(str).str[:10]
    # Rank within (trade_date, theme_layer) by score_track4_reflex descending
    t2["rk_t4"] = t2.groupby(["trade_date", "theme_layer"])["score_track4_reflex"].rank(ascending=False, method="min")
    t2_map: dict[tuple[str, str], dict] = {}
    for d, tid, s4, s2, asg, qd, rk in zip(
        t2["trade_date"], t2["theme_id"], t2["score_track4_reflex"], t2["score_track2_money"],
        t2["amt_surge_20d"], t2["quadrant"], t2["rk_t4"]
    ):
        key = (str(d), str(tid))
        prev = t2_map.get(key)
        if prev is None or (pd.notna(s4) and float(s4) > prev["s4"]):
            t2_map[key] = {
                "s4": float(s4) if pd.notna(s4) else np.nan,
                "s2": float(s2) if pd.notna(s2) else np.nan,
                "asg": float(asg) if pd.notna(asg) else np.nan,
                "quad": str(qd) if pd.notna(qd) else "",
                "rk": int(rk) if pd.notna(rk) else 999,
            }
    return code_themes, code_sw1, t2_map


def _extract_buys_and_regimes(t1: pd.DataFrame, mkt_all: pd.DataFrame, prev_d_map: dict,
                              code_themes: dict, code_sw1: dict, t2_map: dict):
    """Build enriched per-buy DataFrame (strict T-1 + T0 + hold_d + T+1) and daily empty/active regime log."""
    raw = json.loads(TRADES_JSON.read_text(encoding="utf-8"))
    t1_idx = t1.set_index(["code6", "date"])
    cal = sorted(mkt_all.index.tolist())
    cal_pos = {d: i for i, d in enumerate(cal)}

    buys, regime_days = [], []
    for uid, u in sorted(raw["users"].items(), key=lambda kv: kv[1]["rank"]):
        recs = [r for r in u["records"] if str(r.get("stockStatus")) != "****"]
        by_d = defaultdict(list)
        for r in recs:
            by_d[_fmt_d(r.get("dateNum"))].append(r)
        dates = sorted(by_d.keys())
        # Precompute daily account return & active stock count
        day_rate, day_empty, day_cnt = {}, {}, {}
        for d in dates:
            tr = [float(r["todayRate"]) / 100.0 for r in by_d[d] if r.get("todayRate") not in (None, "", "--")]
            day_rate[d] = tr[0] if tr else np.nan
            day_empty[d] = all(r.get("stockStatus") == "K" for r in by_d[d])
            act = {re.sub(r"\D", "", str(r.get("fullCode") or ""))[-6:] for r in by_d[d] if r.get("stockStatus") in ("B", "A", "C", "J")}
            day_cnt[d] = len([x for x in act if len(x) == 6])

        # Record regime timing rows (for all 8 stock traders)
        if not all(day_empty.values()):
            for i, d in enumerate(dates):
                prev_acct = day_rate[dates[i - 1]] if i > 0 else np.nan
                mrow = mkt_all.loc[d].to_dict() if d in mkt_all.index else {}
                regime_days.append({
                    "rank": u["rank"], "trader": u["name"], "date": d,
                    "is_empty": int(day_empty[d]), "acct_ret": day_rate[d], "prev_acct_ret": prev_acct,
                    "t1_mkt_adv_pct": mrow.get("t1_mkt_adv_pct", np.nan),
                    "t1_mkt_zt_cnt": mrow.get("t1_mkt_zt_cnt", np.nan),
                    "t1_mkt_amt_ratio_20d": mrow.get("t1_mkt_amt_ratio_20d", np.nan),
                    "t1_mkt_med_ret": mrow.get("t1_mkt_med_ret", np.nan),
                })

        # Track open positions to measure exact hold_d per buy
        open_pos = {}
        for i, d in enumerate(dates):
            if day_empty[d]:
                continue
            next_d = dates[i + 1] if i + 1 < len(dates) else None
            t1_d = prev_d_map.get(d, "")
            mrow = mkt_all.loc[d] if d in mkt_all.index else None
            for r in by_d[d]:
                st = str(r.get("stockStatus") or "")
                fc = str(r.get("fullCode") or "")
                c6 = re.sub(r"\D", "", fc)[-6:]
                if len(c6) != 6:
                    continue
                if st == "B":
                    is_bj = fc.lower().startswith("bj") or c6.startswith(("8", "4", "92"))
                    rec = {
                        "rank": u["rank"], "trader": u["name"], "date": d, "code6": c6,
                        "name": str(r.get("stockName") or ""), "sw1": code_sw1.get(c6, ""),
                        "is_bj": int(is_bj), "single_day": int(day_cnt[d] == 1),
                        "acct_buy_ret": day_rate[d] if day_cnt[d] == 1 else np.nan,
                        "acct_next_ret": day_rate[next_d] if (next_d and day_cnt[d] == 1) else np.nan,
                        "hold_d": np.nan, "sell_date": "",
                    }
                    # Join Table 1 strict T-1 + T0 + T+1
                    if (c6, d) in t1_idx.index:
                        tr = t1_idx.loc[(c6, d)]
                        if isinstance(tr, pd.DataFrame): tr = tr.iloc[-1]
                        for k in (
                            "mkt", "listed_days", "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct",
                            "is_zt", "is_yizi", "t0_amt_ratio_20d",
                            "t1_ret", "t1_amt_yi", "t1_amt_pct_rk", "t1_amt_ratio_20d", "t1_turn_pct",
                            "t1_turn_pct_rk", "t1_turn_ratio_20d", "t1_float_mv_yi", "t1_real_free_mcap_yi",
                            "t1_lock_top10_pct", "t1_ret_5d", "t1_ret_10d", "t1_ret_20d", "t1_ret20_pct_rk",
                            "t1_ret_60d", "t1_dd_from_20d_high", "t1_dist_ma5", "t1_dist_ma20", "t1_dist_ma60",
                            "t1_is_zt", "t1_streak", "t1_zt_cnt_20d", "t1_zt_cnt_60d", "t1_lhb_listed",
                            "t1_lhb_5d_cnt", "t1_lhb_inst_5d_yi", "t1_lhb_youzi_net_yi", "t1_lhb_quant_net_yi",
                            "t1_lhb_lasa_buy_pct", "t1_margin_elig", "t1_rzjme_yi", "t1_rz_amt_share",
                            "t1_reg_risk_10d", "t1_zdjk_active", "t1_tox_90d",
                            "t1_fund_cnt_strict_pit", "t1_top50_pm_cnt", "t1_fund_hold_pct_float",
                            "n1_open_ret", "n1_ret", "n1_intraday_ret", "n1_is_zt",
                        ):
                            v = tr[k]
                            rec[k] = float(v) if isinstance(v, (int, float, np.number, bool, np.bool_)) and pd.notna(v) else (str(v) if pd.notna(v) else np.nan)
                        if mrow is not None and pd.notna(rec.get("ret")):
                            rec["t0_rel_ret"] = float(rec["ret"]) - float(mrow["mkt_med_ret"])
                    # Join Table 2 strict T-1 mainline reflexivity
                    best_rk, best_s4, best_s2, best_asg = 999, np.nan, np.nan, np.nan
                    for tid in code_themes.get(c6, ()):
                        info = t2_map.get((t1_d, tid))
                        if info:
                            if info["rk"] < best_rk: best_rk = info["rk"]
                            if pd.notna(info["s4"]) and (pd.isna(best_s4) or info["s4"] > best_s4): best_s4 = info["s4"]
                            if pd.notna(info["s2"]) and (pd.isna(best_s2) or info["s2"] > best_s2): best_s2 = info["s2"]
                            if pd.notna(info["asg"]) and (pd.isna(best_asg) or info["asg"] > best_asg): best_asg = info["asg"]
                    rec["t1_theme_best_rk"] = best_rk if best_rk < 999 else np.nan
                    rec["t1_in_top5_theme"] = int(best_rk <= 5)
                    rec["t1_in_top10_theme"] = int(best_rk <= 10)
                    rec["t1_theme_s4"] = best_s4
                    rec["t1_theme_s2"] = best_s2
                    rec["t1_theme_amt_surge"] = best_asg
                    buys.append(rec)
                    if c6 not in open_pos:
                        open_pos[c6] = len(buys) - 1
                elif st == "S" and c6 in open_pos:
                    b_idx = open_pos.pop(c6)
                    bd = buys[b_idx]["date"]
                    hd = max(1, cal_pos.get(d, 0) - cal_pos.get(bd, 0)) if (bd in cal_pos and d in cal_pos) else 1
                    buys[b_idx]["hold_d"] = hd
                    buys[b_idx]["sell_date"] = d
    return pd.DataFrame(buys), pd.DataFrame(regime_days)


def _med(s, mul=1.0, dec=1):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return round(float(s.median()) * mul, dec) if len(s) else None


def _pct(cond, dec=1):
    c = pd.Series(cond).dropna()
    return round(float(c.mean()) * 100.0, dec) if len(c) else None


def _profile_slice(g: pd.DataFrame) -> dict:
    """Compute strict-PIT T-1 + T0 factor fingerprint for a slice of buys."""
    sh = g[g["is_bj"] == 0]
    return {
        "n_all": int(len(g)), "n_shsz": int(len(sh)), "bj_pct": _pct(g["is_bj"] == 1),
        "b20cm_pct": _pct(sh["mkt"] == "20cm"), "subnew60_pct": _pct(sh["listed_days"] <= 60),
        "t1_zt_pct": _pct(sh["t1_is_zt"] == 1), "t0_zt_pct": _pct(sh["is_zt"] == 1),
        "t1_zt20_ge1_pct": _pct(sh["t1_zt_cnt_20d"] >= 1), "t1_zt60_ge1_pct": _pct(sh["t1_zt_cnt_60d"] >= 1),
        "t1_amt_yi_med": _med(sh["t1_amt_yi"], 1.0, 2), "t1_amt_pct_rk_med": _med(sh["t1_amt_pct_rk"], 100.0, 1),
        "t1_amt_ratio20_med": _med(sh["t1_amt_ratio_20d"], 1.0, 2), "t0_amt_ratio20_med": _med(sh["t0_amt_ratio_20d"], 1.0, 2),
        "t1_turn_med": _med(sh["t1_turn_pct"], 1.0, 1), "t1_turn_rk_med": _med(sh["t1_turn_pct_rk"], 100.0, 1),
        "t1_mv_yi_med": _med(sh["t1_float_mv_yi"], 1.0, 1), "t1_free_mv_med": _med(sh["t1_real_free_mcap_yi"], 1.0, 1),
        "t1_ret_med": _med(sh["t1_ret"], 100.0, 2), "t1_ret5_med": _med(sh["t1_ret_5d"], 100.0, 1),
        "t1_ret20_med": _med(sh["t1_ret_20d"], 100.0, 1), "t1_ret20_rk_med": _med(sh["t1_ret20_pct_rk"], 100.0, 1),
        "t1_above_ma20_pct": _pct(sh["t1_dist_ma20"] > 0), "t1_above_ma60_pct": _pct(sh["t1_dist_ma60"] > 0),
        "t1_dist_ma5_med": _med(sh["t1_dist_ma5"], 100.0, 1), "t1_dist_ma20_med": _med(sh["t1_dist_ma20"], 100.0, 1),
        "t1_dd20_med": _med(sh["t1_dd_from_20d_high"], 100.0, 1),
        "t0_open_ret_med": _med(sh["open_ret"], 100.0, 2), "t0_intraday_med": _med(sh["intraday_ret"], 100.0, 2),
        "t0_ret_med": _med(sh["ret"], 100.0, 2), "t0_rel_ret_med": _med(sh["t0_rel_ret"], 100.0, 2),
        "t1_lhb5d_pct": _pct(sh["t1_lhb_5d_cnt"] >= 1), "t1_lhb_inst_pos_pct": _pct(sh["t1_lhb_inst_5d_yi"] > 0),
        "t1_margin_elig_pct": _pct(sh["t1_margin_elig"] == 1), "t1_rz_share_med": _med(sh["t1_rz_amt_share"], 100.0, 1),
        "t1_fund_ge5_pct": _pct(sh["t1_fund_cnt_strict_pit"] >= 5), "t1_top50pm_ge1_pct": _pct(sh["t1_top50_pm_cnt"] >= 1),
        "t1_reg_risk_pct": _pct(sh["t1_reg_risk_10d"] > 0), "t1_zdjk_pct": _pct(sh["t1_zdjk_active"] == 1),
        "t1_tox90_pct": _pct(sh["t1_tox_90d"] == 1),
        "t1_top5_theme_pct": _pct(sh["t1_in_top5_theme"] == 1), "t1_top10_theme_pct": _pct(sh["t1_in_top10_theme"] == 1),
    }


def main() -> None:
    t1, mkt_all, prev_d_map = _load_t1_and_market()
    code_themes, code_sw1, t2_map = _load_t2_mainline()
    bdf, rdf = _extract_buys_and_regimes(t1, mkt_all, prev_d_map, code_themes, code_sw1, t2_map)

    # Clean mutually exclusive archetypes (now with 100% non-BJ Table 1 coverage!)
    def _arch(r):
        if r["is_bj"] == 1: return "A_北交所30cm"
        if pd.notna(r.get("listed_days")) and r["listed_days"] <= 60: return "B_次新(<=60交易日)"
        if r.get("t1_is_zt") == 1 and r.get("is_zt") == 1: return "C_连板打板"
        if r.get("t1_is_zt") == 1 and r.get("is_zt") == 0: return "D_昨板分歧低吸"
        if r.get("t1_is_zt") == 0 and r.get("is_zt") == 1: return "E_首板打板"
        if pd.notna(r.get("ret")) and r["ret"] >= 0.05: return "F_非板趋势大阳(>=5%)"
        if pd.notna(r.get("ret")) and r["ret"] < 0: return "G_非板绿盘低吸(<0%)"
        return "H_非板温和阳线(0~5%)"
    bdf["archetype"] = bdf.apply(_arch, axis=1)

    # Atomic save enriched parquet
    tmp_p = OUT_PARQ.with_suffix(".parquet.tmp")
    bdf.to_parquet(tmp_p, index=False)
    os.replace(tmp_p, OUT_PARQ)

    # 1) Whole-market baseline (May-Dec 2026 SH+SZ) for comparison
    sh_base = t1[(t1["date"] >= "2026-05-01") & (t1["mkt"] != "30cm")]
    mkt_base = {
        "amt_yi_med": _med(sh_base["amt_yi"], 1.0, 2), "turn_med": _med(sh_base["turn_pct"], 1.0, 1),
        "mv_yi_med": _med(sh_base["float_mv_yi"], 1.0, 1), "above_ma20_pct": _pct(sh_base["dist_ma20"] > 0),
        "zt20_ge1_pct": _pct(sh_base["zt_cnt_20d"] >= 1), "lhb5d_pct": _pct(sh_base["t1_lhb_5d_cnt"] >= 1),
    }

    # 2) Per-trader & per-archetype fingerprints
    per_trader = {tr: _profile_slice(g) for tr, g in bdf.groupby("trader", sort=False)}
    per_arch = {a: _profile_slice(g) for a, g in bdf.groupby("archetype")}
    nonboard_20cm = _profile_slice(bdf[(bdf["is_bj"] == 0) & (bdf["mkt"] == "20cm") & (bdf["t1_is_zt"] == 0) & (bdf["listed_days"] > 60)])

    # 3) Hold (>=2d) vs Immediate Sell (1d) trigger separation
    sh_rt = bdf[(bdf["is_bj"] == 0) & bdf["hold_d"].notna()]
    h1 = sh_rt[sh_rt["hold_d"] == 1]
    h2 = sh_rt[sh_rt["hold_d"] >= 2]
    hold_vs_sell = {
        "sell_1d": {"n": int(len(h1)), "t0_ret_med": _med(h1["ret"], 100, 2), "t0_intra_med": _med(h1["intraday_ret"], 100, 2),
                    "n1_open_med": _med(h1["n1_open_ret"], 100, 2), "n1_ret_med": _med(h1["n1_ret"], 100, 2), "n1_zt_pct": _pct(h1["n1_is_zt"] == 1)},
        "hold_2d_plus": {"n": int(len(h2)), "t0_ret_med": _med(h2["ret"], 100, 2), "t0_intra_med": _med(h2["intraday_ret"], 100, 2),
                         "n1_open_med": _med(h2["n1_open_ret"], 100, 2), "n1_ret_med": _med(h2["n1_ret"], 100, 2), "n1_zt_pct": _pct(h2["n1_is_zt"] == 1)},
    }

    # 4) Empty-cash regime timing separation (pooled for traders with >=10% empty days)
    timers = rdf[rdf["trader"].isin(["韧性", "我是会发光的男人", "ra1en", "鑫仔两万五起家"])]
    emp, act = timers[timers["is_empty"] == 1], timers[timers["is_empty"] == 0]
    regime_sep = {
        "empty_days": {"n": int(len(emp)), "prev_acct_med": _med(emp["prev_acct_ret"], 1, 2), "prev_loss_pct": _pct(emp["prev_acct_ret"] < 0),
                       "t1_adv_med": _med(emp["t1_mkt_adv_pct"], 1, 1), "t1_zt_med": _med(emp["t1_mkt_zt_cnt"], 1, 0), "t1_amt_r20_med": _med(emp["t1_mkt_amt_ratio_20d"], 1, 2)},
        "active_days": {"n": int(len(act)), "prev_acct_med": _med(act["prev_acct_ret"], 1, 2), "prev_loss_pct": _pct(act["prev_acct_ret"] < 0),
                        "t1_adv_med": _med(act["t1_mkt_adv_pct"], 1, 1), "t1_zt_med": _med(act["t1_mkt_zt_cnt"], 1, 0), "t1_amt_r20_med": _med(act["t1_mkt_amt_ratio_20d"], 1, 2)},
    }

    out = {"mkt_baseline": mkt_base, "pooled_all": _profile_slice(bdf), "nonboard_20cm_core": nonboard_20cm,
           "per_trader": per_trader, "per_archetype": per_arch, "hold_vs_sell": hold_vs_sell, "regime_timing": regime_sep}
    tmp_j = OUT_JSON.with_suffix(".json.tmp")
    tmp_j.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_j, OUT_JSON)

    # Concise <=3KB summary print
    p = out["pooled_all"]; nb = out["nonboard_20cm_core"]
    print(f"=== MKT BASELINE vs TOP10 POOLED (N={p['n_shsz']} SH/SZ) vs 20CM NON-BOARD (N={nb['n_shsz']}) ===")
    print(f"  AMT_RK: mkt=50% | Top10=P{p['t1_amt_pct_rk_med']} ({p['t1_amt_yi_med']}亿) | 20cm非板=P{nb['t1_amt_pct_rk_med']} ({nb['t1_amt_yi_med']}亿)")
    print(f"  VOL_SURGE(T-1/T0): Top10={p['t1_amt_ratio20_med']}x/{p['t0_amt_ratio20_med']}x | 20cm非板={nb['t1_amt_ratio20_med']}x/{nb['t0_amt_ratio20_med']}x")
    print(f"  TREND(>MA20/>MA60/Ret20Rk/DD20): mkt={mkt_base['above_ma20_pct']}% | Top10={p['t1_above_ma20_pct']}%/{p['t1_above_ma60_pct']}%/P{p['t1_ret20_rk_med']}/{p['t1_dd20_med']}% | 20cm非板={nb['t1_above_ma20_pct']}%/{nb['t1_above_ma60_pct']}%/P{nb['t1_ret20_rk_med']}/{nb['t1_dd20_med']}%")
    print(f"  GENE(ZT20/ZT60/LHB5d/Inst+): mkt={mkt_base['zt20_ge1_pct']}%/-/{mkt_base['lhb5d_pct']}% | Top10={p['t1_zt20_ge1_pct']}%/{p['t1_zt60_ge1_pct']}%/{p['t1_lhb5d_pct']}%/{p['t1_lhb_inst_pos_pct']}% | 20cm非板={nb['t1_zt20_ge1_pct']}%/{nb['t1_zt60_ge1_pct']}%/{nb['t1_lhb5d_pct']}%/{nb['t1_lhb_inst_pos_pct']}%")
    print(f"  MAINLINE(T2 Top5/Top10) & RISK(reg/zdjk/tox90): Top10=T5:{p['t1_top5_theme_pct']}% T10:{p['t1_top10_theme_pct']}% | reg={p['t1_reg_risk_pct']}% zdjk={p['t1_zdjk_pct']}% tox={p['t1_tox90_pct']}%")
    print(f"  INST/FUND(margin/fund>=5/top50pm>=1): Top10={p['t1_margin_elig_pct']}%/{p['t1_fund_ge5_pct']}%/{p['t1_top50pm_ge1_pct']}% | 20cm非板={nb['t1_margin_elig_pct']}%/{nb['t1_fund_ge5_pct']}%/{nb['t1_top50pm_ge1_pct']}%")
    print(f"  EXEC(T0 open/intra/rel_mkt): Top10={p['t0_open_ret_med']}%/{p['t0_intraday_med']}%/{p['t0_rel_ret_med']}% | 20cm非板={nb['t0_open_ret_med']}%/{nb['t0_intraday_med']}%/{nb['t0_rel_ret_med']}%")
    print("=== HOLD (>=2d) vs SELL (1d) ===")
    print(" ", hold_vs_sell)
    print("=== REGIME TIMING (EMPTY vs ACTIVE) ===")
    print(" ", regime_sep)
    print("=== PER TRADER CORE FINGERPRINTS ===")
    for tr, d in per_trader.items():
        print(f"  {tr:8s}: n={d['n_shsz']:2d} 20c={d['b20cm_pct']:4.1f}% sub60={d['subnew60_pct']:4.1f}% | AmtRk=P{d['t1_amt_pct_rk_med']}({d['t1_amt_yi_med']}亿) VolR={d['t1_amt_ratio20_med']}/{d['t0_amt_ratio20_med']} | >MA20={d['t1_above_ma20_pct']}% Ret20Rk=P{d['t1_ret20_rk_med']} DD20={d['t1_dd20_med']}% | ZT20={d['t1_zt20_ge1_pct']}% T2Top10={d['t1_top10_theme_pct']}% Fund5+={d['t1_fund_ge5_pct']}% | Open={d['t0_open_ret_med']}% Intra={d['t0_intraday_med']}%")


if __name__ == "__main__":
    main()
