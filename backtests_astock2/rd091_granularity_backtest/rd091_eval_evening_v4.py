#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD091 Evening V4 Eval: 2Y Strict-PIT Backtest on 2026-12-23 22:27 sector_v4_library_20261223 (259 split / 217 washed / 32 L1 / 7 L0)."""
from __future__ import annotations
import json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = ROOT / "sim-portfolio/data"
LIB = ROOT / "research/themes/sector_v4_library_20261223"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
for _p in (OUT, RD086, RD088):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars
from rd091_loader import load_all_granularities

TECH_L1_KW = ("算力", "半导体", "存储", "AI", "消费电子", "量子", "网安", "软件", "通信", "光模块", "机器人")


def load_evening_v4_pools(g_old: dict) -> dict:
    """Build 22:27 evening reorganized 259-leaf, 217-washed, 32-L1, 7-L0 pools."""
    idx_data = json.loads((LIB / "INDEX.json").read_text(encoding="utf-8"))
    idx_by_num = {int(it["idx"]): it for it in idx_data["items"]}
    groups: dict[int, list] = defaultdict(list)
    for d in sorted(p.name for p in LIB.iterdir() if p.is_dir() and not p.name.startswith("_")):
        m = re.match(r"^(\d+)([A-Z]?)_(.+)$", d)
        if m and (LIB / d / "ths_codes.txt").exists():
            groups[int(m.group(1))].append((m.group(2), d, m.group(3)))

    orig_to_leaves: dict[str, list[str]] = defaultdict(list)
    pools_259: dict[str, list[str]] = {}
    pools_217_new: dict[str, list[str]] = {}
    covered_orig: set[str] = set()
    for num, vs in sorted(groups.items()):
        it = idx_by_num.get(num, {})
        orig_seg = str(it.get("seg", "")).strip()
        abc = [x for x in vs if x[0] != ""]
        plain = [x for x in vs if x[0] == ""]
        chosen = abc if abc else [max(plain, key=lambda x: (LIB / x[1] / "ths_codes.txt").stat().st_mtime)]
        u_codes: list[str] = []
        for suf, dname, nm in chosen:
            cs = list(dict.fromkeys(re.findall(r"\d{6}", (LIB / dname / "ths_codes.txt").read_text(encoding="utf-8"))))
            leaf_nm = nm if len(chosen) > 1 else (orig_seg or nm)
            pools_259[leaf_nm] = cs
            if orig_seg:
                orig_to_leaves[orig_seg].append(leaf_nm)
            u_codes.extend(cs)
        if orig_seg:
            pools_217_new[orig_seg] = list(dict.fromkeys(u_codes))
            covered_orig.add(orig_seg)

    # Keep the 42 already-audited segments (消费17/机器人8/稀土7/家电7/文旅3) unchanged
    for seg, cs in g_old["L3_217"].items():
        if seg not in covered_orig:
            pools_217_new[seg] = list(cs)
            pools_259[seg] = list(cs)
            orig_to_leaves[seg] = [seg]

    l1_new: dict[str, set[str]] = defaultdict(set)
    l0_new: dict[str, set[str]] = defaultdict(set)
    for seg, cs in pools_217_new.items():
        l1_new[g_old["l3_to_l1"].get(seg, "其他")].update(cs)
        l0_new[g_old["l3_to_l0"].get(seg, "其他")].update(cs)
    return {
        "P259": pools_259,
        "P217_new": pools_217_new,
        "L1_new": {k: sorted(v) for k, v in l1_new.items()},
        "L0_new": {k: sorted(v) for k, v in l0_new.items()},
        "orig_to_leaves": dict(orig_to_leaves),
    }


def fmt_row(df: pd.DataFrame, lbl: str) -> str:
    if df.empty: return f"  {lbl:36s} | n=  0"
    d1, _ = clustered_t(df, "d1"); d5, t5 = clustered_t(df, "d5"); d10, _ = clustered_t(df, "d10")
    y25 = df[df.yr == "2025"]["d5"].mean(); y26 = df[df.yr == "2026"]["d5"].mean()
    w5 = (df["d5"] > 0).mean() * 100
    qp = int((df.groupby("qtr")["d5"].mean() > 0).sum()); qt = int(df["qtr"].nunique())
    return (f"  {lbl:36s} | n={len(df):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+4.2f}) | D10={d10:+5.2f}% | "
            f"w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt} | 池均={df.n_buy.mean():4.0f}只")


def _eval_one_granularity(pools, dts, buy_map, v3_picks, g_old, sfc_by_dt, stk_day, mkt_gap_by_dt, target_fn, pick_best_leaf=False):
    eq_recs, t3_recs = [], []
    for dt in dts:
        if dt not in stk_day or dt not in sfc_by_dt: continue
        bdt = buy_map[dt]
        l3_nm = g_old["lid_to_l3"].get(v3_picks[dt], "")
        tgts = target_fn(l3_nm)
        if not tgts: continue
        sd = sfc_by_dt[dt]; dmap, g_all = stk_day[dt]; mg = mkt_gap_by_dt[dt]
        r_rows = []
        for b_nm, b_cs in pools.items():
            cs_ok = [c for c in b_cs if c in sd.index and c in g_all]
            if len(cs_ok) < 4: continue
            gs = np.sort([g_all[c] for c in cs_ok])
            sub = sd.loc[cs_ok]
            vr = float(sub["amt_yi"].sum() / max(sub["amt_20d_mean"].sum(), 0.1))
            r_rows.append((b_nm, float(gs[-2:].mean()), float(gs[:-1].mean()) - mg, float(sub["fund_cnt_qoq"].fillna(0).mean()), float(sub["ret_60d"].fillna(0).mean()) * 100.0, vr))
        if not r_rows: continue
        dfd = pd.DataFrame(r_rows, columns=["nm", "top2", "ex1", "fq", "r60", "vr"])
        for col in ("top2", "ex1", "fq", "r60", "vr"): dfd[f"rk_{col}"] = dfd[col].rank(pct=True)
        dfd["c5"] = (dfd["rk_top2"] + dfd["rk_ex1"] + dfd["rk_fq"] + dfd["rk_r60"] + (1.0 - dfd["rk_vr"])) / 5.0
        sub_r = dfd[dfd["nm"].isin(tgts)]
        if sub_r.empty: continue
        chosen_row = sub_r.sort_values("c5", ascending=False).iloc[0] if pick_best_leaf else sub_r.iloc[0]
        tgt = str(chosen_row["nm"]); c5_nat = float(chosen_row["c5"])
        cs_buy = [c for c in pools[tgt] if c in sd.index and c in dmap]
        if not cs_buy: continue
        arr = np.array([dmap[c] for c in cs_buy])
        base = {"tdt": dt, "buy_date": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}", "c5_nat": c5_nat, "n_buy": len(cs_buy)}
        eq_recs.append({**base, "d1": arr[:, 1].mean(), "d5": arr[:, 2].mean(), "d10": arr[:, 3].mean()})
        sub_s = sd.loc[cs_buy].copy()
        is_tech = any(k in g_old["l3_to_l1"].get(l3_nm, "") for k in TECH_L1_KW)
        for col in ("act_60", "lu_20", "vr_5", "fund_hold_pct_float", "amt_20d_mean"):
            sub_s[f"rk_{col}"] = sub_s[col].fillna(sub_s[col].median() if sub_s[col].notna().any() else 0.0).rank(pct=True)
        sub_s["sc"] = (((1 - sub_s["rk_act_60"]) + (1 - sub_s["rk_lu_20"]) + sub_s["rk_vr_5"] + sub_s["rk_fund_hold_pct_float"]) / 4.0) if is_tech else (((1 - sub_s["rk_act_60"]) + (1 - sub_s["rk_lu_20"]) + (1 - sub_s["rk_amt_20d_mean"]) + sub_s["rk_vr_5"] + sub_s["rk_fund_hold_pct_float"]) / 5.0)
        t3_arr = np.array([dmap[c] for c in sub_s.sort_values("sc", ascending=False).head(3).index.tolist()])
        t3_recs.append({**base, "d1": t3_arr[:, 1].mean(), "d5": t3_arr[:, 2].mean(), "d10": t3_arr[:, 3].mean()})
    return pd.DataFrame(eq_recs), pd.DataFrame(t3_recs)


def main() -> None:
    g_old = load_all_granularities()
    g_ev = load_evening_v4_pools(g_old)
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    v3_picks = {r["trade_date"]: r["parsed"]["bullish_tracks"][0] for ln in (RD088 / "rd088_v3_ai_cache.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip() for r in [json.loads(ln)] if r.get("trade_date") in buy_map and r.get("parsed")}
    dts = sorted(v3_picks.keys())
    all_codes = sorted({c for k in ("P259", "P217_new", "L1_new", "L0_new") for cs in g_ev[k].values() for c in cs})
    print(f"Evening 22:27 V4 pools: P259={len(g_ev['P259'])}, P217_new={len(g_ev['P217_new'])}, L1_new={len(g_ev['L1_new'])}, L0_new={len(g_ev['L0_new'])}, uniq_codes={len(all_codes)}")

    sfc = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(["date", "code6", "mkt", "is_st", "listed_days", "ret", "amt_yi", "amt_20d_mean", "ret_60d", "is_zt", "fund_cnt_qoq", "fund_hold_pct_float"])
        .filter((pl.col("date") >= "2024-10-01") & (pl.col("code6").is_in(all_codes)))
        .collect(engine="streaming").to_pandas()
    ).sort_values(["code6", "date"]).reset_index(drop=True)
    gg = sfc.groupby("code6", sort=False)
    sfc["act_60"] = gg["ret"].transform(lambda s: (s >= 0.05).astype(float).rolling(60, min_periods=15).sum())
    sfc["lu_20"] = gg["is_zt"].transform(lambda s: s.astype(float).rolling(20, min_periods=10).sum())
    sfc["vr_5"] = sfc["amt_yi"] / gg["amt_yi"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean()).clip(lower=0.05)
    sfc = sfc[(sfc["date"].isin(dts)) & (~sfc["is_st"]) & (sfc["mkt"] != "30cm") & (sfc["listed_days"] > 20)].copy()
    sfc_by_dt = {d: grp.set_index("code6") for d, grp in sfc.groupby("date", sort=False)}

    bars, all_dts = load_daily_bars(all_codes, date_min="2025-01-01")
    dt_i = {d: i for i, d in enumerate(all_dts)}; csi = load_csi300()
    by_c = {c: {r.dt: (float(r.aopen), float(r.aclose), float(r.volume)) for r in grp.itertuples(index=False)} for c, grp in bars.groupby("code", sort=False)}
    stk_day, mkt_gap_by_dt = {}, {}
    for dt in dts:
        bdt = buy_map[dt]; bi = dt_i.get(bdt)
        if bi is None or bi + 10 >= len(all_dts): continue
        dt5, dt10 = all_dts[bi + 4], all_dts[bi + 9]
        cb = csi.get(bdt, (0, 0))[0]
        c1 = (csi.get(bdt, (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        c5 = (csi.get(dt5, (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        c10 = (csi.get(dt10, (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        dmap, g_all, gs = {}, {}, []
        for c, cm in by_c.items():
            pb, bb = cm.get(dt), cm.get(bdt)
            if not pb or not bb or not (np.isfinite(pb[1]) and np.isfinite(bb[0]) and pb[1] > 0 and bb[0] > 0 and bb[2] > 0): continue
            g = (bb[0] / pb[1] - 1) * 100
            if not np.isfinite(g): continue
            g_all[c] = g; gs.append(g)
            if g >= limit_up_thresh(c): continue
            b5, b10 = cm.get(dt5), cm.get(dt10)
            if not b5 or not b10 or not (np.isfinite(b5[1]) and np.isfinite(b10[1]) and b5[1] > 0 and b10[1] > 0): continue
            dmap[c] = (g, (bb[1] / bb[0] - 1) * 100 - c1 - COST_RT, (b5[1] / bb[0] - 1) * 100 - c5 - COST_RT, (b10[1] / bb[0] - 1) * 100 - c10 - COST_RT)
        stk_day[dt] = (dmap, g_all); mkt_gap_by_dt[dt] = float(np.mean(gs)) if gs else 0.0

    specs = [
        ("今晚22:27最细: 259拆分池(PIT择强子池)", g_ev["P259"], lambda s: g_ev["orig_to_leaves"].get(s, []), True),
        ("今晚22:27清洗: 217合池(172池换血)", g_ev["P217_new"], lambda s: [s] if s in g_ev["P217_new"] else [], False),
        ("今晚22:27中粗: 32 L1主线(新股池聚合)", g_ev["L1_new"], lambda s: [g_old["l3_to_l1"].get(s, "")], False),
        ("今晚22:27最粗: 7大类阵营(新股池聚合)", g_ev["L0_new"], lambda s: [g_old["l3_to_l0"].get(s, "")], False),
    ]
    for lbl, pools, tfn, best_leaf in specs:
        eq, t3 = _eval_one_granularity(pools, dts, buy_map, v3_picks, g_old, sfc_by_dt, stk_day, mkt_gap_by_dt, tfn, pick_best_leaf=best_leaf)
        print(f"\n--- {lbl} ---")
        print(fmt_row(eq, "等权 ALL #1"))
        print(fmt_row(eq[eq.c5_nat >= 0.70], "等权 Nat S+ (>=0.70)"))
        print(fmt_row(eq[eq.c5_nat >= 0.65], "等权 Nat S  (>=0.65)"))
        print(fmt_row(eq[eq.c5_nat < 0.55], "等权 Nat B  (<0.55)"))
        print(fmt_row(t3, "generic_v1 Top3 ALL #1"))
        print(fmt_row(t3[t3.c5_nat >= 0.70], "generic_v1 Top3 Nat S+"))
        print(fmt_row(t3[t3.c5_nat >= 0.65], "generic_v1 Top3 Nat S"))


if __name__ == "__main__":
    main()
