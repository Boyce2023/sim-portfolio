#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD086 Part 1C: Run full 2Y single-stock/yizi audit (263 C1 + 472 #1 + all-217-L3 2Y panel)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
from rd086_p1_loader import (
    COST_RT, POOLS_1215, POOLS_LIVE, SSOT_PQ, clustered_t, limit_up_thresh,
    load_csi300, load_daily_bars, load_pools_json,
)
from rd086_p1_scoring import compute_c1_features


def summarize_slice(df: pd.DataFrame, label: str) -> dict:
    if len(df) == 0:
        return {"label": label, "n": 0}
    d1, t1 = clustered_t(df, "d1_net_ex300")
    d5, t5 = clustered_t(df, "d5_net_ex300")
    d10, t10 = clustered_t(df, "d10_net_ex300")
    d15, t15 = clustered_t(df, "d15_net_ex300")
    y25 = df[df["yr"] == "2025"]["d5_net_ex300"]
    y26 = df[df["yr"] == "2026"]["d5_net_ex300"]
    q_pos = int((df.groupby("qtr")["d5_net_ex300"].mean() > 0).sum())
    q_tot = int(df["qtr"].nunique())
    return {
        "label": label, "n": int(len(df)),
        "d1_ex": round(d1, 2), "d5_ex": round(d5, 2), "t5": round(t5, 2) if np.isfinite(t5) else None,
        "d10_ex": round(d10, 2), "t10": round(t10, 2) if np.isfinite(t10) else None,
        "d15_ex": round(d15, 2),
        "win5": round(float((df["d5_net_ex300"] > 0).mean() * 100), 1),
        "y25_d5": round(float(y25.mean()), 2) if len(y25) else None,
        "y26_d5": round(float(y26.mean()), 2) if len(y26) else None,
        "q_pos": f"{q_pos}/{q_tot}",
    }


def fmt_row(s: dict) -> str:
    if s["n"] == 0:
        return f"  {s['label']:34s} | n=  0"
    return (
        f"  {s['label']:34s} | n={s['n']:3d} | D1={s['d1_ex']:+5.2f}% | "
        f"D5={s['d5_ex']:+5.2f}%(t={s['t5'] if s['t5'] is not None else 0:+5.2f}) | "
        f"D10={s['d10_ex']:+5.2f}% | win5={s['win5']:4.1f}% | 25={s['y25_d5'] if s['y25_d5'] is not None else 0:+5.2f}% | "
        f"26={s['y26_d5'] if s['y26_d5'] is not None else 0:+5.2f}% | Q={s['q_pos']}"
    )


def run_all_217_panel(pools: dict[str, list[str]], by_code: dict, all_dts: list[str], dt_idx: dict, csi: dict) -> dict:
    """Fast vectorized 2-year cross-sectional panel across ALL 217+ L3 tracks (buyable D5 net ex CSI300)."""
    eval_dts = [d for d in all_dts if "2025-01-02" <= d <= "2026-12-10"]
    est_names = [
        "raw_mean", "buy_mean", "ex_top1", "trim_sym1", "win5_mean", "win7_mean",
        "median", "mcap_w", "br_ge1", "br_ge2", "std_all", "std_noyz", "bowley", "top1_lead", "top2_gap",
    ]
    ic_by_day: dict[str, list[float]] = {k: [] for k in est_names}
    top10_ret: dict[str, list[float]] = {k: [] for k in est_names}
    yz_yes, yz_no, solo_drag, dragon_broad, crowd_hot = [], [], [], [], []

    for bi_idx, bdt in enumerate(eval_dts):
        bi = dt_idx[bdt]
        if bi < 1 or bi + 4 >= len(all_dts):
            continue
        tdt, dt5 = all_dts[bi - 1], all_dts[bi + 4]
        cb, c5 = csi.get(bdt, (0, 0)), csi.get(dt5, (0, 0))
        if cb[0] <= 0 or c5[1] <= 0:
            continue
        cd5 = (c5[1] / cb[0] - 1.0) * 100.0
        day_rows = []
        for nm, codes in pools.items():
            gs, yzs, mcs, d5s = [], [], [], []
            for c in codes:
                cm = by_code.get(c)
                if not cm:
                    continue
                pb, bb = cm.get(tdt), cm.get(bdt)
                if not pb or not bb or pb[3] <= 0 or bb[0] <= 0 or bb[4] <= 0:
                    continue
                g = (bb[0] / pb[3] - 1.0) * 100.0
                th = limit_up_thresh(c)
                yz = (g >= th) or (bb[0] == bb[1] == bb[2] and g >= th - 0.5)
                gs.append(g); yzs.append(yz); mcs.append(max(pb[6], 0.0))
                if not yz:
                    b5 = cm.get(dt5)
                    if b5 and b5[3] > 0:
                        d5s.append((b5[3] / bb[0] - 1.0) * 100.0)
            if len(gs) < 4 or not d5s:
                continue
            ord_i = np.argsort(-np.array(gs))
            arr = np.array(gs)[ord_i]
            yz_a = np.array(yzs)[ord_i]
            mc_a = np.array(mcs)[ord_i]
            ret5 = float(np.mean(d5s)) - cd5 - COST_RT
            bm = ~yz_a
            q75, q50, q25 = np.percentile(arr, [75, 50, 25])
            iqr = q75 - q25
            bow = (q75 + q25 - 2 * q50) / iqr if iqr > 1e-6 else 0.0
            row = {
                "raw_mean": float(arr.mean()),
                "buy_mean": float(arr[bm].mean()) if bm.any() else np.nan,
                "ex_top1": float(arr[1:].mean()),
                "trim_sym1": float(arr[1:-1].mean()) if len(arr) >= 5 else float(q50),
                "win5_mean": float(np.clip(arr, -10, 5).mean()),
                "win7_mean": float(np.clip(arr, -10, 7).mean()),
                "median": float(q50),
                "mcap_w": float(np.sum(arr * mc_a) / mc_a.sum()) if mc_a.sum() > 0 else float(arr.mean()),
                "br_ge1": float((arr >= 1.0).mean()), "br_ge2": float((arr >= 2.0).mean()),
                "std_all": float(arr.std(ddof=0)),
                "std_noyz": float(arr[bm].std(ddof=0)) if bm.sum() >= 3 else float(arr.std(ddof=0)),
                "bowley": float(bow), "top1_lead": float(arr[0] - arr[1]), "top2_gap": float(arr[1]),
                "has_yizi": int(yz_a.any()), "ret5": ret5, "yr": bdt[:4],
            }
            day_rows.append(row)
        if len(day_rows) < 50:
            continue
        ddf = pd.DataFrame(day_rows)
        mkt_g = float(ddf["raw_mean"].median())
        # Among strong-opening tracks (raw_mean - mkt_g >= 0.5%)
        strong = ddf[ddf["raw_mean"] - mkt_g >= 0.5]
        if len(strong) > 0:
            y1 = strong[strong["has_yizi"] == 1]["ret5"]
            y0 = strong[strong["has_yizi"] == 0]["ret5"]
            if len(y1): yz_yes.append(float(y1.mean()))
            if len(y0): yz_no.append(float(y0.mean()))
            sd_r = strong[(strong["ex_top1"] - mkt_g < 0.3) & (strong["top1_lead"] >= 3.0)]["ret5"]
            db_r = strong[(strong["ex_top1"] - mkt_g >= 0.3) & (strong["ex_top1"] - mkt_g < 2.0) & (strong["has_yizi"] == 1)]["ret5"]
            ch_r = strong[strong["ex_top1"] - mkt_g >= 2.0]["ret5"]
            if len(sd_r): solo_drag.append(float(sd_r.mean()))
            if len(db_r): dragon_broad.append(float(db_r.mean()))
            if len(ch_r): crowd_hot.append(float(ch_r.mean()))
        for k in est_names:
            sub = ddf[[k, "ret5"]].dropna()
            if len(sub) >= 30 and sub[k].nunique() >= 5:
                ic = spearmanr(sub[k], sub["ret5"]).statistic
                if np.isfinite(ic):
                    ic_by_day[k].append(float(ic))
                top10_ret[k].append(float(sub.nlargest(10, k)["ret5"].mean()))

    est_summary = {}
    for k in est_names:
        ics, t10 = np.array(ic_by_day[k]), np.array(top10_ret[k])
        ic_mu = float(ics.mean()) if len(ics) else 0.0
        ic_ir = float(ic_mu / ics.std(ddof=1)) if len(ics) > 1 and ics.std(ddof=1) > 1e-9 else 0.0
        est_summary[k] = {
            "days": int(len(ics)), "mean_ic": round(ic_mu, 4), "ic_ir": round(ic_ir, 3),
            "top10_d5_net_ex300": round(float(t10.mean()), 2) if len(t10) else 0.0,
            "top10_t": round(float(t10.mean() / (t10.std(ddof=1) / np.sqrt(len(t10)))), 2) if len(t10) > 1 else 0.0,
        }
    return {
        "eval_days": len(eval_dts),
        "strong_open_yizi_yes_d5": (len(yz_yes), round(float(np.mean(yz_yes)), 2)) if yz_yes else (0, 0),
        "strong_open_yizi_no_d5": (len(yz_no), round(float(np.mean(yz_no)), 2)) if yz_no else (0, 0),
        "solo_drag_d5": (len(solo_drag), round(float(np.mean(solo_drag)), 2)) if solo_drag else (0, 0),
        "dragon_plus_broad_d5": (len(dragon_broad), round(float(np.mean(dragon_broad)), 2)) if dragon_broad else (0, 0),
        "crowd_hot_ex_top1_ge2_d5": (len(crowd_hot), round(float(np.mean(crowd_hot)), 2)) if crowd_hot else (0, 0),
        "estimators": est_summary,
    }


def main() -> None:
    sig = pd.read_parquet(SSOT_PQ)
    pools = load_pools_json(POOLS_1215)
    csi = load_csi300()
    all_codes = sorted({c for cs in pools.values() for c in cs})
    bars_df, all_dts = load_daily_bars(all_codes)
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    by_code = {
        c: {r.dt: (float(r.aopen), float(r.ahigh), float(r.alow), float(r.aclose), float(r.volume), float(r.amount or 0), float(r.mcap or 0))
            for r in g.itertuples(index=False)}
        for c, g in bars_df.groupby("code")
    }
    df_all = compute_c1_features(sig, pools, by_code, all_dts, dt_idx, csi)
    df_c1 = df_all[df_all["c1_buy"]].copy()
    df_all.to_parquet(THIS / "rd086_p1_all472_features.parquet", index=False)

    print(f"=== RD086 PART 1: FULL 2Y SINGLE-STOCK & YIZI AUDIT (All#1={len(df_all)}, C1={len(df_c1)}, 120bps RT net ex300) ===")
    print("\n[1] DIRECT QUESTION: IS A YIZI LIMIT-UP STOCK GOOD OR BAD FOR BUYABLE PEERS?")
    for lbl, sub in [
        ("C1 ALL", df_c1),
        ("C1 has_yizi == 1 (有一字龙头)", df_c1[df_c1["has_yizi"] == 1]),
        ("C1 has_yizi == 0 (无一字龙头)", df_c1[df_c1["has_yizi"] == 0]),
        ("All#1 has_yizi == 1", df_all[df_all["has_yizi"] == 1]),
        ("All#1 has_yizi == 0", df_all[df_all["has_yizi"] == 0]),
        ("C1 top1_gap < 2%", df_c1[df_c1["top1_gap"] < 2.0]),
        ("C1 top1_gap 2%..5%", df_c1[(df_c1["top1_gap"] >= 2.0) & (df_c1["top1_gap"] < 5.0)]),
        ("C1 top1_gap 5%..9.5%", df_c1[(df_c1["top1_gap"] >= 5.0) & (df_c1["top1_gap"] < 9.5)]),
        ("C1 top1_gap >= 9.5% (封板/准一字)", df_c1[df_c1["top1_gap"] >= 9.5]),
        ("C1 top1_drag < 0.25%", df_c1[df_c1["top1_drag"] < 0.25]),
        ("C1 top1_drag 0.25%..0.60%", df_c1[(df_c1["top1_drag"] >= 0.25) & (df_c1["top1_drag"] < 0.60)]),
        ("C1 top1_drag 0.60%..1.20%", df_c1[(df_c1["top1_drag"] >= 0.60) & (df_c1["top1_drag"] < 1.20)]),
        ("C1 top1_drag >= 1.20%", df_c1[df_c1["top1_drag"] >= 1.20]),
    ]:
        print(fmt_row(summarize_slice(sub, lbl)))

    print("\n[2] 2x2 MATRIX: EX-TOP1 PEER STRENGTH x DRAGON/YIZI PRESENCE (C1 n=263)")
    for lbl, cond in [
        ("独苗孤拉: raw>=0.3%但ex_top1<0.3%", (df_c1["raw_mean_ex"] >= 0.3) & (df_c1["ex_top1_ex"] < 0.3)),
        ("真过线: raw>=0.3%且ex_top1>=0.3%", (df_c1["raw_mean_ex"] >= 0.3) & (df_c1["ex_top1_ex"] >= 0.3)),
        ("弱跟进(ex1<0.3%) + 有一字/强龙>=5%", (df_c1["ex_top1_ex"] < 0.3) & (df_c1["top1_gap"] >= 5.0)),
        ("弱跟进(ex1<0.3%) + 无强龙(<5%)", (df_c1["ex_top1_ex"] < 0.3) & (df_c1["top1_gap"] < 5.0)),
        ("健康跟进(0.3..2.0%) + 有一字", (df_c1["ex_top1_ex"] >= 0.3) & (df_c1["ex_top1_ex"] < 2.0) & (df_c1["has_yizi"] == 1)),
        ("健康跟进(0.3..2.0%) + 强龙5..9.5%", (df_c1["ex_top1_ex"] >= 0.3) & (df_c1["ex_top1_ex"] < 2.0) & (df_c1["has_yizi"] == 0) & (df_c1["top1_gap"] >= 5.0)),
        ("健康跟进(0.3..2.0%) + 齐涨无龙<5%", (df_c1["ex_top1_ex"] >= 0.3) & (df_c1["ex_top1_ex"] < 2.0) & (df_c1["top1_gap"] < 5.0)),
        ("偏热一致(ex1>=2.0%) + 有一字", (df_c1["ex_top1_ex"] >= 2.0) & (df_c1["has_yizi"] == 1)),
        ("偏热一致(ex1>=2.0%) + 无一字", (df_c1["ex_top1_ex"] >= 2.0) & (df_c1["has_yizi"] == 0)),
    ]:
        print(fmt_row(summarize_slice(df_c1[cond], lbl)))

    print("\n[3] SHOULD V2 EXCLUDE YIZI / TOP-1 / WINSORIZE? (C1 S/A/B HEAD-TO-HEAD)")
    for col, nm in [
        ("tier_orig", "Current V2 (含一字)"),
        ("tier_noyz", "V2 剔除一字涨停"),
        ("tier_not1", "V2 剔除Top1单股"),
        ("tier_win5", "V2 缩尾封顶+5%"),
        ("tier_win7", "V2 缩尾封顶+7%"),
    ]:
        print(f"  -- {nm} --")
        for tr in ("S", "A", "B"):
            print(fmt_row(summarize_slice(df_c1[df_c1[col] == tr], f"{nm} [{tr}]")))

    print("\n[3B] EXACT FLIP CASES (LIKE TODAY 12/23 RARE EARTH!): Orig=S ONLY BECAUSE OF YIZI/TOP1")
    for lbl, cond in [
        ("FLIP: Orig=S -> NoYizi!=S (靠一字进S)", (df_c1["tier_orig"] == "S") & (df_c1["tier_noyz"] != "S")),
        ("KEEP: Orig=S & NoYizi==S (去一字仍S)", (df_c1["tier_orig"] == "S") & (df_c1["tier_noyz"] == "S")),
        ("PROMOTE: Orig!=S -> NoYizi==S", (df_c1["tier_orig"] != "S") & (df_c1["tier_noyz"] == "S")),
        ("FLIP: Orig=S -> NoTop1!=S (靠Top1进S)", (df_c1["tier_orig"] == "S") & (df_c1["tier_not1"] != "S")),
        ("KEEP: Orig=S & NoTop1==S (去Top1仍S)", (df_c1["tier_orig"] == "S") & (df_c1["tier_not1"] == "S")),
    ]:
        print(fmt_row(summarize_slice(df_c1[cond], lbl)))

    print("\n[4] NONLINEAR CURVE OF EX_TOP1_EX_MKT (IS TODAY'S +3.72% CROWDED GAP GOOD OR BAD?)")
    bins = [(-99, 0), (0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 99)]
    for lo, hi in bins:
        print(fmt_row(summarize_slice(df_c1[(df_c1["ex_top1_ex"] >= lo) & (df_c1["ex_top1_ex"] < hi)], f"C1 ex_top1_ex [{lo},{hi})")))
    for lo, hi in bins:
        print(fmt_row(summarize_slice(df_all[(df_all["ex_top1_ex"] >= lo) & (df_all["ex_top1_ex"] < hi)], f"All#1 ex_top1_ex [{lo},{hi})")))

    print("\n[5] C1 ESTIMATOR IC RANKING (SPEARMAN IC vs D5_NET_EX300 & D10_NET_EX300)")
    est_cols = ["raw_mean_ex", "buy_mean_ex", "ex_top1_ex", "trim_sym1_ex", "win5_ex", "win7_ex", "med_ex",
                "mcap_ex", "amt_ex", "br_mkt", "br_ge1", "br_ge2", "std_orig", "std_noyz", "bowley_orig", "bowley_noyz",
                "top1_gap", "top2_gap", "top1_lead", "top1_drag", "v2_orig", "v2_noyz", "v2_not1", "v2_win7"]
    for c in est_cols:
        s = df_c1[[c, "d5_net_ex300", "d10_net_ex300", "yr"]].dropna()
        ic5 = spearmanr(s[c], s["d5_net_ex300"]).statistic
        ic10 = spearmanr(s[c], s["d10_net_ex300"]).statistic
        ic25 = spearmanr(s[s["yr"] == "2025"][c], s[s["yr"] == "2025"]["d5_net_ex300"]).statistic
        ic26 = spearmanr(s[s["yr"] == "2026"][c], s[s["yr"] == "2026"]["d5_net_ex300"]).statistic
        print(f"  {c:14s} | IC_D5={ic5:+.3f} (25={ic25:+.3f}, 26={ic26:+.3f}) | IC_D10={ic10:+.3f}")

    print("\n[6] ALL-217-L3 x 2-YEAR FULL MARKET CROSS-SECTIONAL PANEL")
    panel = run_all_217_panel(pools, by_code, all_dts, dt_idx, csi)
    print(f"  Panel days={panel['eval_days']} | StrongOpen+Yizi={panel['strong_open_yizi_yes_d5']} vs NoYizi={panel['strong_open_yizi_no_d5']}")
    print(f"  SoloDrag={panel['solo_drag_d5']} | Dragon+Broad={panel['dragon_plus_broad_d5']} | CrowdHot(ex1>=2%)={panel['crowd_hot_ex_top1_ge2_d5']}")
    for k, v in sorted(panel["estimators"].items(), key=lambda kv: kv[1]["mean_ic"], reverse=True):
        print(f"  {k:12s} | IC={v['mean_ic']:+.4f} (IR={v['ic_ir']:+.3f}) | Top10_D5_ex300={v['top10_d5_net_ex300']:+5.2f}%(t={v['top10_t']:+5.2f})")

    out = {"c1_n": len(df_c1), "all_n": len(df_all), "panel": panel}
    (THIS / "rd086_p1_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
