#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD082: 2-year 24-month full-sample audit of C1 auction mean vs median/trimmed/breadth/skew."""
from __future__ import annotations
import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
CSI_PQ = ROOT / "sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
CSI_JSON = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w5_astock2_track_alpha/csi300_2y_cache.json"
OUT_DIR = Path(__file__).resolve().parent


def load_pools() -> dict[str, list[str]]:
    import sys
    sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"))
    from sector_pickers.common_pit_data import load_l3_pools_index
    res = load_l3_pools_index()
    idx = res[0] if isinstance(res, tuple) else res
    pools = {}
    for nm, v in idx.items():
        cs = v["codes"] if isinstance(v, dict) and "codes" in v else list(v)
        pools[nm] = [str(c).split(".")[0].zfill(6) for c in cs if c]
    return pools


def load_csi300() -> dict[str, tuple[float, float]]:
    m: dict[str, tuple[float, float]] = {}
    if CSI_PQ.exists():
        df = pd.read_parquet(CSI_PQ)
        for _, r in df.iterrows():
            m[str(r["date"])[:10]] = (float(r["csi300_open"]), float(r["csi300_close"]))
    if CSI_JSON.exists():
        j = json.loads(CSI_JSON.read_text(encoding="utf-8"))
        if isinstance(j, dict):
            rows = j.get("data") or j.get("rows") or j
            if isinstance(rows, dict):
                for d, v in rows.items():
                    if isinstance(v, dict):
                        m[str(d)[:10]] = (float(v.get("open", v.get("close", 0))), float(v.get("close", 0)))
                    elif isinstance(v, (int, float)):
                        m[str(d)[:10]] = (float(v), float(v))
            elif isinstance(rows, list):
                for r in rows:
                    d = str(r.get("date", ""))[:10]
                    if d:
                        m[d] = (float(r.get("open", r.get("close", 0))), float(r.get("close", 0)))
    return m


def compute_stock_features(sig: pd.DataFrame, pools: dict[str, list[str]], csi: dict[str, tuple[float, float]]) -> pd.DataFrame:
    needed_codes = sorted({c for nm in sig["l3_name_1"].unique() for c in pools.get(nm, [])})
    con = duckdb.connect(":memory:")
    c_in = ",".join(f"'{c}'" for c in needed_codes)
    df = con.execute(f"""
        SELECT strftime(date, '%Y-%m-%d') AS dt,
               substr(ticker, 1, 6) AS code,
               open / NULLIF(qfq_factor, 0) AS aopen,
               close / NULLIF(qfq_factor, 0) AS aclose,
               volume
        FROM read_parquet('{DAILY_PQ}')
        WHERE date >= '2024-12-20' AND substr(ticker, 1, 6) IN ({c_in})
        ORDER BY code, dt
    """).df()
    all_dts = sorted(df["dt"].unique())
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    by_code: dict[str, dict[str, tuple[float, float, float]]] = {}
    for code, g in df.groupby("code"):
        by_code[code] = {r.dt: (float(r.aopen), float(r.aclose), float(r.volume)) for r in g.itertuples(index=False)}
    return _assemble_rows(sig, pools, by_code, all_dts, dt_idx, csi)


def _limit_up_thresh(code: str) -> float:
    if code.startswith(("30", "68")):
        return 19.5
    if code.startswith(("8", "4", "92")):
        return 29.5
    return 9.5


def _assemble_rows(sig, pools, by_code, all_dts, dt_idx, csi) -> pd.DataFrame:
    recs = []
    for r in sig.itertuples(index=False):
        bdt = str(r.buy_date)[:10]
        tdt = str(r.trade_date)[:10]
        bi = dt_idx.get(bdt)
        ti = dt_idx.get(tdt)
        codes = pools.get(r.l3_name_1, [])
        if bi is None or ti is None or not codes:
            continue
        gaps, trad_d1, trad_d5, trad_d10 = [], [], [], []
        t0_lu = 0
        dt_d5 = all_dts[min(bi + 4, len(all_dts) - 1)]
        dt_d10 = all_dts[min(bi + 9, len(all_dts) - 1)]
        for c in codes:
            cm = by_code.get(c, {})
            p_bar = cm.get(tdt)
            b_bar = cm.get(bdt)
            if not p_bar or not b_bar or p_bar[1] <= 0 or b_bar[0] <= 0 or b_bar[2] <= 0:
                continue
            gap = (b_bar[0] / p_bar[1] - 1.0) * 100.0
            gaps.append((c, gap))
            # Check T0 limit-up count
            if ti > 0:
                pp_bar = cm.get(all_dts[ti - 1])
                if pp_bar and pp_bar[1] > 0:
                    t0_r = (p_bar[1] / pp_bar[1] - 1.0) * 100.0
                    if t0_r >= _limit_up_thresh(c):
                        t0_lu += 1
            # Tradable at buy_date open (exclude unbuyable limit-up open)
            if gap < _limit_up_thresh(c):
                trad_d1.append((b_bar[1] / b_bar[0] - 1.0) * 100.0)
                b5 = cm.get(dt_d5)
                if b5 and b5[1] > 0:
                    trad_d5.append((b5[1] / b_bar[0] - 1.0) * 100.0)
                b10 = cm.get(dt_d10)
                if b10 and b10[1] > 0:
                    trad_d10.append((b10[1] / b_bar[0] - 1.0) * 100.0)
        if not gaps:
            continue
        g_vals = sorted(x[1] for x in gaps)
        top1_code, top1_gap = max(gaps, key=lambda x: x[1])
        n = len(g_vals)
        mean_g = float(np.mean(g_vals))
        med_g = float(np.median(g_vals))
        trim1_g = float(np.mean(g_vals[:-1])) if n >= 4 else med_g
        trimsym_g = float(np.mean(g_vals[1:-1])) if n >= 5 else med_g
        mkt = float(r.mkt_t1_gap)
        csi_b = csi.get(bdt, (0.0, 0.0))
        csi_5 = csi.get(dt_d5, (0.0, 0.0))
        csi_10 = csi.get(dt_d10, (0.0, 0.0))
        csi_d1 = ((csi_b[1] / csi_b[0] - 1.0) * 100.0) if csi_b[0] > 0 else 0.0
        csi_d5 = ((csi_5[1] / csi_b[0] - 1.0) * 100.0) if (csi_b[0] > 0 and csi_5[1] > 0) else 0.0
        csi_d10 = ((csi_10[1] / csi_b[0] - 1.0) * 100.0) if (csi_b[0] > 0 and csi_10[1] > 0) else 0.0
        recs.append({
            "trade_date": tdt, "buy_date": bdt, "ym": r.ym, "yr": r.ym[:4],
            "has_zsxq": bool(r.has_zsxq), "l3_name": r.l3_name_1, "group": r.group_1,
            "pre_alert": bool(r.pre_alert), "rel_vr": float(r.rel_vr), "rel_vr_climax": bool(r.rel_vr_climax),
            "c1_buy": bool(r.c1_buy), "n_stk": n, "t0_lu": t0_lu,
            "ssot_t1_gap": float(r.t1_gap), "mkt_gap": mkt, "ssot_t1_ex": float(r.t1_ex),
            "mean_gap": mean_g, "med_gap": med_g, "trim1_gap": trim1_g, "trimsym_gap": trimsym_g,
            "mean_ex": mean_g - mkt, "med_ex": med_g - mkt, "trim1_ex": trim1_g - mkt, "trimsym_ex": trimsym_g - mkt,
            "skew": mean_g - med_g, "top1_gap": top1_gap, "top1_code": top1_code, "top1_drag": mean_g - trim1_g,
            "red_br": sum(v > 0 for v in g_vals) / n,
            "ex_br": sum(v > mkt for v in g_vals) / n,
            "ge05_br": sum(v >= 0.5 for v in g_vals) / n,
            "d1_raw": float(np.mean(trad_d1)) if trad_d1 else np.nan,
            "d1_ex300": (float(np.mean(trad_d1)) - csi_d1) if trad_d1 else np.nan,
            "d5_trad": float(np.mean(trad_d5)) if trad_d5 else np.nan,
            "d5_ex300": (float(np.mean(trad_d5)) - csi_d5) if trad_d5 else np.nan,
            "d10_trad": float(np.mean(trad_d10)) if trad_d10 else np.nan,
            "d10_ex300": (float(np.mean(trad_d10)) - csi_d10) if trad_d10 else np.nan,
            "track_d5": float(r.track_d5), "track_d10": float(r.track_d10),
            "track_max15": float(r.track_max15), "track_dd15": float(r.track_dd15),
        })
    return pd.DataFrame(recs)


def summarize(df: pd.DataFrame, label: str) -> dict:
    n = len(df)
    if n == 0:
        return {"label": label, "n": 0}
    y25 = df[df["yr"] == "2025"]
    y26 = df[df["yr"] == "2026"]
    return {
        "label": label, "n": n,
        "d1": df["d1_raw"].mean(), "d1_ex": df["d1_ex300"].mean(),
        "d5": df["track_d5"].mean(), "d5_ex300": df["d5_ex300"].mean(),
        "d10": df["track_d10"].mean(), "d10_ex300": df["d10_ex300"].mean(),
        "max15": df["track_max15"].mean(), "dd15": df["track_dd15"].mean(),
        "win_d5": (df["track_d5"] > 0).mean() * 100,
        "win_d10": (df["track_d10"] > 0).mean() * 100,
        "y25_d5": y25["track_d5"].mean() if len(y25) else np.nan,
        "y26_d5": y26["track_d5"].mean() if len(y26) else np.nan,
        "y25_d10": y25["track_d10"].mean() if len(y25) else np.nan,
        "y26_d10": y26["track_d10"].mean() if len(y26) else np.nan,
    }


def p_row(s: dict) -> str:
    if s["n"] == 0:
        return f"{s['label']:<28} n=0"
    return (
        f"{s['label']:<28} n={s['n']:3d} | D1={s['d1']:+5.2f}%(ex{s['d1_ex']:+5.2f}%) "
        f"| D5={s['d5']:+5.2f}%(超300 {s['d5_ex300']:+5.2f}%,胜{s['win_d5']:4.1f}%) "
        f"| D10={s['d10']:+5.2f}%(超300 {s['d10_ex300']:+5.2f}%) "
        f"| M15={s['max15']:+5.2f}% DD={s['dd15']:+5.2f}% "
        f"| 25/26 D5={s['y25_d5']:+5.2f}/{s['y26_d5']:+5.2f} D10={s['y25_d10']:+5.2f}/{s['y26_d10']:+5.2f}"
    )


def main() -> None:
    sig = pd.read_parquet(SSOT_PQ)
    pools = load_pools()
    csi = load_csi300()
    df = compute_stock_features(sig, pools, csi)
    df.to_parquet(OUT_DIR / "rd082_c1_skew_2y.parquet", index=False)
    diff = (df["mean_gap"] - df["ssot_t1_gap"]).abs()
    print(f"Loaded {len(df)}/{len(sig)} days | has_zsxq={df['has_zsxq'].sum()} | mean_gap vs ssot MAE={diff.mean():.3f}% | csi300 covered={df['d5_ex300'].notna().sum()}")

    for scope_nm, sub in [("ALL 476d (24m)", df), ("ZSXQ 433d", df[df["has_zsxq"]])]:
        print(f"\n================ {scope_nm} ================")
        pa = sub[(sub["pre_alert"]) & (~sub["rel_vr_climax"])]
        pa_c1 = pa[pa["c1_buy"]]
        print("--- A. Inside pre_alert & C1_BUY (like today 2026-12-22) ---")
        print(p_row(summarize(pa_c1, "All pre_alert C1_BUY")))
        print(p_row(summarize(pa_c1[pa_c1["med_ex"] < 0.3], "FAKE_MEAN: med_ex < 0.3%")))
        print(p_row(summarize(pa_c1[pa_c1["med_ex"] >= 0.3], "TRUE_BROAD: med_ex >= 0.3%")))
        print(p_row(summarize(pa_c1[pa_c1["trim1_ex"] < 0.3], "FAKE_TOP1: trim1_ex < 0.3%")))
        print(p_row(summarize(pa_c1[pa_c1["trim1_ex"] >= 0.3], "TRUE_TOP1: trim1_ex >= 0.3%")))
        print(p_row(summarize(pa_c1[pa_c1["ex_br"] < 0.55], "NARROW: ex_breadth < 55%")))
        print(p_row(summarize(pa_c1[pa_c1["ex_br"] >= 0.55], "WIDE:   ex_breadth >= 55%")))
        print(p_row(summarize(pa_c1[pa_c1["skew"] >= 0.5], "HIGH_SKEW: mean-med >= 0.5%")))
        print(p_row(summarize(pa_c1[pa_c1["skew"] < 0.5], "LOW_SKEW:  mean-med < 0.5%")))

        # Check the OTHER tail: pre_alert days rejected as mean_ex >= 2.0 or mean_ex < 0.3 where median disagrees!
        print("\n--- B. Disagreement Buckets on ALL pre_alert non-climax days ---")
        print(p_row(summarize(pa[(pa["mean_ex"] >= 2.0) & (pa["med_ex"] < 2.0) & (pa["med_ex"] >= 0.3)], "Saved from >=2.0 cap (med OK)")))
        print(p_row(summarize(pa[(pa["mean_ex"] < 0.3) & (pa["med_ex"] >= 0.3)], "Saved from <0.3 floor (med OK)")))
        print(p_row(summarize(pa[(pa["mean_ex"] >= 0.3) & (pa["mean_ex"] < 2.0) & (pa["med_ex"] < 0.3)], "Kicked by median (<0.3)")))

        # Check pre_alert == False days too!
        na = sub[(~sub["pre_alert"]) & (~sub["rel_vr_climax"])]
        print("\n--- C. Inside pre_alert=False (quiet opponent) C1_BUY ---")
        print(p_row(summarize(na, "All quiet-opp C1_BUY")))
        print(p_row(summarize(na[na["skew"] >= 0.5], "Quiet HIGH_SKEW >=0.5%")))
        print(p_row(summarize(na[na["med_ex"] < 0.0], "Quiet med_ex < 0%")))
        print(p_row(summarize(na[na["med_ex"] >= 0.0], "Quiet med_ex >= 0%")))
        print(p_row(summarize(na[na["med_ex"] >= 0.3], "Quiet med_ex >= 0.3%")))
        print(p_row(summarize(na[na["ex_br"] < 0.50], "Quiet ex_br < 50%")))
        print(p_row(summarize(na[na["ex_br"] >= 0.50], "Quiet ex_br >= 50%")))

        print("\n--- D. Full Strategy Variants (Baseline C1 vs Robust Estimators) ---")
        base = sub[sub["c1_buy"]]
        variants = [
            ("0. Baseline C1 (mean)", base),
            ("1. C1_MEDIAN [0.3,2.0)", sub[(~sub["rel_vr_climax"]) & ((~sub["pre_alert"]) | ((sub["med_ex"] >= 0.3) & (sub["med_ex"] < 2.0)))]),
            ("2. C1_TRIM1  [0.3,2.0)", sub[(~sub["rel_vr_climax"]) & ((~sub["pre_alert"]) | ((sub["trim1_ex"] >= 0.3) & (sub["trim1_ex"] < 2.0)))]),
            ("3. C1_TRIMSYM [0.3,2.0)", sub[(~sub["rel_vr_climax"]) & ((~sub["pre_alert"]) | ((sub["trimsym_ex"] >= 0.3) & (sub["trimsym_ex"] < 2.0)))]),
            ("4. C1 + med_ex>=0.3(alert)", base[(~base["pre_alert"]) | (base["med_ex"] >= 0.3)]),
            ("5. C1 + trim1_ex>=0.3(al)", base[(~base["pre_alert"]) | (base["trim1_ex"] >= 0.3)]),
            ("6. C1 + ex_br>=55%(alert)", base[(~base["pre_alert"]) | (base["ex_br"] >= 0.55)]),
            ("7. C1 + red_br>=60%(al)", base[(~base["pre_alert"]) | (base["red_br"] >= 0.60)]),
            ("8. C1 + no_fake_all(med<0)", base[~((base["skew"] >= 0.5) & (base["med_ex"] < 0.3))]),
            ("9. C1 + all_days med>=0.0", base[base["med_ex"] >= 0.0]),
            ("10. C1 + all_days ex_br>=.5", base[base["ex_br"] >= 0.50]),
        ]
        for vnm, vdf in variants:
            print(p_row(summarize(vdf, vnm)))

    # Print 24-month monthly comparison: Baseline C1 vs C1_MEDIAN vs C1+med>=0.3(alert)
    print("\n=== 24-MONTH CONSISTENCY (ALL 476d): Baseline vs C1_MEDIAN vs C1+med_ex>=0.3(alert) ===")
    b_m = df[df["c1_buy"]].groupby("ym")[["track_d5", "track_d10", "d5_ex300"]].agg(["count", "mean"])
    m1 = df[(~df["rel_vr_climax"]) & ((~df["pre_alert"]) | ((df["med_ex"] >= 0.3) & (df["med_ex"] < 2.0)))].groupby("ym")[["track_d5", "track_d10", "d5_ex300"]].agg(["count", "mean"])
    m2 = df[(df["c1_buy"]) & ((~df["pre_alert"]) | (df["med_ex"] >= 0.3))].groupby("ym")[["track_d5", "track_d10", "d5_ex300"]].agg(["count", "mean"])
    diff_months = 0
    win_m1_d5 = win_m2_d5 = win_m1_d10 = win_m2_d10 = 0
    for ym in sorted(df["ym"].unique()):
        bn = int(b_m.loc[ym, ("track_d5", "count")]) if ym in b_m.index else 0
        bd5 = float(b_m.loc[ym, ("track_d5", "mean")]) if ym in b_m.index else np.nan
        bd10 = float(b_m.loc[ym, ("track_d10", "mean")]) if ym in b_m.index else np.nan
        n1 = int(m1.loc[ym, ("track_d5", "count")]) if ym in m1.index else 0
        d5_1 = float(m1.loc[ym, ("track_d5", "mean")]) if ym in m1.index else np.nan
        d10_1 = float(m1.loc[ym, ("track_d10", "mean")]) if ym in m1.index else np.nan
        n2 = int(m2.loc[ym, ("track_d5", "count")]) if ym in m2.index else 0
        d5_2 = float(m2.loc[ym, ("track_d5", "mean")]) if ym in m2.index else np.nan
        d10_2 = float(m2.loc[ym, ("track_d10", "mean")]) if ym in m2.index else np.nan
        if n1 != bn or n2 != bn:
            diff_months += 1
            if not np.isnan(d5_1) and d5_1 > bd5: win_m1_d5 += 1
            if not np.isnan(d5_2) and d5_2 > bd5: win_m2_d5 += 1
            if not np.isnan(d10_1) and d10_1 > bd10: win_m1_d10 += 1
            if not np.isnan(d10_2) and d10_2 > bd10: win_m2_d10 += 1
        print(f"{ym} | Base(n={bn:2d}): D5={bd5:+5.2f} D10={bd10:+5.2f} | MED(n={n1:2d}): D5={d5_1:+5.2f} D10={d10_1:+5.2f} | C1+med(n={n2:2d}): D5={d5_2:+5.2f} D10={d10_2:+5.2f}")
    print(f"Changed months={diff_months}/24 | MED beats Base: D5 {win_m1_d5}/{diff_months}, D10 {win_m1_d10}/{diff_months} | C1+med beats Base: D5 {win_m2_d5}/{diff_months}, D10 {win_m2_d10}/{diff_months}")

    # List ALL historical days matching today's exact trap (pre_alert & c1_buy & med_ex < 0.3)
    traps = df[(df["pre_alert"]) & (df["c1_buy"]) & (df["med_ex"] < 0.3)].sort_values("buy_date")
    print(f"\n=== ALL {len(traps)} HISTORICAL 'SINGLE-STOCK DRAG' DAYS (pre_alert & C1_BUY & med_ex<0.3%) ===")
    for r in traps.itertuples(index=False):
        print(f"{r.buy_date} {r.l3_name[:12]:<12} | mean_ex={r.mean_ex:+5.2f}% med_ex={r.med_ex:+5.2f}% trim1_ex={r.trim1_ex:+5.2f}% top1={r.top1_code}({r.top1_gap:+5.1f}%) br={r.ex_br*100:4.0f}% | D1={r.d1_raw:+5.2f}% D5={r.track_d5:+5.2f}% D10={r.track_d10:+5.2f}% M15={r.track_max15:+5.2f}% DD={r.track_dd15:+5.2f}%")


if __name__ == "__main__":
    main()
