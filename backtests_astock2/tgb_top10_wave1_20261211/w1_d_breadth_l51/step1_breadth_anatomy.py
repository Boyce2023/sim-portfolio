import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
RD049_DIR = ROOT / "sim-portfolio/backtests_astock2/rd049_traffic_light_granular_20261126"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_d_breadth_l51"
sys.path.insert(0, str(L50_DIR))

import l50_referee as ref
import stage4_l50_modules as s4a
from l50_px_builder import calc_fee_rates


def build_l51_on_panel(df: pd.DataFrame, px: dict, cutoff: str) -> dict:
    m2 = s4a.build_m2_seesaw_pit(px, cutoff)
    m3 = s4a.build_m3_resid_pit(px, cutoff)
    bun = s4a.build_pit_bundle(df, px, cutoff, m2_daily=m2, m3_mat=m3)
    base = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")

    n = len(df)
    key_d = df["date"].astype(str).to_numpy()
    key_c = df["code6"].astype(str).to_numpy()
    ord_i = np.lexsort((key_d, key_c))
    inv_i = np.empty_like(ord_i)
    inv_i[ord_i] = np.arange(n)
    cs = key_c[ord_i]
    avm_panel = df["amt_vs_ma20"].fillna(0).to_numpy(np.float64)
    ok_p = np.concatenate((np.zeros(1, bool), cs[1:] == cs[:-1]))
    prev_avm_panel = np.where(ok_p, np.roll(avm_panel[ord_i], 1), np.nan)[inv_i]

    sc = base["sc"].copy()
    br = base["br"]
    l5p = sc >= 95.0
    c6_mask = (br != "POL") & (prev_avm_panel < 1.5) & (avm_panel >= 1.8)
    sc = np.where(l5p & c6_mask, -1e9, sc)
    return {
        "sc": sc, "br": br, "tr": base["tr"],
        "hd": base["hd"], "tie": base["tie"], "veto": base["veto"],
    }


def attach_realized_trade_returns(df: pd.DataFrame, sp: dict, px: dict, end_date: str) -> pd.DataFrame:
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    sc = sp["sc"]
    hd = sp["hd"]
    br = sp["br"]
    tr = sp["tr"]
    tie = sp["tie"]
    veto = sp["veto"] if sp["veto"] is not None else np.zeros(len(df), dtype=bool)

    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    ds = df["date"].astype(str).to_numpy()
    m_924 = (ds >= ref.CUTOFF_924_LO) & (ds <= ref.CUTOFF_924_HI)
    m_ok = np.isfinite(sc) & (sc >= 95.0) & (~veto) & buy_ok & (ent_ti < i1_cut) & (~m_924) & (gap >= -2.0) & (gap <= 4.5)
    idxs = np.flatnonzero(m_ok)

    # Sort exactly like _pick_and_sort_pool
    c6_v = df["code6"].astype(str).to_numpy()
    order = np.lexsort((c6_v[idxs], -tie[idxs], -sc[idxs], -tr[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]

    cb30, cs30 = calc_fee_rates(30.0)
    cb120, cs120 = calc_fee_rates(120.0)
    jj = df["j"].to_numpy(np.int32)

    rows = []
    seen_ent = set()
    for r in idxs_s:
        et = int(ent_ti[r])
        is_top1 = et not in seen_ent
        seen_ent.add(et)
        m = int(jj[r])
        px_in = float(px["ao"][et, m])
        ex30, _, net30 = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r]), px_in, cb30, cs30)
        _, _, net120 = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r]), px_in, cb120, cs120)
        rows.append({
            "row_idx": int(r), "date": str(ds[r]), "entry_date": str(dates[et]),
            "exit_date": str(dates[min(ex30, i1_cut)]), "hold_actual": int(ex30 - et),
            "code6": str(df["code6"].iat[r]), "name": str(df["name"].iat[r]),
            "branch": str(br[r]), "tier": int(tr[r]), "score": float(sc[r]),
            "tie": float(tie[r]), "hd_plan": int(hd[r]), "is_top1": bool(is_top1),
            "amt_yi": float(df["amt_yi"].iat[r]), "abps": float(df["abps"].iat[r]),
            "gap_pct": float(gap[r]), "ew_dd20": float(df["ew_dd20"].iat[r]),
            "mkt_up_ratio": float(df["mkt_up_ratio"].iat[r]),
            "net30": float(net30) * 100.0, "net120": float(net120) * 100.0,
        })
    return pd.DataFrame(rows)


def bucket_summary(sub: pd.DataFrame, col: str = "adv_pct") -> pd.DataFrame:
    bins = [-1e9, 20.0, 30.0, 35.0, 40.0, 50.0, 1e9]
    labels = ["<20%", "20-30%", "30-35%", "35-40%", "40-50%", ">=50%"]
    s = sub.copy()
    s["bkt"] = pd.cut(s[col], bins=bins, labels=labels, right=False)
    out = []
    for lbl in labels:
        g = s[s["bkt"] == lbl]
        if len(g) == 0:
            out.append({"bucket": lbl, "n_sig": 0, "n_day": 0, "sig_mean30": np.nan, "sig_wr30": np.nan,
                        "day_ew30": np.nan, "day_ew120": np.nan, "day_wr30": np.nan, "day_ex5_ew30": np.nan})
            continue
        de = g.groupby("date").agg(n=("net30", "size"), m30=("net30", "mean"), m120=("net120", "mean"))
        de_ex5 = de.sort_values("n", ascending=False).iloc[5:] if len(de) > 5 else de.iloc[0:0]
        out.append({
            "bucket": lbl, "n_sig": int(len(g)), "n_day": int(len(de)),
            "sig_mean30": round(float(g["net30"].mean()), 2),
            "sig_wr30": round(float((g["net30"] > 0).mean() * 100.0), 1),
            "day_ew30": round(float(de["m30"].mean()), 2),
            "day_ew120": round(float(de["m120"].mean()), 2),
            "day_wr30": round(float((de["m30"] > 0).mean() * 100.0), 1),
            "day_ex5_ew30": round(float(de_ex5["m30"].mean()), 2) if len(de_ex5) else np.nan,
        })
    return pd.DataFrame(out)


def main() -> None:
    t0 = time.time()
    cut_dev = "2025-12-31"
    df_all = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_dev = df_all[df_all["date"] <= cut_dev].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px_dev = ref._get_px(cut_dev)

    sp_dev = build_l51_on_panel(df_dev, px_dev, cut_dev)
    sig_df = attach_realized_trade_returns(df_dev, sp_dev, px_dev, cut_dev)

    mb = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet")
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")
    mb = mb[mb["date"] <= cut_dev].sort_values("date").reset_index(drop=True)
    mb["adv_3d_ma"] = mb["adv_pct"].rolling(3, min_periods=1).mean()
    mb["adv_5d_ma"] = mb["adv_pct"].rolling(5, min_periods=1).mean()
    mb["dt_3d_ma"] = mb["dt_cnt"].rolling(3, min_periods=1).mean()
    # Notice: verify mkt_up_ratio vs adv_pct outlier dates
    d_chk = df_dev[["date", "mkt_up_ratio"]].drop_duplicates("date").merge(mb[["date", "adv_pct", "mkt_n"]], on="date")
    d_chk["abs_diff"] = (d_chk["mkt_up_ratio"] * 100.0 - d_chk["adv_pct"]).abs()
    print("=== Top 5 diffs between mkt_up_ratio*100 and adv_pct ===")
    print(d_chk.sort_values("abs_diff", ascending=False).head(5).to_string(index=False))

    sig_df = sig_df.merge(
        mb[["date", "adv_pct", "adv_3d_ma", "adv_5d_ma", "zt_cnt", "dt_cnt", "dt_3d_ma", "mkt_amt_ratio_20d", "med_ret", "t1_adv_pct", "t1_dt_cnt"]],
        on="date", how="left",
    )
    sig_df["period"] = np.where(sig_df["date"] <= "2023-12-31", "IS_2123", "VAL_2425")
    sig_df.to_csv(OUT_DIR / "l51_dev25_signals_with_breadth.csv", index=False)

    print(f"\n[DEV25 L5.1 Signals] total={len(sig_df)}, days={sig_df['date'].nunique()}, Top1_days={int(sig_df['is_top1'].sum())}")
    print("Branch counts (all signals / Top1):", sig_df["branch"].value_counts().to_dict(), "/", sig_df[sig_df["is_top1"]]["branch"].value_counts().to_dict())

    for grp_nm, m_grp in [
        ("NONPOL_ALL (SG+PB+US)", sig_df["branch"] != "POL"),
        ("SG_ONLY", sig_df["branch"] == "SG"),
        ("PB_ONLY", sig_df["branch"] == "PB"),
        ("US_ONLY", sig_df["branch"] == "US"),
        ("POL_CONTROL", sig_df["branch"] == "POL"),
        ("NONPOL_TOP1", (sig_df["branch"] != "POL") & sig_df["is_top1"]),
        ("POL_TOP1_CONTROL", (sig_df["branch"] == "POL") & sig_df["is_top1"]),
    ]:
        sub = sig_df[m_grp]
        print(f"\n=== BREADTH BUCKETS (DEV25 IS+VAL): {grp_nm} (N={len(sub)}, D={sub['date'].nunique()}) ===")
        print(bucket_summary(sub, "adv_pct").to_string(index=False))
        for p_nm in ("IS_2123", "VAL_2425"):
            sp_sub = sub[sub["period"] == p_nm]
            print(f"  -- {p_nm} (N={len(sp_sub)}, D={sp_sub['date'].nunique()}) --")
            print(bucket_summary(sp_sub, "adv_pct").to_string(index=False))

    # Continuous Spearman IC & 3d avg & dt_cnt checks on NONPOL vs POL
    print("\n=== CONTINUOUS SPEARMAN IC (Signal-level & Day-EW) ===")
    for grp_nm, m_grp in [("NONPOL", sig_df["branch"] != "POL"), ("SG", sig_df["branch"] == "SG"), ("PB", sig_df["branch"] == "PB"), ("US", sig_df["branch"] == "US"), ("POL", sig_df["branch"] == "POL")]:
        sub = sig_df[m_grp]
        for p_nm, pm in [("DEV25", slice(None)), ("IS_2123", sub["period"] == "IS_2123"), ("VAL_2425", sub["period"] == "VAL_2425")]:
            ss = sub[pm] if not isinstance(pm, slice) else sub
            de = ss.groupby("date").mean(numeric_only=True)
            row_ics = {}
            for col in ("adv_pct", "adv_3d_ma", "dt_cnt", "dt_3d_ma", "zt_cnt", "mkt_amt_ratio_20d"):
                r_ic, r_p = spearmanr(ss[col], ss["net30"], nan_policy="omit") if len(ss) >= 10 else (np.nan, np.nan)
                d_ic, d_p = spearmanr(de[col], de["net30"], nan_policy="omit") if len(de) >= 10 else (np.nan, np.nan)
                row_ics[col] = f"sig={r_ic:+.3f}(p={r_p:.3f})/day={d_ic:+.3f}(p={d_p:.3f})"
            print(f"  {grp_nm:<7} {p_nm:<8} (n={len(ss):3d},d={len(de):3d}): " + " | ".join(f"{k}:{v}" for k, v in row_ics.items()))

    # Additional check: dt_cnt buckets & adv_3d_ma buckets on NONPOL
    nonpol = sig_df[sig_df["branch"] != "POL"]
    print("\n=== NONPOL by adv_3d_ma buckets (DEV25) ===")
    print(bucket_summary(nonpol, "adv_3d_ma").to_string(index=False))
    print("\n=== NONPOL by dt_cnt buckets (DEV25) ===")
    dt_bins = [-1, 5, 15, 30, 60, 1e9]
    dt_lbls = ["0-4", "5-14", "15-29", "30-59", ">=60"]
    np_dt = nonpol.copy()
    np_dt["dt_bkt"] = pd.cut(np_dt["dt_cnt"], bins=dt_bins, labels=dt_lbls, right=False)
    for lbl in dt_lbls:
        g = np_dt[np_dt["dt_bkt"] == lbl]
        de = g.groupby("date")[["net30", "net120"]].mean() if len(g) else pd.DataFrame()
        print(f"  dt_cnt={lbl:<6}: n_sig={len(g):3d}, n_day={len(de):3d}, sig30={g['net30'].mean() if len(g) else np.nan:+.2f}%, day30={de['net30'].mean() if len(de) else np.nan:+.2f}%, wr={((de['net30']>0).mean()*100 if len(de) else np.nan):.1f}%")

    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
