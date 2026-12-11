import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_d_breadth_l51"
sys.path.insert(0, str(L50_DIR))
sys.path.insert(0, str(OUT_DIR))

import l50_referee as ref
import l50_referee_ext as rext
from l50_px_builder import calc_fee_rates
from step1_breadth_anatomy import build_l51_on_panel


def eval_80bps_extras(
    df: pd.DataFrame, sc: np.ndarray, hd: np.ndarray, tr: np.ndarray, tie: np.ndarray, veto: np.ndarray | None,
    px: dict, end_date: str,
) -> dict:
    """Compute exact 80bps EW, 2Slot, and Act_1S + Ex3/Ex5 metrics."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    top1_by_ent, pool_by_ent, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(
        df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut,
    )
    i0_full = int(np.searchsorted(dates, "2021-01-04", side="left"))
    s2_80 = rext.eval_k_slot_portfolio(
        px, df, pool_by_ent, sig_ti, jj, hd_v, None, None, veto, i0_full, i1_cut, K=2, rt_bps=80.0,
    )

    cb80, cs80 = calc_fee_rates(80.0)
    cb30, cs30 = calc_fee_rates(30.0)
    cb120, cs120 = calc_fee_rates(120.0)
    T_w = i1_cut + 1
    day_r80: list[list[float]] = [[] for _ in range(T_w)]
    tr80: dict[int, tuple[int, np.ndarray, float, int]] = {}
    tr120: dict[int, tuple[int, np.ndarray, float, int]] = {}
    ew_rows80 = []
    top1_rets30 = []
    for et in sorted(top1_by_ent):
        if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
            continue
        r0 = top1_by_ent[et]
        m = int(jj[r0])
        px_in = float(px["ao"][et, m])
        ex80, dr80, net80 = ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, cb80, cs80)
        ex120, dr120, net120 = ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, cb120, cs120)
        _, _, net30 = ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, cb30, cs30)
        tr80[et] = (ex80, dr80, net80, int(sig_ti[r0]))
        tr120[et] = (ex120, dr120, net120, int(sig_ti[r0]))
        top1_rets30.append(net30)
        for s_i, rv in enumerate(dr80):
            if et + s_i < T_w:
                day_r80[et + s_i].append(float(rv))
        ew_rows80.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex80, i1_cut)]), "ret": net80})

    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r80], dtype=np.float64)
    hf = np.array([1.0 if x else 0.0 for x in day_r80], dtype=np.float64)
    ew_df80 = pd.DataFrame(ew_rows80)
    ew80_full = ref._slice_metrics(dates[:T_w], p80, hf, c300[:T_w], ew_df80, "2021-01-04", str(dates[i1_cut]))
    ew80_tr = ref._slice_metrics(dates[:T_w], p80, hf, c300[:T_w], ew_df80, "2021-01-04", "2023-12-31")
    ew80_vl = ref._slice_metrics(dates[:T_w], p80, hf, c300[:T_w], ew_df80, "2024-01-01", "2025-12-31")
    ew80_26 = ref._slice_metrics(dates[:T_w], p80, hf, c300[:T_w], ew_df80, "2026-01-01", str(dates[i1_cut]))

    act80 = ref._replay_single_slot(tr80, dates[:T_w], c300[:T_w], i0_full, i1_cut, 0)
    act120 = ref._replay_single_slot(tr120, dates[:T_w], c300[:T_w], i0_full, i1_cut, 0)

    # Also compute EW Ex5
    ew_ex5_30 = float(np.prod(np.sort(1.0 + np.array(top1_rets30))[:-5])) if len(top1_rets30) > 5 else 1.0
    return {
        "EW80_FU": ew80_full["mult"], "EW80_TR": ew80_tr["mult"], "EW80_VL": ew80_vl["mult"], "EW80_26": ew80_26["mult"],
        "EW_Ex300_FU": ew80_full["ex300_pct"], "EW_Ex5_30": round(ew_ex5_30, 2),
        "2S80_FU": s2_80["FULL"]["mult"], "2S80_TR": s2_80["TRAIN"]["mult"], "2S80_VL": s2_80["VAL"]["mult"], "2S80_26": s2_80["OOS26"]["mult"],
        "Act1S80_FU": act80["mult"], "Act1S120_FU": act120["mult"],
    }


def analyze_diff_and_dropped(
    sig_df: pd.DataFrame, df: pd.DataFrame, sc_base: np.ndarray, sc_new: np.ndarray,
    sp_base: dict, px: dict, end_date: str,
) -> dict:
    """Forensic audit of both dropped pool signals (drop_n) and Top1 difference days."""
    # 1. Pool signals removed (sc_base >= 95 & sc_new < 95) among eligible sig_df rows
    new_passed_set = set(np.flatnonzero(sc_new >= 95.0).tolist())
    sig_df = sig_df.copy()
    sig_df["kept"] = sig_df["row_idx"].isin(new_passed_set)
    dropped = sig_df[~sig_df["kept"]]
    drop_n = int(len(dropped))
    if drop_n > 0:
        d_r30 = dropped["net30"].to_numpy(np.float64)
        d_r120 = dropped["net120"].to_numpy(np.float64)
        d_ex1 = float(np.sort(d_r30)[:-1].mean()) if drop_n > 1 else float("nan")
        d_ex_min1 = float(np.sort(d_r30)[1:].mean()) if drop_n > 1 else float("nan")
        drop_stats = {
            "drop_sig_n": drop_n,
            "drop_sig_mean30": round(float(d_r30.mean()), 2),
            "drop_sig_med30": round(float(np.median(d_r30)), 2),
            "drop_sig_wr30": round(float((d_r30 > 0).mean() * 100.0), 1),
            "drop_sig_mean120": round(float(d_r120.mean()), 2),
            "drop_sig_exTop1_30": round(d_ex1, 2) if np.isfinite(d_ex1) else np.nan,
            "drop_sig_exBot1_30": round(d_ex_min1, 2) if np.isfinite(d_ex_min1) else np.nan,
        }
    else:
        drop_stats = {
            "drop_sig_n": 0, "drop_sig_mean30": np.nan, "drop_sig_med30": np.nan,
            "drop_sig_wr30": np.nan, "drop_sig_mean120": np.nan,
            "drop_sig_exTop1_30": np.nan, "drop_sig_exBot1_30": np.nan,
        }

    # 2. Exact Top1 difference days via _pick_and_sort_pool
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    top1_b, _, _, _, _, hd_b, jj_b = ref._pick_and_sort_pool(
        df, sc_base, sp_base["hd"], None, None, -2.0, 4.5, 95.0, sp_base["tr"], sp_base["tie"], sp_base["veto"], i1_cut,
    )
    top1_n, _, _, _, _, hd_n, jj_n = ref._pick_and_sort_pool(
        df, sc_new, sp_base["hd"], None, None, -2.0, 4.5, 95.0, sp_base["tr"], sp_base["tie"], sp_base["veto"], i1_cut,
    )
    cb30, cs30 = calc_fee_rates(30.0)
    ret_map = sig_df.set_index("row_idx")["net30"].to_dict()
    all_ets = sorted(set(top1_b.keys()) | set(top1_n.keys()))
    deltas = []
    base_top1_rets = []
    new_top1_rets = []
    n_tocash, n_rerank = 0, 0
    for et in all_ets:
        rb = top1_b.get(et)
        rn = top1_n.get(et)
        if rb == rn:
            continue
        ret_b = ret_map.get(rb) if rb is not None else 0.0
        if ret_b is None and rb is not None:
            _, _, nr = ref._trace_trade_px(px, int(jj_b[rb]), et, i1_cut, int(hd_b[rb]), float(px["ao"][et, int(jj_b[rb])]), cb30, cs30)
            ret_b = nr * 100.0
        ret_n = ret_map.get(rn) if rn is not None else 0.0
        if ret_n is None and rn is not None:
            _, _, nr = ref._trace_trade_px(px, int(jj_n[rn]), et, i1_cut, int(hd_n[rn]), float(px["ao"][et, int(jj_n[rn])]), cb30, cs30)
            ret_n = nr * 100.0
        if rn is None:
            n_tocash += 1
        else:
            n_rerank += 1
        base_top1_rets.append(float(ret_b))
        new_top1_rets.append(float(ret_n))
        deltas.append(float(ret_n) - float(ret_b))

    if deltas:
        d_arr = np.array(deltas, dtype=np.float64)
        b_arr = np.array(base_top1_rets, dtype=np.float64)
        ex1_d = float(np.sort(d_arr)[:-1].mean()) if len(d_arr) > 1 else np.nan
        diff_stats = {
            "diff_days": len(deltas), "to_cash": n_tocash, "rerank": n_rerank,
            "diff_base_mean30": round(float(b_arr.mean()), 2),
            "diff_new_mean30": round(float(np.mean(new_top1_rets)), 2),
            "diff_delta_mean30": round(float(d_arr.mean()), 2),
            "diff_delta_med30": round(float(np.median(d_arr)), 2),
            "diff_improve_pct": round(float((d_arr > 0).mean() * 100.0), 1),
            "diff_delta_exTop1": round(ex1_d, 2) if np.isfinite(ex1_d) else np.nan,
        }
    else:
        diff_stats = {
            "diff_days": 0, "to_cash": 0, "rerank": 0,
            "diff_base_mean30": np.nan, "diff_new_mean30": np.nan,
            "diff_delta_mean30": np.nan, "diff_delta_med30": np.nan,
            "diff_improve_pct": np.nan, "diff_delta_exTop1": np.nan,
        }
    return {**drop_stats, **diff_stats}


def main() -> None:
    t0 = time.time()
    cut_dev = "2025-12-31"
    df_all = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_dev = df_all[df_all["date"] <= cut_dev].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px_dev = ref._get_px(cut_dev)

    sp_dev = build_l51_on_panel(df_dev, px_dev, cut_dev)
    sig_df = pd.read_csv(OUT_DIR / "l51_dev25_signals_with_breadth.csv", dtype={"code6": str})
    sig_df["code6"] = sig_df["code6"].str.zfill(6)

    mb = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet")
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")
    mb = mb[mb["date"] <= cut_dev].sort_values("date").reset_index(drop=True)
    mb["adv_3d_ma"] = mb["adv_pct"].rolling(3, min_periods=1).mean()

    d_ser = df_dev["date"].astype(str)
    adv_vec = d_ser.map(mb.set_index("date")["adv_pct"]).to_numpy(np.float64)
    adv3d_vec = d_ser.map(mb.set_index("date")["adv_3d_ma"]).to_numpy(np.float64)
    dt_vec = d_ser.map(mb.set_index("date")["dt_cnt"]).to_numpy(np.float64)

    # 1. Print EVERY NONPOL eligible signal with adv_pct < 45% in DEV25
    np_lt45 = sig_df[(sig_df["branch"] != "POL") & (sig_df["adv_pct"] < 45.0)].sort_values(["adv_pct", "date", "code6"])
    np_lt45.to_csv(OUT_DIR / "dev25_nonpol_adv_lt45_trades.csv", index=False)
    print(f"=== ALL DEV25 NON-POL ELIGIBLE SIGNALS WITH adv_pct < 45% (N={len(np_lt45)}) ===")
    cols_show = ["date", "code6", "name", "branch", "is_top1", "adv_pct", "adv_3d_ma", "dt_cnt", "score", "net30", "net120"]
    print(np_lt45[cols_show].to_string(index=False))

    # Print POL < 45% summary by threshold
    pol_df = sig_df[sig_df["branch"] == "POL"]
    print("\n=== POL CONTROL SUMMARY FOR adv_pct < thr (DEV25) ===")
    for thr in (25, 30, 35, 37, 40, 45):
        sub = pol_df[pol_df["adv_pct"] < thr]
        t1 = sub[sub["is_top1"]]
        print(f"  POL <{thr}%: n_sig={len(sub):3d} mean30={sub['net30'].mean() if len(sub) else np.nan:+.2f}% wr={(sub['net30']>0).mean()*100 if len(sub) else np.nan:.1f}% | Top1 n={len(t1):2d} mean30={t1['net30'].mean() if len(t1) else np.nan:+.2f}%")

    # 2. Build grid specs strictly on DEV25 (ZERO 2026 peeking!)
    sc0 = sp_dev["sc"]
    br = sp_dev["br"]
    l5p = sc0 >= 95.0
    m_nonpol = br != "POL"
    m_sg = br == "SG"
    m_pb = br == "PB"
    m_us = br == "US"
    m_pol = br == "POL"

    specs: list[tuple[str, np.ndarray]] = [("L51_BASELINE", sc0.copy())]

    # Non-POL hard vetoes & soft penalties across thresholds
    for thr in (25, 30, 35, 37, 40, 45):
        cond = l5p & m_nonpol & (adv_vec < thr)
        sc_v = np.where(cond, -1e9, sc0)
        specs.append((f"NP_VETO_lt{thr}", sc_v))
        for pen in (2.0, 4.0, 6.0):
            sc_p = sc0.copy()
            sc_p[cond] -= pen
            specs.append((f"NP_PEN{int(pen)}_lt{thr}", sc_p))

    # Non-POL smooth piecewise linear (pwl) penalties
    pwl_pen4 = np.interp(adv_vec, [20.0, 35.0, 45.0], [-6.0, -4.0, 0.0])
    pwl_pen6 = np.interp(adv_vec, [20.0, 35.0, 45.0], [-8.0, -6.0, 0.0])
    sc_pwl4 = sc0.copy()
    sc_pwl4[l5p & m_nonpol] += pwl_pen4[l5p & m_nonpol]
    specs.append(("NP_PWL_m6_45", sc_pwl4))
    sc_pwl6 = sc0.copy()
    sc_pwl6[l5p & m_nonpol] += pwl_pen6[l5p & m_nonpol]
    specs.append(("NP_PWL_m8_45", sc_pwl6))

    # Individual branch vetoes (SG only, PB only, US only)
    for b_nm, b_m in [("SG", m_sg), ("PB", m_pb), ("US", m_us)]:
        for thr in (30, 35, 37, 40, 45):
            cond = l5p & b_m & (adv_vec < thr)
            specs.append((f"{b_nm}_VETO_lt{thr}", np.where(cond, -1e9, sc0)))
        for pen in (4.0, 6.0):
            cond40 = l5p & b_m & (adv_vec < 40.0)
            sc_bp = sc0.copy()
            sc_bp[cond40] -= pen
            specs.append((f"{b_nm}_PEN{int(pen)}_lt40", sc_bp))

    # Diagnostic controls: adv_3d_ma, dt_cnt, POL veto
    for thr in (35, 40):
        specs.append((f"NP_3DMA_VETO_lt{thr}", np.where(l5p & m_nonpol & (adv3d_vec < thr), -1e9, sc0)))
    for dthr in (20, 30):
        specs.append((f"NP_DT_VETO_ge{dthr}", np.where(l5p & m_nonpol & (dt_vec >= dthr), -1e9, sc0)))
    for thr in (30, 35, 40):
        specs.append((f"POL_CTRL_VETO_lt{thr}", np.where(l5p & m_pol & (adv_vec < thr), -1e9, sc0)))

    # Evaluate all specs on DEV25
    base_res = rext.evaluate_strategy_ext(
        df_dev, sc0, sp_dev["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
        tier_vec=sp_dev["tr"], tie_vec=sp_dev["tie"], veto_mask=sp_dev["veto"],
        px=px_dev, end_date=cut_dev, return_vectors=False,
    )
    p5_ref = base_res["perturb5_raw_mults"]

    rows = []
    for nm, sc_use in specs:
        r = base_res if nm == "L51_BASELINE" else rext.evaluate_strategy_ext(
            df_dev, sc_use, sp_dev["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
            tier_vec=sp_dev["tr"], tie_vec=sp_dev["tie"], veto_mask=sp_dev["veto"],
            px=px_dev, l48_p5_ref=p5_ref, end_date=cut_dev, return_vectors=False,
        )
        ex80 = eval_80bps_extras(df_dev, sc_use, sp_dev["hd"], sp_dev["tr"], sp_dev["tie"], sp_dev["veto"], px_dev, cut_dev)
        forensic = analyze_diff_and_dropped(sig_df, df_dev, sc0, sc_use, sp_dev, px_dev, cut_dev)
        ew, s2, s2_120 = r["EW_Top1"], r["TwoSlot"]["30bps"], r["TwoSlot"]["120bps"]
        p5f = r["MC50_Perturb5"]["FULL"]
        rows.append({
            "Spec": nm, "nD": int(ew["n_signal_days"]),
            "EW_TR": ew["TRAIN_30"]["mult"], "EW_VL": ew["VAL_30"]["mult"],
            "EW_FU": ew["FULL_30"]["mult"], "EW_80": ex80["EW80_FU"], "EW_120": ew["FULL_120"]["mult"],
            "EW_WR": ew["FULL_30"]["wr_pct"], "EW_MDD": ew["FULL_30"]["mdd_pct"], "EW_Ex300": ew["FULL_30"]["ex300_pct"],
            "EW_Ex3": ew["FULL_30"]["ex3_mult"], "EW_Ex5": ex80["EW_Ex5_30"],
            "2S_TR": s2["TRAIN"]["mult"], "2S_VL": s2["VAL"]["mult"],
            "2S_FU": s2["FULL"]["mult"], "2S_80": ex80["2S80_FU"], "2S_120": s2_120["FULL"]["mult"],
            "2S_MDD": s2["FULL"]["mdd_pct"], "2S_Cal": s2["FULL"]["calmar"], "2S_Ex300": s2["FULL"]["ex300_pct"],
            "Act1S": p5f["Actual_Start0"], "Act1S_80": ex80["Act1S80_FU"], "Act1S_120": ex80["Act1S120_FU"],
            "Act1S_Ex3": p5f["Actual_Start0_Ex3"], "Act1S_MDD": p5f["Actual_Start0_MDD"], "Act1S_Cal": p5f["Actual_Start0_Calmar"],
            "P5Med": p5f["Perturb5_Med"], "P5P10": p5f["Perturb5_P10"], "BeatL51%": p5f["Beat_L48_Pct"],
            **forensic,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "dev25_referee_grid.csv", index=False)
    print("\n=== DEV25 REFEREE GRID & MARGINAL DROP_N AUTOPSY (2021-2025, ZERO 2026 PEEKING) ===")
    cols_p = [
        "Spec", "nD", "EW_TR", "EW_VL", "EW_FU", "EW_120", "2S_TR", "2S_VL", "2S_FU", "2S_120",
        "Act1S", "Act1S_Ex3", "P5Med", "P5P10", "BeatL51%",
        "drop_sig_n", "drop_sig_mean30", "drop_sig_wr30", "drop_sig_exTop1_30",
        "diff_days", "to_cash", "diff_delta_mean30", "diff_improve_pct", "diff_delta_exTop1",
    ]
    print(out_df[cols_p].to_string(index=False))
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
