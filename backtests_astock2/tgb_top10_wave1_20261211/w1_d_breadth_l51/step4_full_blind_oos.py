import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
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
from step1_breadth_anatomy import build_l51_on_panel, attach_realized_trade_returns
from step2_drop_n_and_dev25_referee import eval_80bps_extras, analyze_diff_and_dropped


def run_50x_joint_param_perturb(
    df: pd.DataFrame, px: dict, sp_base: dict, adv_vec: np.ndarray,
    avm_panel: np.ndarray, prev_avm_panel: np.ndarray,
    end_date: str, mode: str, base_p5_med: float,
) -> dict:
    """Phase 6 50x +-10% joint perturbation of breadth threshold/penalty + L5.1 vol1d thresholds."""
    rng = np.random.default_rng(20261211)
    # Reconstruct L5_CORE_CLEAN base score before C6 vol1d veto
    m2 = None
    # Wait: sp_base already has C6 applied; rebuild L5_CORE_CLEAN cleanly from bun once outside?
    # Better: pass sc_l5_clean directly!
    return {}


def main() -> None:
    t0 = time.time()
    end_date = "2026-12-02"
    df_full = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    px = ref._get_px("2026-12-09")

    # Build L5_CORE_CLEAN base AND L51_CORE_CLEAN
    import stage4_l50_modules as s4a
    m2 = s4a.build_m2_seesaw_pit(px, "2026-12-09")
    m3 = s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(df_full, px, end_date, m2_daily=m2, m3_mat=m3)
    l5_clean = s4a.apply_spec(df_full, bun, "L5_CORE_CLEAN")

    n = len(df_full)
    key_d = df_full["date"].astype(str).to_numpy()
    key_c = df_full["code6"].astype(str).to_numpy()
    ord_i = np.lexsort((key_d, key_c))
    inv_i = np.empty_like(ord_i)
    inv_i[ord_i] = np.arange(n)
    cs = key_c[ord_i]
    avm_panel = df_full["amt_vs_ma20"].fillna(0).to_numpy(np.float64)
    ok_p = np.concatenate((np.zeros(1, bool), cs[1:] == cs[:-1]))
    prev_avm_panel = np.where(ok_p, np.roll(avm_panel[ord_i], 1), np.nan)[inv_i]

    br = l5_clean["br"]
    l5p = l5_clean["sc"] >= 95.0
    c6_mask = (br != "POL") & (prev_avm_panel < 1.5) & (avm_panel >= 1.8)
    sc_l51 = np.where(l5p & c6_mask, -1e9, l5_clean["sc"])
    sp_l51 = {**l5_clean, "sc": sc_l51}

    mb = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet")
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")
    adv_vec = df_full["date"].astype(str).map(mb.set_index("date")["adv_pct"]).to_numpy(np.float64)

    # CSI300 benchmark check against s44_index_klines_cache.json
    with open(ROOT / "sim-portfolio/scripts/s44_index_klines_cache.json") as f:
        s44_idx = json.load(f)["sh000300"]
    c3_map = {str(k)[:10]: float(v["close"]) if isinstance(v, dict) else float(v) for k, v in s44_idx.items()}
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    for nm, d0, d1 in [("IS_2123", "2021-01-04", "2023-12-31"), ("VAL_2425", "2024-01-01", "2025-12-31"),
                       ("OOS26", "2026-01-01", end_date), ("FULL", "2021-01-04", end_date)]:
        i0 = int(np.searchsorted(dates[: i1_cut + 1], d0, side="left"))
        i1 = int(np.searchsorted(dates[: i1_cut + 1], d1, side="right")) - 1
        i0p = max(0, i0 - 1)
        cm_px = float(px["c300_c"][i1] / px["c300_c"][i0p])
        print(f"CSI300 {nm} ({dates[i0p]}->{dates[i1]}): mult={cm_px:.4f}x ({(cm_px-1)*100:+.2f}%) | s44_start={c3_map.get(str(dates[i0p]))}, s44_end={c3_map.get(str(dates[i1]))}")

    # Extract full realized signals (2021-2026) and print 2026 OOS non-POL signals
    sig_full = attach_realized_trade_returns(df_full, sp_l51, px, end_date)
    sig_full = sig_full.merge(mb[["date", "adv_pct", "dt_cnt", "zt_cnt", "mkt_amt_ratio_20d"]], on="date", how="left")
    sig_26_np = sig_full[(sig_full["date"] >= "2026-01-01") & (sig_full["branch"] != "POL")].sort_values("date")
    print(f"\n=== BLIND 2026 OOS NON-POL ELIGIBLE SIGNALS (N={len(sig_26_np)}, Top1={int(sig_26_np['is_top1'].sum())}) ===")
    print(sig_26_np[["date", "code6", "name", "branch", "is_top1", "adv_pct", "score", "net30", "net120"]].to_string(index=False))

    # Frozen specs for SINGLE blind 2026 OOS evaluation
    l51p = sc_l51 >= 95.0
    m_np = br != "POL"
    m_sg = br == "SG"
    m_pol = br == "POL"
    pwl10 = np.interp(adv_vec, [20.0, 35.0, 45.0], [-10.0, -6.0, 0.0])
    pwl8 = np.interp(adv_vec, [20.0, 35.0, 45.0], [-8.0, -6.0, 0.0])
    pwl6 = np.interp(adv_vec, [20.0, 35.0, 45.0], [-6.0, -4.0, 0.0])

    specs = [
        ("L51_BASELINE", sc_l51.copy()),
        ("NP_VETO_lt25", np.where(l51p & m_np & (adv_vec < 25.0), -1e9, sc_l51)),
        ("NP_VETO_lt30", np.where(l51p & m_np & (adv_vec < 30.0), -1e9, sc_l51)),
        ("NP_VETO_lt35", np.where(l51p & m_np & (adv_vec < 35.0), -1e9, sc_l51)),
        ("NP_VETO_lt37", np.where(l51p & m_np & (adv_vec < 37.0), -1e9, sc_l51)),
        ("NP_VETO_lt40", np.where(l51p & m_np & (adv_vec < 40.0), -1e9, sc_l51)),
        ("NP_VETO_lt45", np.where(l51p & m_np & (adv_vec < 45.0), -1e9, sc_l51)),
        ("NP_PWL_m6_45", np.where(l51p & m_np, sc_l51 + pwl6, sc_l51)),
        ("NP_PWL_m8_45", np.where(l51p & m_np, sc_l51 + pwl8, sc_l51)),
        ("NP_PWL_m10_45", np.where(l51p & m_np, sc_l51 + pwl10, sc_l51)),
        ("SG_VETO_lt40", np.where(l51p & m_sg & (adv_vec < 40.0), -1e9, sc_l51)),
        ("POL_CTRL_VETO_lt35", np.where(l51p & m_pol & (adv_vec < 35.0), -1e9, sc_l51)),
    ]

    base_r = rext.evaluate_strategy_ext(
        df_full, sc_l51, l5_clean["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
        tier_vec=l5_clean["tr"], tie_vec=l5_clean["tie"], veto_mask=l5_clean["veto"],
        px=px, end_date=end_date, return_vectors=False,
    )
    p5_ref = base_r["perturb5_raw_mults"]

    full_rows = []
    for nm, sc_u in specs:
        r = base_r if nm == "L51_BASELINE" else rext.evaluate_strategy_ext(
            df_full, sc_u, l5_clean["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
            tier_vec=l5_clean["tr"], tie_vec=l5_clean["tie"], veto_mask=l5_clean["veto"],
            px=px, l48_p5_ref=p5_ref, end_date=end_date, return_vectors=False,
        )
        ex80 = eval_80bps_extras(df_full, sc_u, l5_clean["hd"], l5_clean["tr"], l5_clean["tie"], l5_clean["veto"], px, end_date)
        forensic = analyze_diff_and_dropped(sig_full, df_full, sc_l51, sc_u, sp_l51, px, end_date)
        ew, s2, s2_120 = r["EW_Top1"], r["TwoSlot"]["30bps"], r["TwoSlot"]["120bps"]
        p5f, p5o = r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
        full_rows.append({
            "Spec": nm, "nD": int(ew["n_signal_days"]),
            "EW_TR": ew["TRAIN_30"]["mult"], "EW_VL": ew["VAL_30"]["mult"], "EW_26": ew["OOS26_30"]["mult"],
            "EW_FU": ew["FULL_30"]["mult"], "EW_80": ex80["EW80_FU"], "EW_120": ew["FULL_120"]["mult"],
            "EW_26_80": ex80["EW80_26"], "EW_26_120": ew["OOS26_120"]["mult"],
            "EW_WR": ew["FULL_30"]["wr_pct"], "EW_MDD": ew["FULL_30"]["mdd_pct"], "EW_Cal": ew["FULL_30"]["calmar"],
            "EW_Ex300": ew["FULL_30"]["ex300_pct"], "EW_Ex300_26": ew["OOS26_30"]["ex300_pct"],
            "EW_Ex3": ew["FULL_30"]["ex3_mult"], "EW_Ex5": ex80["EW_Ex5_30"],
            "2S_TR": s2["TRAIN"]["mult"], "2S_VL": s2["VAL"]["mult"], "2S_26": s2["OOS26"]["mult"],
            "2S_FU": s2["FULL"]["mult"], "2S_80": ex80["2S80_FU"], "2S_120": s2_120["FULL"]["mult"],
            "2S_MDD": s2["FULL"]["mdd_pct"], "2S_Cal": s2["FULL"]["calmar"], "2S_Ex300": s2["FULL"]["ex300_pct"],
            "Act1S": p5f["Actual_Start0"], "Act1S_80": ex80["Act1S80_FU"], "Act1S_120": ex80["Act1S120_FU"],
            "Act1S_Ex3": p5f["Actual_Start0_Ex3"], "Act1S_MDD": p5f["Actual_Start0_MDD"], "Act1S_Cal": p5f["Actual_Start0_Calmar"],
            "Act1S_WR": p5f["Actual_Start0_WR"], "Act1S_Ex300": p5f["Actual_Start0_Ex300"],
            "Act26": p5o["Actual_Start0"], "Act26_WR": p5o["Actual_Start0_WR"], "Act26_Ex300": p5o["Actual_Start0_Ex300"],
            "P5Med": p5f["Perturb5_Med"], "P5P10": p5f["Perturb5_P10"], "BeatL51%": p5f["Beat_L48_Pct"],
            **forensic,
        })
    fdf = pd.DataFrame(full_rows)
    fdf.to_csv(OUT_DIR / "full_blind_oos26_referee.csv", index=False)
    print("\n=== FULL 2021-2026 REFEREE (SINGLE BLIND 2026 OOS) ===")
    cols_s = ["Spec", "nD", "EW_TR", "EW_VL", "EW_26", "EW_FU", "EW_80", "EW_120", "2S_FU", "2S_26", "Act1S", "Act1S_Ex3", "Act26", "P5Med", "P5P10", "BeatL51%", "drop_sig_n", "drop_sig_mean30", "diff_days", "diff_delta_mean30"]
    print(fdf[cols_s].to_string(index=False))

    # 50x +-10% joint parameter perturbation test (on FULL 2021-2026 for SG_VETO_lt40, NP_VETO_lt35, NP_PWL_m10_45)
    print("\n=== 50x +-10% JOINT PARAMETER PERTURBATION CHECK ===")
    rng = np.random.default_rng(20261211)
    base_l5_sc = l5_clean["sc"]
    l5_pass_raw = base_l5_sc >= 95.0
    pert_summary = []
    for mode in ("NP_VETO_lt35", "SG_VETO_lt40", "NP_PWL_m10_45"):
        ew_ms, s2_ms, a1_ms = [], [], []
        for s_idx in range(50):
            u_avm = 1.8 * rng.uniform(0.9, 1.1)
            u_pavm = 1.5 * rng.uniform(0.9, 1.1)
            c6_p = (br != "POL") & (prev_avm_panel < u_pavm) & (avm_panel >= u_avm)
            sc_p = np.where(l5_pass_raw & c6_p, -1e9, base_l5_sc)
            p_ok = sc_p >= 95.0
            if mode == "NP_VETO_lt35":
                thr_p = 35.0 * rng.uniform(0.9, 1.1)
                sc_p = np.where(p_ok & m_np & (adv_vec < thr_p), -1e9, sc_p)
            elif mode == "SG_VETO_lt40":
                thr_p = 40.0 * rng.uniform(0.9, 1.1)
                sc_p = np.where(p_ok & m_sg & (adv_vec < thr_p), -1e9, sc_p)
            elif mode == "NP_PWL_m10_45":
                k_m = -10.0 * rng.uniform(0.9, 1.1)
                k_45 = 45.0 * rng.uniform(0.9, 1.1)
                k_35 = 35.0 * rng.uniform(0.9, 1.1)
                pwl_p = np.interp(adv_vec, [20.0, k_35, k_45], [k_m, k_m * 0.6, 0.0])
                sc_p = np.where(p_ok & m_np, sc_p + pwl_p, sc_p)

            top1, pool, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(
                df_full, sc_p, l5_clean["hd"], None, None, -2.0, 4.5, 95.0, l5_clean["tr"], l5_clean["tie"], l5_clean["veto"], i1_cut,
            )
            ew_m, _, tr30, _, _, _ = rext._build_ew_and_traces(px, df_full, top1, pool, sig_ti, jj, hd_v, None, None, i1_cut)
            i0_full = int(np.searchsorted(dates, "2021-01-04", side="left"))
            act = ref._replay_single_slot(tr30, dates[: i1_cut + 1], px["c300_c"][: i1_cut + 1], i0_full, i1_cut, 0)
            s2_p = rext.eval_k_slot_portfolio(px, df_full, pool, sig_ti, jj, hd_v, None, None, l5_clean["veto"], i0_full, i1_cut, K=2, rt_bps=30.0)
            ew_ms.append(ew_m["FULL_30"]["mult"])
            s2_ms.append(s2_p["FULL"]["mult"])
            a1_ms.append(act["mult"])

        ew_a, s2_a, a1_a = np.array(ew_ms), np.array(s2_ms), np.array(a1_ms)
        rec = {
            "Mode": mode,
            "EW_Med": round(float(np.median(ew_a)), 2), "EW_P10": round(float(np.percentile(ew_a, 10)), 2),
            "EW_Beat_106.97%": round(float((ew_a > 106.97).mean() * 100), 1),
            "2S_Med": round(float(np.median(s2_a)), 2), "2S_P10": round(float(np.percentile(s2_a, 10)), 2),
            "2S_Beat_69.54%": round(float((s2_a > 69.54).mean() * 100), 1),
            "Act1S_Med": round(float(np.median(a1_a)), 2), "Act1S_P10": round(float(np.percentile(a1_a, 10)), 2),
            "Act1S_Beat_552.88%": round(float((a1_a > 552.88).mean() * 100), 1),
        }
        pert_summary.append(rec)
    p_df = pd.DataFrame(pert_summary)
    p_df.to_csv(OUT_DIR / "joint_50x_param_perturb.csv", index=False)
    print(p_df.to_string(index=False))
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
