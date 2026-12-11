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
from step1_breadth_anatomy import build_l51_on_panel
from step2_drop_n_and_dev25_referee import eval_80bps_extras, analyze_diff_and_dropped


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
    adv_vec = df_dev["date"].astype(str).map(mb.set_index("date")["adv_pct"]).to_numpy(np.float64)

    sc0 = sp_dev["sc"]
    br = sp_dev["br"]
    l5p = sc0 >= 95.0
    m_nonpol = br != "POL"
    m_sg = br == "SG"

    specs: list[tuple[str, np.ndarray]] = [("L51_BASELINE", sc0.copy())]
    for thr in (30, 35, 40):
        cond_np = l5p & m_nonpol & (adv_vec < thr)
        for pen in (8.0, 10.0, 12.0, 15.0, 20.0):
            sc_p = sc0.copy()
            sc_p[cond_np] -= pen
            specs.append((f"NP_PEN{int(pen)}_lt{thr}", sc_p))
        cond_sg = l5p & m_sg & (adv_vec < thr)
        for pen in (8.0, 10.0, 12.0, 15.0, 20.0):
            sc_s = sc0.copy()
            sc_s[cond_sg] -= pen
            specs.append((f"SG_PEN{int(pen)}_lt{thr}", sc_s))

    # Smooth pwl deeper penalties
    for max_pen in (10.0, 15.0, 20.0):
        pwl_np = np.interp(adv_vec, [20.0, 35.0, 45.0], [-max_pen, -max_pen * 0.6, 0.0])
        sc_p = sc0.copy()
        sc_p[l5p & m_nonpol] += pwl_np[l5p & m_nonpol]
        specs.append((f"NP_PWL_m{int(max_pen)}_45", sc_p))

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
        forensic = analyze_diff_and_dropped(sig_df, df_dev, sc0, sc_use, sp_dev, px_dev, cut_dev)
        ew, s2 = r["EW_Top1"], r["TwoSlot"]["30bps"]
        p5f = r["MC50_Perturb5"]["FULL"]
        rows.append({
            "Spec": nm, "nD": int(ew["n_signal_days"]),
            "EW_TR": ew["TRAIN_30"]["mult"], "EW_VL": ew["VAL_30"]["mult"],
            "EW_FU": ew["FULL_30"]["mult"], "EW_120": ew["FULL_120"]["mult"],
            "2S_TR": s2["TRAIN"]["mult"], "2S_VL": s2["VAL"]["mult"], "2S_FU": s2["FULL"]["mult"],
            "Act1S": p5f["Actual_Start0"], "Act1S_Ex3": p5f["Actual_Start0_Ex3"],
            "P5Med": p5f["Perturb5_Med"], "P5P10": p5f["Perturb5_P10"], "BeatL51%": p5f["Beat_L48_Pct"],
            "drop_n": forensic["drop_sig_n"], "drop_m30": forensic["drop_sig_mean30"], "drop_ex1": forensic["drop_sig_exTop1_30"],
            "diff_d": forensic["diff_days"], "diff_dm30": forensic["diff_delta_mean30"], "diff_ex1": forensic["diff_delta_exTop1"],
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "dev25_deep_penalty_plateau.csv", index=False)
    print(df_out.to_string(index=False))

    # Print exact Top1 difference days for NP_VETO_lt30, NP_VETO_lt35, NP_VETO_lt40
    dates = px_dev["dates"]
    i1_cut = int(np.searchsorted(dates, cut_dev, side="right")) - 1
    top1_b, _, _, _, _, _, _ = ref._pick_and_sort_pool(
        df_dev, sc0, sp_dev["hd"], None, None, -2.0, 4.5, 95.0, sp_dev["tr"], sp_dev["tie"], sp_dev["veto"], i1_cut,
    )
    sig_map = sig_df.set_index("row_idx").to_dict(orient="index")
    for thr in (30, 35, 40):
        sc_v = np.where(l5p & m_nonpol & (adv_vec < thr), -1e9, sc0)
        top1_n, _, _, _, _, _, _ = ref._pick_and_sort_pool(
            df_dev, sc_v, sp_dev["hd"], None, None, -2.0, 4.5, 95.0, sp_dev["tr"], sp_dev["tie"], sp_dev["veto"], i1_cut,
        )
        print(f"\n=== EXACT TOP1 DIFFERENCE DAYS: NP_VETO_lt{thr} ===")
        for et in sorted(set(top1_b) | set(top1_n)):
            rb, rn = top1_b.get(et), top1_n.get(et)
            if rb == rn:
                continue
            ib = sig_map.get(rb, {})
            in_ = sig_map.get(rn, {})
            rb_ret = ib.get("net30", 0.0)
            rn_ret = in_.get("net30", 0.0)
            b_str = f"{ib.get('code6','')} {ib.get('name','')}({ib.get('branch','')}, {rb_ret:+.2f}%)" if rb is not None else "Cash"
            n_str = f"{in_.get('code6','')} {in_.get('name','')}({in_.get('branch','')}, {rn_ret:+.2f}%)" if rn is not None else "Cash(0.00%)"
            print(f"  {ib.get('date', in_.get('date'))} adv={ib.get('adv_pct', in_.get('adv_pct')):.2f}% | Base: {b_str:<26s} -> New: {n_str:<26s} | delta={rn_ret - rb_ret:+.2f}%")

    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
