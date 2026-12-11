#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/tgb_top10_wave2_5m_20261211/w2_b2_paofu_5m")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from step1_isval_nodes_and_exits import (  # noqa: E402
    build_rule_specs,
    evaluate_rule_isval,
    first_true_bar,
    load_isval_cache,
    precompute_baseline_arrays,
    run_paired_exits_isval,
)
from w2b2_data_lib import build_w1b_top1_bars  # noqa: E402


def build_extra_dip_reclaim_rules(d: dict[str, Any]) -> list[tuple[str, str, np.ndarray]]:
    """Test early intraday reclaim / mild +0.5%..+1.0% triggers (low slippage) strictly on IS+VAL."""
    op, lo, cl, vwap = d["op"], d["lo"], d["cl"], d["vwap"]
    ret_cl, ret_op, pvr = d["ret_cl"], d["ret_op"], d["proj_vol_ratio"]
    h2b = d["h2b"]
    open_r = ret_op[:, 0]
    min_so_far = np.minimum.accumulate(lo, axis=1)
    dipped = min_so_far < op[:, 0:1] * 0.995  # dipped at least 0.5% below open intraday

    extras: list[tuple[str, str, np.ndarray]] = []
    # Mild reclaim / VWAP cross with low cap (+0.3%..+2.0%) so slippage is small
    for p_lo in (0.000, 0.005, 0.010):
        for p_hi in (0.025, 0.040):
            for v_thr in (0.0, 1.2, 1.5):
                c = (ret_cl >= p_lo) & (ret_cl <= p_hi) & (cl > vwap) & (cl > op) & (pvr >= v_thr)
                tb = first_true_bar(c, h2b[935], h2b[1100])
                extras.append((f"X_MILD_r{int(p_lo*1000)}_{int(p_hi*100)}_vr{v_thr:.1f}", "Extra_Mild", tb))

    # Dip below open then reclaim VWAP + positive bar (09:40-11:00)
    for v_thr in (0.0, 1.0, 1.2, 1.5):
        c = dipped & (cl > vwap) & (cl > op) & (ret_cl >= 0.0) & (ret_cl <= 0.04) & (pvr >= v_thr)
        tb = first_true_bar(c, h2b[940], h2b[1100])
        extras.append((f"X_DIP_RECLAIM_vr{v_thr:.1f}", "Extra_DipReclaim", tb))

    # Red/pullback VWAP bounce (-2%..+1% & cl > op & cl > vwap)
    for b_end in (945, 1030, 1100):
        c = ((open_r >= -0.02) & (open_r <= 0.015))[:, None] & (ret_cl >= -0.01) & (ret_cl <= 0.015) & (cl > op) & (cl > vwap) & (pvr >= 1.2)
        tb = first_true_bar(c, h2b[935], h2b[b_end])
        extras.append((f"X_LOWSLIP_b{b_end}_vr1.2", "Extra_LowSlip", tb))
    return extras


def main() -> None:
    t0 = time.time()
    d = load_isval_cache()
    specs = build_rule_specs(d)
    specs_map = {nm: tb for nm, _, tb in specs}

    # 1. Complete Part B Paired Exit Mirror across ALL 4 canonical nodes (fixed exact rule keys!)
    rep_names = [
        "N1_op20_25_b940_vr1.2",
        "N1_op20_25_b940_vr1.5",
        "N1_op15_20_b940_vr1.5",
        "N2A_0935_1100_r15_7_vr1.2",
        "N2A_0935_1100_r20_7_vr1.2",
        "N2A_0935_1100_r25_7_vr1.5",
        "N2A_op2_clop_r20_vr1.2",
        "N2B_1040_r15_7_vr1.2",
        "N2B_1040_r20_7_vr1.2",
        "N3A_pm_r15_7_vr1.2",
        "N3A_pm_r20_7_vr1.2",
        "N3B_1345_mhi0_vr1.2",
    ]
    rep_list = [(nm, specs_map[nm]) for nm in rep_names]
    pdf = run_paired_exits_isval(d, rep_list)
    pdf.to_csv(OUT_DIR / "isval_paired_exit_mirror.csv", index=False)

    print("=== PART B: PAIRED EXIT MIRROR ACROSS ALL 4 NODES (80bps, IS & VAL) ===")
    pv = pdf[(pdf["bps"] == 80) & (pdf["Exit"].isin(["E_D1", "E_D2", "E_D3", "E_D5", "E_ASYM_D3_10", "E_ASYM_D5_10"]))]
    print(pv[["EntryRule", "Exit", "Win", "N", "Mean_r%", "WR%", "Delta_Mean_pp", "Delta_ExTop1_pp", "Chg_WR%", "N1Cut%"]].to_string(index=False))

    # 2. Check E_D1 exit on ALL 108 rules + extra low-slippage dip-reclaim rules (IS+VAL)
    base_d1 = precompute_baseline_arrays(d, "D1", -0.01)
    base_d3 = precompute_baseline_arrays(d, "D3", -0.01)
    extras = build_extra_dip_reclaim_rules(d)

    d1_rows = []
    for nm, grp, tb in specs + extras:
        r, _ = evaluate_rule_isval(nm, grp, tb, d, base_d1, "D1")
        d1_rows.append(r)
    d1_df = pd.DataFrame(d1_rows)
    d1_df.to_csv(OUT_DIR / "isval_nodes_d1_scan.csv", index=False)

    print("\n=== BEST IS+VAL RULES WITH D1 EXIT (N_trig >= 50, sorted by min(IS_5m80%, VAL_5m80%)) ===")
    d1_filt = d1_df[d1_df["N_trig"] >= 50].copy()
    d1_filt["min_80"] = np.minimum(d1_filt["IS_5m80%"], d1_filt["VAL_5m80%"])
    cols = ["Rule", "Group", "N_trig", "Trig%", "IS_5m80%", "VAL_5m80%", "IS_d5vs0_80_pp", "VAL_d5vs0_80_pp", "IS_Slip%", "EW1_IS_80", "EW1_VAL_80", "1S_IS_80", "1S_VAL_80"]
    print(d1_filt.sort_values("min_80", ascending=False).head(15)[cols].to_string(index=False))

    # Also evaluate extra rules on D3
    ex_d3 = [evaluate_rule_isval(nm, grp, tb, d, base_d3, "D3")[0] for nm, grp, tb in extras]
    print("\n=== EXTRA LOW-SLIPPAGE / DIP-RECLAIM RULES (D3, 80bps) ===")
    print(pd.DataFrame(ex_d3)[cols].to_string(index=False))

    # 3. Breadth gate (W1_D: adv_pct >= 30/35/40) across ALL 4 nodes (D3 & D1)
    adv = d["cands"]["adv_pct_s"].to_numpy(np.float64)
    b_rows = []
    for nm, tb in rep_list:
        for amin in (-1.0, 30.0, 35.0, 40.0):
            tb_g = np.where((amin < 0) | (adv >= amin), tb, -1).astype(np.int32)
            r, _ = evaluate_rule_isval(f"{nm}_ADV{int(amin) if amin>=0 else 0}", "Breadth", tb_g, d, base_d3, "D3")
            r["AdvMin"] = amin
            b_rows.append(r)
    bdf = pd.DataFrame(b_rows)
    bdf.to_csv(OUT_DIR / "isval_breadth_check.csv", index=False)
    print("\n=== BREADTH GATE (adv_pct >= 35%) SUMMARY ACROSS 4 NODES (D3, 80bps) ===")
    print(bdf[bdf["AdvMin"].isin([-1.0, 35.0])][["Rule", "AdvMin", "Trig%", "IS_5m80%", "VAL_5m80%", "EW1_IS_80", "EW1_VAL_80", "1S_IS_80", "1S_VAL_80"]].to_string(index=False))
    print(f"\n[Step1b Complete] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
