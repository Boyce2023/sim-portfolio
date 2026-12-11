#!/opt/homebrew/bin/python3.13
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_c_swing_3_5d"
for _p in (str(L50_DIR), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402


def compute_exact_avm_pair(df: pd.DataFrame, px: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    amt_m, ht_m = px["amt_yi"], px["ht"]
    ti_arr = df["sig_ti"].to_numpy(np.int32)
    jj_arr = df["j"].to_numpy(np.int32)
    cur_v = np.full(len(df), np.nan, dtype=np.float64)
    prv_v = np.full(len(df), np.nan, dtype=np.float64)
    for jv in np.unique(jj_arr):
        m_j = jj_arr == jv
        tr_pos = np.flatnonzero(ht_m[:, int(jv)])
        if not len(tr_pos):
            continue
        am_s = amt_m[tr_pos, int(jv)].astype(np.float64)
        cs = np.concatenate(([0.0], np.cumsum(am_s)))
        idx = np.arange(len(am_s))
        lo = np.maximum(0, idx - 19)
        avm_s = am_s / np.maximum((cs[idx + 1] - cs[lo]) / (idx - lo + 1), 0.05)
        r_idx = np.flatnonzero(m_j)
        pos_k = np.searchsorted(tr_pos, ti_arr[r_idx])
        ok = (pos_k < len(tr_pos)) & (tr_pos[np.minimum(pos_k, len(tr_pos) - 1)] == ti_arr[r_idx])
        cur_v[r_idx[ok]] = avm_s[pos_k[ok]]
        ok_p = ok & (pos_k >= 1)
        prv_v[r_idx[ok_p]] = avm_s[pos_k[ok_p] - 1]
    return cur_v, prv_v


def main() -> None:
    t0 = time.time()
    cut25 = "2025-12-31"
    df_all = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    df25 = df_all[df_all["date"] <= cut25].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_all

    px25 = ref._get_px(cut25)
    bun25 = s4a.build_pit_bundle(df25, px25, cut25)
    base = s4a.apply_spec(df25, bun25, "L5_CORE_CLEAN")

    avm_c, avm_p = compute_exact_avm_pair(df25, px25)
    v1d = (base["br"] != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    sc_l51 = np.where((base["sc"] >= 95.0) & v1d, -1e9, base["sc"])

    # Anatomy of L5.1 SG branch in IS+VAL
    br = base["br"]
    gap = df25["t1_open_gap_pct"].fillna(99.0).to_numpy(np.float64)
    buy_ok = (df25["buyable_t1o"].fillna(0).to_numpy() == 1) & (gap >= -2.0) & (gap <= 4.5)
    r10 = df25["fwd_l41exit_10d_net30"].to_numpy(np.float64) * 100.0
    d_arr = df25["date"].astype(str).to_numpy()
    ex924 = ~((d_arr >= ref.CUTOFF_924_LO) & (d_arr <= ref.CUTOFF_924_HI))

    m_sg = (sc_l51 >= 95.0) & (br == "SG") & buy_ok & ex924 & np.isfinite(r10)
    cont_vol = np.isfinite(avm_p) & (avm_p >= 1.2) & (avm_c >= 1.5)
    gap_down = (gap >= -2.0) & (gap <= 0.5)
    gap_mid = (gap > 0.5) & (gap <= 3.0)
    gap_hi = (gap > 3.0) & (gap <= 4.5)

    print("=== L5.1 SG ANATOMY (IS 21-23 & VAL 24-25 ONLY) ===")
    for lbl, mm in [
        ("SG_All", m_sg),
        ("SG_ContVol (pavm>=1.2 & avm>=1.5)", m_sg & cont_vol),
        ("SG_NonContVol (avm<1.5)", m_sg & (~cont_vol)),
        ("SG_GapDown [-2.0, +0.5]", m_sg & gap_down),
        ("SG_GapMid (+0.5, +3.0]", m_sg & gap_mid),
        ("SG_GapHi (+3.0, +4.5]", m_sg & gap_hi),
        ("SG_ContVol_GapDown", m_sg & cont_vol & gap_down),
    ]:
        w_is = mm & (d_arr <= "2023-12-31")
        w_vl = mm & (d_arr >= "2024-01-01")
        s_is = f"IS n={int(w_is.sum()):3d} mean={r10[w_is].mean():+.2f}% wr={(r10[w_is]>0).mean()*100:.1f}%" if w_is.sum() else "IS n=0"
        s_vl = f"VAL n={int(w_vl.sum()):3d} mean={r10[w_vl].mean():+.2f}% wr={(r10[w_vl]>0).mean()*100:.1f}%" if w_vl.sum() else "VAL n=0"
        print(f"  {lbl:<35s} | {s_is:<34s} | {s_vl}")

    # Referee showdown on IS+VAL for L51 SG injections
    variants = [("L51_CORE_CLEAN", sc_l51, -2.0, 4.5)]
    # Test 1: SG +3.0 boost for cont_vol
    sc_cv3 = sc_l51.copy()
    sc_cv3[(sc_l51 >= 95.0) & (br == "SG") & cont_vol] += 3.0
    variants.append(("SG_ContVol_P3", sc_cv3, -2.0, 4.5))
    # Test 2: SG +3.0 boost for slight gap-down (at 09:25 filter/rerank: note gap<=0.5 rerank via sc_eval)
    sc_gd3 = sc_l51.copy()
    sc_gd3[(sc_l51 >= 95.0) & (br == "SG") & gap_down] += 3.0
    variants.append(("SG_GapDown_P3", sc_gd3, -2.0, 4.5))
    # Test 3: SG +3.0 for cont_vol AND +3.0 for gap_down
    sc_both = sc_l51.copy()
    sc_both[(sc_l51 >= 95.0) & (br == "SG") & cont_vol] += 3.0
    sc_both[(sc_l51 >= 95.0) & (br == "SG") & gap_down] += 3.0
    variants.append(("SG_ContVol_GapDown_P3", sc_both, -2.0, 4.5))
    # Test 4: SG tight gap [-2.0, +3.5] (clip >3.5%)
    sc_sg35 = np.where((br == "SG") & (gap > 3.5), -1e9, sc_l51)
    variants.append(("SG_GapCap35", sc_sg35, -2.0, 4.5))
    # Test 5: SG tight gap [-2.0, +0.5] ONLY (hard filter to slight gap down)
    sc_sg05 = np.where((br == "SG") & (gap > 0.5), -1e9, sc_l51)
    variants.append(("SG_GapDownOnly", sc_sg05, -2.0, 4.5))

    rows = []
    for nm, sc_v, slo, shi in variants:
        res = rext.evaluate_strategy_ext(
            df25, sc_v, base["hd"], sweet_lo=slo, sweet_hi=shi, thr=95.0,
            tier_vec=base["tr"], tie_vec=base["tie"], veto_mask=base["veto"],
            px=px25, end_date=cut25, return_vectors=False,
        )
        ew, s2, p5f = res["EW_Top1"], res["TwoSlot"]["30bps"], res["MC50_Perturb5"]["FULL"]
        rows.append({
            "Spec": nm, "nDays": ew["n_signal_days"],
            "EW_IS": ew["TRAIN_30"]["mult"], "EW_VAL": ew["VAL_30"]["mult"],
            "EW_25": ew["FULL_30"]["mult"], "EW_120": ew["FULL_120"]["mult"],
            "2S_25": s2["FULL"]["mult"], "P5_Med": p5f["Perturb5_Med"],
            "Act_1S": p5f["Actual_Start0"], "MDD_1S": p5f["Actual_Start0_MDD"],
        })
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "step2b_l51_sg_isval.csv", index=False)
    print(f"\n=== L5.1 SG INJECTION REFEREE (2021-2025 DEV ONLY, elapsed={time.time()-t0:.1f}s) ===")
    print(rdf.to_string(index=False))


if __name__ == "__main__":
    main()
