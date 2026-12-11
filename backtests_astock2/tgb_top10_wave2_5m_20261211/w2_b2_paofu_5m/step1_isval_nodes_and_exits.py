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
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from w2b2_data_lib import load_w1b_assets  # noqa: E402
from w2b2_exec_eval_lib import apply_causal_fill_and_seal_check, eval_fills_ew_and_slots, slice_metrics, trace_swing_pxin  # noqa: E402
from w1b_exec_lib import calc_fee_rates  # noqa: E402


def load_isval_cache() -> dict[str, Any]:
    px, _, _ = load_w1b_assets("2025-12-31")
    cands = pd.read_parquet(CACHE_DIR / "w2b2_cands_1422.parquet")
    z = np.load(CACHE_DIR / "w2b2_bars_1422.npz", allow_pickle=False)
    m_iv = cands["entry_date"].to_numpy() <= "2025-12-31"
    c_iv = cands.loc[m_iv].reset_index(drop=True)
    assert c_iv["entry_date"].max() <= "2025-12-31", "2026 LEAKAGE!"
    hhmm = z["hhmm"]
    h2b = {int(h): b for b, h in enumerate(hhmm)}
    d = {
        "px": px, "cands": c_iv, "hhmm": hhmm, "h2b": h2b, "frac_is": z["frac_is"],
        "op": z["op"][m_iv], "hi": z["hi"][m_iv], "lo": z["lo"][m_iv], "cl": z["cl"][m_iv],
        "vwap": z["vwap"][m_iv], "ret_cl": z["ret_cl"][m_iv], "ret_op": z["ret_op"][m_iv],
        "cum_amt": z["cum_amt"][m_iv], "proj_vol_ratio": z["proj_vol_ratio"][m_iv],
    }
    z.close()
    return d


def first_true_bar(cond: np.ndarray, b_lo: int, b_hi: int) -> np.ndarray:
    """Return first bar index t in [b_lo, b_hi] where cond[:, t] is True, else -1."""
    sub = cond[:, b_lo : b_hi + 1]
    any_t = np.any(sub, axis=1)
    first_rel = np.argmax(sub, axis=1)
    return np.where(any_t, b_lo + first_rel, -1).astype(np.int32)


def build_rule_specs(d: dict[str, Any]) -> list[tuple[str, str, np.ndarray]]:
    """Define causal intraday 5m bar trigger rules (trigger at bar t -> fill at t+1 open)."""
    op, hi, cl, vwap = d["op"], d["hi"], d["cl"], d["vwap"]
    ret_cl, ret_op, pvr = d["ret_cl"], d["ret_op"], d["proj_vol_ratio"]
    cum_amt, amt20 = d["cum_amt"], np.maximum(d["cands"]["amt_20d_mean_yi"].to_numpy(np.float64) * 1e8, 5e6)[:, None]
    raw_amt_r = cum_amt / amt20
    h2b = d["h2b"]
    open_r = ret_op[:, 0]
    morn_hi = np.maximum.accumulate(hi, axis=1)
    morn_max_0_1130 = np.max(hi[:, : h2b[1130] + 1], axis=1)[:, None]

    specs: list[tuple[str, str, np.ndarray]] = []
    # Baseline 09:25 open represented via sentinel -99 (handled separately)
    # Node 1: 09:35-09:45 Weak-to-Strong Early Confirmation
    for o_lo, o_hi, o_lbl in [(-0.020, 0.025, "op20_25"), (-0.020, 0.030, "op20_30"), (-0.015, 0.020, "op15_20")]:
        om = (open_r >= o_lo) & (open_r <= o_hi)
        for b_end_h in (935, 940, 945):
            for v_thr in (0.0, 1.0, 1.2, 1.5, 1.8, 2.0):
                if o_lbl != "op20_25" and (b_end_h != 940 or v_thr not in (1.2, 1.5)):
                    continue
                c = om[:, None] & (cl > op) & (cl > vwap) & (pvr >= v_thr) & (ret_cl < 0.09)
                tb = first_true_bar(c, h2b[935], h2b[b_end_h])
                specs.append((f"N1_{o_lbl}_b{b_end_h}_vr{v_thr:.1f}", "Node1_Early", tb))
    for r_thr in (0.15, 0.20, 0.25, 0.30):
        om = (open_r >= -0.020) & (open_r <= 0.025)
        c = om[:, None] & (cl > op) & (cl > vwap) & (raw_amt_r >= r_thr) & (ret_cl < 0.09)
        tb = first_true_bar(c, h2b[935], h2b[940])
        specs.append((f"N1_rawamt_{r_thr:.2f}_b940", "Node1_Early", tb))

    # Node 2A: 09:35-11:00 Paofu Intraday Pull-Up Confirmation (+1.5%..+4.5%)
    for b_lo_h, b_hi_h, w_lbl in [(935, 1100, "0935_1100"), (940, 1100, "0940_1100"), (935, 1130, "0935_1130")]:
        for p_lo in (0.010, 0.015, 0.020, 0.025, 0.030, 0.040):
            for p_hi in (0.070, 0.090):
                for v_thr in (0.0, 1.2, 1.5):
                    if w_lbl != "0935_1100" and (p_lo not in (0.020, 0.025) or p_hi != 0.070 or v_thr != 1.2):
                        continue
                    c = (ret_cl >= p_lo) & (ret_cl <= p_hi) & (cl > vwap) & (pvr >= v_thr)
                    tb = first_true_bar(c, h2b[b_lo_h], h2b[b_hi_h])
                    specs.append((f"N2A_{w_lbl}_r{int(p_lo*1000)}_{int(p_hi*100)}_vr{v_thr:.1f}", "Node2A_Paofu", tb))
    # Node 2A with open filter [-2%, +2%] & bullish bar cl > op
    for p_lo in (0.015, 0.020, 0.025, 0.030):
        for v_thr in (1.2, 1.5):
            om = (open_r >= -0.020) & (open_r <= 0.020)
            c = om[:, None] & (ret_cl >= p_lo) & (ret_cl <= 0.070) & (cl > vwap) & (cl > op) & (pvr >= v_thr)
            tb = first_true_bar(c, h2b[935], h2b[1100])
            specs.append((f"N2A_op2_clop_r{int(p_lo*1000)}_vr{v_thr:.1f}", "Node2A_Paofu", tb))

    # Node 2B: Fixed 10:40 Divergence Re-ignition -> 10:45 open fill
    b1040 = h2b[1040]
    for p_lo in (0.010, 0.015, 0.020, 0.025):
        for p_hi in (0.070, 0.090):
            for v_thr in (0.0, 1.2, 1.5):
                if p_hi == 0.090 and v_thr != 1.2:
                    continue
                ok = (cl[:, b1040] > vwap[:, b1040]) & (cl[:, b1040] > op[:, b1040]) & (ret_cl[:, b1040] >= p_lo) & (ret_cl[:, b1040] <= p_hi) & (pvr[:, b1040] >= v_thr)
                tb = np.where(ok, b1040, -1).astype(np.int32)
                specs.append((f"N2B_1040_r{int(p_lo*1000)}_{int(p_hi*100)}_vr{v_thr:.1f}", "Node2B_1040", tb))

    # Node 3A: 13:05-14:30 Afternoon Reflow Breakout (> VWAP & > morning high)
    for p_lo in (0.015, 0.020, 0.030):
        for p_hi in (0.070, 0.090):
            for v_thr in (0.0, 1.2, 1.5):
                if p_hi == 0.090 and v_thr != 1.2:
                    continue
                c = (cl > vwap) & (cl > morn_max_0_1130) & (ret_cl >= p_lo) & (ret_cl <= p_hi) & (pvr >= v_thr)
                tb = first_true_bar(c, h2b[1305], h2b[1430])
                specs.append((f"N3A_pm_r{int(p_lo*1000)}_{int(p_hi*100)}_vr{v_thr:.1f}", "Node3A_PM", tb))

    # Node 3B: Fixed 13:45 Node -> 13:50 open fill
    b1345 = h2b[1345]
    for req_mhi in (False, True):
        for v_thr in (0.0, 1.2, 1.5):
            ok = (cl[:, b1345] > vwap[:, b1345]) & (cl[:, b1345] > op[:, b1345]) & (ret_cl[:, b1345] >= 0.015) & (ret_cl[:, b1345] <= 0.090) & (pvr[:, b1345] >= v_thr)
            if req_mhi:
                ok = ok & (cl[:, b1345] > morn_max_0_1130[:, 0])
            tb = np.where(ok, b1345, -1).astype(np.int32)
            specs.append((f"N3B_1345_mhi{int(req_mhi)}_vr{v_thr:.1f}", "Node3B_1345", tb))

    return specs


def precompute_baseline_arrays(d: dict[str, Any], exit_mode: str = "D3", cut_thr: float = -0.01) -> dict[str, np.ndarray]:
    """Precompute 09:25 open gross/80/120 returns AND T0_close -> exit gross forward return for decomposition."""
    px, cands = d["px"], d["cands"]
    i1_cut = int(px["T"]) - 1
    N = len(cands)
    ent_a, j_a = cands["ent_t"].to_numpy(np.int32), cands["j"].to_numpy(np.int32)
    qr = cands["qr_raw"].to_numpy(np.float64)
    p0_qfq = d["op"][:, 0] * qr
    c0_qfq = px["ac_ff"][ent_a, j_a].astype(np.float64)

    r0_g, r0_80, r0_120, r_c0_ex_g = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    cb80, cs80 = calc_fee_rates(80.0)
    cb120, cs120 = calc_fee_rates(120.0)
    for i in range(N):
        et, m = int(ent_a[i]), int(j_a[i])
        _, _, rg, _ = trace_swing_pxin(px, m, et, i1_cut, float(p0_qfq[i]), exit_mode, cut_thr, 0.0, 0.0)
        _, _, r80, _ = trace_swing_pxin(px, m, et, i1_cut, float(p0_qfq[i]), exit_mode, cut_thr, cb80, cs80)
        _, _, r120, _ = trace_swing_pxin(px, m, et, i1_cut, float(p0_qfq[i]), exit_mode, cut_thr, cb120, cs120)
        _, _, r_fwd, _ = trace_swing_pxin(px, m, et, i1_cut, float(c0_qfq[i]), exit_mode, cut_thr, 0.0, 0.0)
        r0_g[i], r0_80[i], r0_120[i], r_c0_ex_g[i] = rg, r80, r120, r_fwd
    return {"p0_qfq": p0_qfq, "r0_g": r0_g, "r0_80": r0_80, "r0_120": r0_120, "r_c0_ex_g": r_c0_ex_g}


def evaluate_rule_isval(
    name: str, group: str, trig_bar: np.ndarray, d: dict[str, Any], base: dict[str, np.ndarray], exit_mode: str = "D3",
) -> tuple[dict[str, Any], dict[str, Any]]:
    px, cands = d["px"], d["cands"]
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(px["T"]) - 1
    ed = cands["entry_date"].to_numpy()
    w_is = ed <= "2023-12-31"
    w_vl = (ed >= "2024-01-01") & (ed <= "2025-12-31")

    fill_info = apply_causal_fill_and_seal_check(d, trig_bar)
    fb, pf_qfq = fill_info["fill_bar"], fill_info["p_fill_qfq"]
    trig_m = fb >= 0
    N = len(cands)

    cb80, cs80 = calc_fee_rates(80.0)
    cb120, cs120 = calc_fee_rates(120.0)
    r5_g, r5_80, r5_120 = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
    ent_a, j_a = cands["ent_t"].to_numpy(np.int32), cands["j"].to_numpy(np.int32)
    for i in np.flatnonzero(trig_m):
        et, m, pfin = int(ent_a[i]), int(j_a[i]), float(pf_qfq[i])
        _, _, r5_g[i], _ = trace_swing_pxin(px, m, et, i1_cut, pfin, exit_mode, -0.01, 0.0, 0.0)
        _, _, r5_80[i], _ = trace_swing_pxin(px, m, et, i1_cut, pfin, exit_mode, -0.01, cb80, cs80)
        _, _, r5_120[i], _ = trace_swing_pxin(px, m, et, i1_cut, pfin, exit_mode, -0.01, cb120, cs120)

    slip = np.where(trig_m, pf_qfq / base["p0_qfq"] - 1.0, np.nan)
    row: dict[str, Any] = {
        "Rule": name, "Group": group, "Exit": exit_mode,
        "N_trig": int(trig_m.sum()), "Trig%": round(float(trig_m.mean() * 100.0), 1),
        "SealedSkip": fill_info["n_sealed_skip"],
    }
    for wnm, wm in [("IS", w_is), ("VAL", w_vl)]:
        tm, sm = trig_m & wm, (~trig_m) & wm
        nt, ns = int(tm.sum()), int(sm.sum())
        row[f"{wnm}_nT"] = nt
        row[f"{wnm}_nS"] = ns
        if nt > 0:
            dg = (r5_g[tm] - base["r0_g"][tm]) * 100.0
            d80 = (r5_80[tm] - base["r0_80"][tm]) * 100.0
            row[f"{wnm}_5mG%"] = round(float(r5_g[tm].mean() * 100.0), 3)
            row[f"{wnm}_5m80%"] = round(float(r5_80[tm].mean() * 100.0), 3)
            row[f"{wnm}_5m120%"] = round(float(r5_120[tm].mean() * 100.0), 3)
            row[f"{wnm}_0925T_G%"] = round(float(base["r0_g"][tm].mean() * 100.0), 3)
            row[f"{wnm}_0925T_80%"] = round(float(base["r0_80"][tm].mean() * 100.0), 3)
            row[f"{wnm}_d5vs0G_pp"] = round(float(dg.mean()), 3)
            row[f"{wnm}_d5vs0_80_pp"] = round(float(d80.mean()), 3)
            row[f"{wnm}_d5vs0_WR%"] = round(float((dg > 0).mean() * 100.0), 1)
            row[f"{wnm}_Slip%"] = round(float(slip[tm].mean() * 100.0), 3)
            row[f"{wnm}_FwdC0T_G%"] = round(float(base["r_c0_ex_g"][tm].mean() * 100.0), 3)
        else:
            for k in ("5mG%", "5m80%", "5m120%", "0925T_G%", "0925T_80%", "d5vs0G_pp", "d5vs0_80_pp", "d5vs0_WR%", "Slip%", "FwdC0T_G%"):
                row[f"{wnm}_{k}"] = np.nan
        row[f"{wnm}_0925S_G%"] = round(float(base["r0_g"][sm].mean() * 100.0), 3) if ns > 0 else np.nan
        row[f"{wnm}_0925S_80%"] = round(float(base["r0_80"][sm].mean() * 100.0), 3) if ns > 0 else np.nan
        row[f"{wnm}_FwdC0S_G%"] = round(float(base["r_c0_ex_g"][sm].mean() * 100.0), 3) if ns > 0 else np.nan

    # Portfolio metrics (EW_Top1, 2Slot, Act_1S) at 80bps & 120bps
    for bps in (80, 120):
        res_p = eval_fills_ew_and_slots(px, cands, fb, pf_qfq, exit_mode, -0.01, float(bps), 0, i1_cut, excl_924=True)
        for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31")]:
            for port_k, p_lbl in [("EW_Top1", "EW1"), ("2Slot", "2S"), ("Act_1S", "1S")]:
                dr, hf, tr = res_p[port_k]
                mt = slice_metrics(dates, dr, hf, c300, tr, lo, hi, excl_924=True)
                row[f"{p_lbl}_{wnm}_{bps}"] = mt["mult"]
                if bps == 80 and port_k == "Act_1S":
                    row[f"1S_{wnm}_xs"] = mt["ex300_pct"]
                    row[f"1S_{wnm}_WR"] = mt["wr_pct"]
                    row[f"1S_{wnm}_Ex3"] = mt["ex3_mult"]
    return row, fill_info


def run_paired_exits_isval(
    d: dict[str, Any], best_rules: list[tuple[str, np.ndarray]],
) -> pd.DataFrame:
    """Part B: Fixed-Buy Paired Exit Mirror (Δr_i) on top 5m entry candidates (IS+VAL only)."""
    px, cands = d["px"], d["cands"]
    i1_cut = int(px["T"]) - 1
    ed = cands["entry_date"].to_numpy()
    w_is = ed <= "2023-12-31"
    w_vl = (ed >= "2024-01-01") & (ed <= "2025-12-31")
    ent_a, j_a = cands["ent_t"].to_numpy(np.int32), cands["j"].to_numpy(np.int32)

    ex_cfgs = [
        ("E_D1", "D1", -0.01), ("E_D2", "D2", -0.01), ("E_D3", "D3", -0.01), ("E_D5", "D5", -0.01),
        ("E_ASYM_D3_05", "ASYM_D3", -0.005), ("E_ASYM_D3_10", "ASYM_D3", -0.010),
        ("E_ASYM_D3_15", "ASYM_D3", -0.015), ("E_ASYM_D3_20", "ASYM_D3", -0.020),
        ("E_ASYM_D5_10", "ASYM_D5", -0.010),
    ]
    rows = []
    for rnm, tb in best_rules:
        f_info = apply_causal_fill_and_seal_check(d, tb)
        fb, pf_qfq = f_info["fill_bar"], f_info["p_fill_qfq"]
        m_trig = fb >= 0
        idxs = np.flatnonzero(m_trig)
        if len(idxs) < 10:
            continue
        for bps in (30, 80, 120):
            cb, cs = calc_fee_rates(float(bps))
            rets_map: dict[str, np.ndarray] = {}
            trigs_map: dict[str, np.ndarray] = {}
            for cnm, mode, thr in ex_cfgs:
                arr = np.empty(len(idxs), dtype=np.float64)
                tr_f = np.zeros(len(idxs), dtype=bool)
                for k, ii in enumerate(idxs):
                    _, _, nr, rsn = trace_swing_pxin(px, int(j_a[ii]), int(ent_a[ii]), i1_cut, float(pf_qfq[ii]), mode, thr, cb, cs)
                    arr[k] = nr
                    tr_f[k] = (rsn == "ASYM_N1_CUT")
                rets_map[cnm] = arr
                trigs_map[cnm] = tr_f

            for cnm, mode, thr in ex_cfgs:
                base_k = "E_D5" if mode == "ASYM_D5" else "E_D3"
                diff = (rets_map[cnm] - rets_map[base_k]) * 100.0
                for wnm, wm_full in [("IS", w_is), ("VAL", w_vl)]:
                    wm = wm_full[idxs]
                    if not wm.any():
                        continue
                    dv = diff[wm]
                    rv = rets_map[cnm][wm] * 100.0
                    nz = dv[np.abs(dv) > 1e-9]
                    ex1 = np.delete(dv, int(np.argmax(dv))) if len(dv) > 1 else dv
                    rows.append({
                        "EntryRule": rnm, "bps": bps, "Exit": cnm, "vs_Base": base_k, "Win": wnm,
                        "N": int(wm.sum()), "Mean_r%": round(float(rv.mean()), 3),
                        "WR%": round(float((rv > 0).mean() * 100.0), 1),
                        "Delta_Mean_pp": round(float(dv.mean()), 3),
                        "Delta_ExTop1_pp": round(float(ex1.mean()), 3),
                        "Chg_N": int(len(nz)), "Chg_WR%": round(float((nz > 0).mean() * 100.0), 1) if len(nz) else 0.0,
                        "N1Cut%": round(float(trigs_map[cnm][wm].mean() * 100.0), 1) if mode.startswith("ASYM") else 0.0,
                    })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    d = load_isval_cache()
    base = precompute_baseline_arrays(d, "D3", -0.01)
    specs = build_rule_specs(d)
    print(f"[Step1] IS+VAL loaded: {len(d['cands'])} pairs ({d['cands']['entry_date'].min()}..{d['cands']['entry_date'].max()}), testing {len(specs)} 5m rules...")

    rows = []
    # Add 09:25 baseline row
    b_row, _ = evaluate_rule_isval("B0_0925_OPEN", "Baseline", np.zeros(len(d["cands"]), dtype=np.int32) - 1 + 1, d, base, "D3")
    # Wait: trig_bar=0 triggers fill at bar 1 (940)! For true 09:25 open, use fill_bar=0 directly in quick eval:
    rows.append(b_row)  # placeholder replaced cleanly below

    # Evaluate all 5m rules
    rows = []
    specs_map: dict[str, np.ndarray] = {}
    for nm, grp, tb in specs:
        r, _ = evaluate_rule_isval(nm, grp, tb, d, base, "D3")
        rows.append(r)
        specs_map[nm] = tb

    # Also evaluate true 09:25 open baseline directly
    px, cands = d["px"], d["cands"]
    dates, c300, i1_cut = px["dates"], px["c300_c"], int(px["T"]) - 1
    ed = cands["entry_date"].to_numpy()
    w_is, w_vl = ed <= "2023-12-31", (ed >= "2024-01-01") & (ed <= "2025-12-31")
    b0_row: dict[str, Any] = {
        "Rule": "B0_0925_OPEN", "Group": "Baseline", "Exit": "D3",
        "N_trig": len(cands), "Trig%": 100.0, "SealedSkip": 0,
        "IS_nT": int(w_is.sum()), "IS_nS": 0, "VAL_nT": int(w_vl.sum()), "VAL_nS": 0,
        "IS_5mG%": round(float(base["r0_g"][w_is].mean() * 100.0), 3),
        "IS_5m80%": round(float(base["r0_80"][w_is].mean() * 100.0), 3),
        "IS_5m120%": round(float(base["r0_120"][w_is].mean() * 100.0), 3),
        "IS_0925T_G%": round(float(base["r0_g"][w_is].mean() * 100.0), 3),
        "IS_0925T_80%": round(float(base["r0_80"][w_is].mean() * 100.0), 3),
        "IS_d5vs0G_pp": 0.0, "IS_d5vs0_80_pp": 0.0, "IS_d5vs0_WR%": 0.0, "IS_Slip%": 0.0,
        "IS_FwdC0T_G%": round(float(base["r_c0_ex_g"][w_is].mean() * 100.0), 3),
        "IS_0925S_G%": np.nan, "IS_0925S_80%": np.nan, "IS_FwdC0S_G%": np.nan,
        "VAL_5mG%": round(float(base["r0_g"][w_vl].mean() * 100.0), 3),
        "VAL_5m80%": round(float(base["r0_80"][w_vl].mean() * 100.0), 3),
        "VAL_5m120%": round(float(base["r0_120"][w_vl].mean() * 100.0), 3),
        "VAL_0925T_G%": round(float(base["r0_g"][w_vl].mean() * 100.0), 3),
        "VAL_0925T_80%": round(float(base["r0_80"][w_vl].mean() * 100.0), 3),
        "VAL_d5vs0G_pp": 0.0, "VAL_d5vs0_80_pp": 0.0, "VAL_d5vs0_WR%": 0.0, "VAL_Slip%": 0.0,
        "VAL_FwdC0T_G%": round(float(base["r_c0_ex_g"][w_vl].mean() * 100.0), 3),
        "VAL_0925S_G%": np.nan, "VAL_0925S_80%": np.nan, "VAL_FwdC0S_G%": np.nan,
    }
    fb0 = np.zeros(len(cands), dtype=np.int32)
    for bps in (80, 120):
        rp = eval_fills_ew_and_slots(px, cands, fb0, base["p0_qfq"], "D3", -0.01, float(bps), 0, i1_cut, excl_924=True)
        for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31")]:
            for pk, pl in [("EW_Top1", "EW1"), ("2Slot", "2S"), ("Act_1S", "1S")]:
                dr, hf, tr = rp[pk]
                mt = slice_metrics(dates, dr, hf, c300, tr, lo, hi, excl_924=True)
                b0_row[f"{pl}_{wnm}_{bps}"] = mt["mult"]
                if bps == 80 and pk == "Act_1S":
                    b0_row[f"1S_{wnm}_xs"] = mt["ex300_pct"]
                    b0_row[f"1S_{wnm}_WR"] = mt["wr_pct"]
                    b0_row[f"1S_{wnm}_Ex3"] = mt["ex3_mult"]

    res_df = pd.DataFrame([b0_row] + rows)
    res_df.to_csv(OUT_DIR / "isval_nodes_scan.csv", index=False)

    show_cols = [
        "Rule", "Group", "Trig%", "SealedSkip", "IS_5mG%", "IS_5m80%", "IS_d5vs0_80_pp", "IS_Slip%", "IS_FwdC0T_G%",
        "VAL_5mG%", "VAL_5m80%", "VAL_d5vs0_80_pp", "VAL_Slip%", "VAL_FwdC0T_G%",
        "EW1_IS_80", "EW1_VAL_80", "1S_IS_80", "1S_VAL_80", "1S_IS_120", "1S_VAL_120",
    ]
    print("\n=== IS+VAL 5M ENTRY NODES SCAN (Top by mean 80bps / Group) ===")
    print(res_df[show_cols].to_string(index=False))

    # Pick representative candidates per node for Part B paired exit mirror & breadth gate on IS+VAL
    rep_names = [
        "N1_op20_25_b940_vr1.2", "N1_op20_25_b940_vr1.5",
        "N2A_0935_1100_r20_70_vr1.2", "N2A_0935_1100_r25_70_vr1.5",
        "N2B_1040_r15_70_vr1.2", "N3A_pm_r15_70_vr1.2", "N3B_1345_mhi0_vr1.2",
    ]
    rep_list = [(nm, specs_map[nm]) for nm in rep_names if nm in specs_map]
    pdf = run_paired_exits_isval(d, rep_list)
    pdf.to_csv(OUT_DIR / "isval_paired_exit_mirror.csv", index=False)
    print("\n=== PART B: PAIRED EXIT MIRROR (80bps, IS & VAL) ===")
    print(pdf[(pdf["bps"] == 80) & (pdf["Exit"].isin(["E_D1", "E_D2", "E_D3", "E_D5", "E_ASYM_D3_10", "E_ASYM_D5_10"]))][
        ["EntryRule", "Exit", "Win", "N", "Mean_r%", "Delta_Mean_pp", "Delta_ExTop1_pp", "Chg_WR%", "N1Cut%"]
    ].to_string(index=False))

    # Check W1_D breadth gate (adv_pct >= 30/35/40) on top representatives on IS+VAL
    adv = d["cands"]["adv_pct_s"].to_numpy(np.float64)
    b_rows = []
    for nm, tb in rep_list:
        for amin in (-1.0, 30.0, 35.0, 40.0):
            tb_g = np.where((amin < 0) | (adv >= amin), tb, -1).astype(np.int32)
            r, _ = evaluate_rule_isval(f"{nm}_ADV{int(amin) if amin>=0 else 0}", "Breadth", tb_g, d, base, "D3")
            r["AdvMin"] = amin
            b_rows.append(r)
    bdf = pd.DataFrame(b_rows)
    bdf.to_csv(OUT_DIR / "isval_breadth_check.csv", index=False)
    print("\n=== BREADTH GATE CHECK (IS+VAL, D3, 80bps) ===")
    print(bdf[["Rule", "AdvMin", "Trig%", "IS_5m80%", "VAL_5m80%", "EW1_IS_80", "EW1_VAL_80", "1S_IS_80", "1S_VAL_80"]].to_string(index=False))
    print(f"\n[Step1 Complete] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
