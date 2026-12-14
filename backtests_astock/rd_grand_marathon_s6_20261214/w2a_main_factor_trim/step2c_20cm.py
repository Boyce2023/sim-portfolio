#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2c_20cm.py — Active S4.5/S5.0 LOO atomic factor ablation for 20cm L4/L2/L1 + merge CSV."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parents[2]
W2B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
BW = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"
U31 = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
for _p in (CUR, W2B, BW, U31):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _step2_helper as sh  # noqa: E402
import _w2b_lib as w2b  # noqa: E402
import _u31_sim_lib as sl_u  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402
import _buwen_scorer as bs  # noqa: E402
import step1_factor_and_exit_ablation as s2b1  # noqa: E402

SD_L4, THR_L4 = 6.324420882616706, 76.0
SD_L2 = 5.979453827899261


def _ev20(leg: str, factor: str, role: str, df: pd.DataFrame, sc: np.ndarray, km: np.ndarray, pack: dict, b_pk: pd.DataFrame | None) -> tuple[dict, pd.DataFrame]:
    mask = km & (sc >= 70.0) & df["ret_use"].notna()
    sub = df.loc[mask]
    if sub.empty:
        cands = pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"])
    else:
        cands = pd.DataFrame({
            "dt": sub["dt"].astype(str).str[:10], "exit_dt": sub["ed_use"].astype(str).str[:10],
            "hhmm": 925, "c6": sub["c6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
            "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
            "score": sc[mask].astype(float), "tie_bps": sub["tie_bps"].fillna(0.0).astype(float),
            "buy_ao": sub["adj_open"].astype(float), "leg": leg,
        }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates(["dt", "c6"])
    cal = pack["all_dts"]
    r80 = sl_u.simulate_unified_slots(cands, cal, pack["adjc"], pack["csi300"], pack["csi1000"], n_slots=1, fee_bps=80.0, mode="fifo")
    r120 = sl_u.simulate_unified_slots(cands, cal, pack["adjc"], pack["csi300"], pack["csi1000"], n_slots=1, fee_bps=120.0, mode="fifo")
    cal_arr = np.array(cal, dtype="<U10")
    c300_px = np.array([pack["csi300"].get(d, np.nan) for d in cal], dtype=float)
    c300_arr = np.zeros(len(cal), dtype=float)
    for i in range(1, len(cal)):
        if np.isfinite(c300_px[i]) and np.isfinite(c300_px[i - 1]) and c300_px[i - 1] > 0:
            c300_arr[i] = c300_px[i] / c300_px[i - 1] - 1.0
    row = sh.eval_factor_variant(leg, factor, role, r80["picked_df"], np.asarray(r80["daily_rets"], float), cal_arr, c300_arr, b_pk, "dt", "c6", "net_ret", "exit_dt", np.asarray(r120["daily_rets"], float))
    return row, r80["picked_df"]


def main() -> None:
    t0 = time.time()
    pack = pickle.load(open(W2B / "_cache_w2b.pkl", "rb"))
    sfc_m = pd.read_parquet(SFC_PQ, columns=["date", "code6", "margin_elig"])
    sfc_m["date"], sfc_m["code6"] = sfc_m["date"].astype(str).str[:10], sfc_m["code6"].astype(str).str.zfill(6)
    rows = []

    # 1. L4 (active S4.5: F061 + margin_elig + sw2<4 + ice<3)
    l4 = pack["l4"].copy().reset_index(drop=True)
    l4["sd"], l4["c6s"] = l4["sig_date"].astype(str).str[:10], l4["c6"].astype(str).str.zfill(6)
    l4 = l4.merge(sfc_m, left_on=["sd", "c6s"], right_on=["date", "code6"], how="left")
    _, _, sz399107 = pdl_u.load_benchmarks("2026-12-03")
    f_l4 = pdl_u.compute_v11_factors_and_score(l4, sz399107)
    km_l4 = ((~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
             & l4["margin_elig"].fillna(False).to_numpy(bool)
             & (l4["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
             & (l4["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3))
    sr, yz = l4["prev_seal_ratio"].to_numpy(float), l4["mkt20_yz0925"].to_numpy(float)
    f05_new = np.where(sr < 0.10, 0.0, np.interp(sr, [0.10, 0.15], [-2.5, -5.0]))
    f08_new = np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0))
    d_s45 = ((f05_new - np.where(sr >= 0.10, -5.0, 0.0)) + (f08_new - np.where(yz >= 1.0, -5.0, 0.0))) / SD_L4 * 10.0
    p1, b1 = l4["old_p1_d"].fillna(0.0).to_numpy(float), l4["b1_pen"].fillna(0.0).to_numpy(float)
    sc4 = l4["old_score_uni"].to_numpy(float) + d_s45
    r4b, pk4b = _ev20("s_20cm_l4_v11", "00_BASE", "BASE", l4, sc4, km_l4, pack, None)
    rows.append(r4b)
    v11_base = f_l4["v11_score"].to_numpy(float) + (f05_new - np.where(sr >= 0.10, -5.0, 0.0)) + (f08_new - np.where(yz >= 1.0, -5.0, 0.0))
    for fc in [c for c in f_l4.columns if c.startswith("v11_F")]:
        drop_v = f05_new if fc == "v11_F05_seal_pen" else (f08_new if fc == "v11_F08_yizi20_pen" else f_l4[fc].to_numpy(float))
        sc_d = 70.0 + (v11_base - drop_v - THR_L4) / SD_L4 * 10.0 + p1 - b1
        rows.append(_ev20("s_20cm_l4_v11", f"DROP_{fc}", "ATOM", l4, sc_d, km_l4, pack, pk4b)[0])
    rows.append(_ev20("s_20cm_l4_v11", "DROP_P1_short", "ATOM", l4, sc4 - p1, km_l4, pack, pk4b)[0])
    rows.append(_ev20("s_20cm_l4_v11", "DROP_B1_250pen", "ATOM", l4, sc4 + b1, km_l4, pack, pk4b)[0])
    rows.append(_ev20("s_20cm_l4_v11", "DROP_C1K_OV_veto", "GATE", l4, sc4, km_l4 | (l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False)).to_numpy(bool), pack, pk4b)[0])

    # 2. L2 (active S4.5: Live C2)
    l2 = pack["l2"].copy().reset_index(drop=True)
    sc2_raw, sc2_0 = l2["score_l2_orig"].to_numpy(float), l2["old_score_uni"].to_numpy(float)
    hn, br, fs = l2["hn_chg_pct"].fillna(0).to_numpy(float), l2["brok_orgs90"].fillna(0).to_numpy(float), l2["fund_same_chg"].fillna(0).to_numpy(float)
    def _apply_c2(sc_v):
        return np.where((hn >= 10.0) | (br >= 2.0), np.where(sc_v >= 70.0, np.maximum(70.01, sc_v - 5.0), sc_v - 5.0), sc_v)
    km_l2 = fs < 8.0
    r2b, pk2b = _ev20("s_20cm_l2_inst", "00_BASE", "BASE", l2, _apply_c2(sc2_0), km_l2, pack, None)
    rows.append(r2b)
    for dk in ["A_bear", "A_bounce", "B_def", "B_kpl", "B_air", "C_micro", "C_chip", "C_open", "D_old", "D_core", "D_inst", "D_zsxq", "NO_TAPE"]:
        sc_d = sc2_0 + (bs.compute_buwen_scores(l2, drops={dk})["total"] - sc2_raw) / SD_L2 * 10.0
        rows.append(_ev20("s_20cm_l2_inst", f"DROP_{dk}", "ATOM", l2, _apply_c2(sc_d), km_l2, pack, pk2b)[0])
    for nm, dv in [("dP1_short", l2["old_d_p1"]), ("dP2_10to20", l2["old_d_p2"]), ("dP3a_fund4y", l2["d_p3a"])]:
        rows.append(_ev20("s_20cm_l2_inst", f"DROP_{nm}", "ATOM", l2, _apply_c2(sc2_0 - dv.fillna(0).to_numpy(float)), km_l2, pack, pk2b)[0])

    # 3. L1 (active S4.5: sw2<4)
    l1 = pack["l1"].copy().reset_index(drop=True)
    km_l1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool) & (l1["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
    r1b, pk1b = _ev20("s_20cm_l1_lowopen", "00_BASE", "BASE", l1, l1["old_score_uni"].to_numpy(float), km_l1, pack, None)
    rows.append(r1b)
    for tag in ["yz20", "A_op", "A_sr", "A_zt60", "B_d10st", "B_d10op", "B_pcnt", "B_pr1", "B_rk5", "B_op", "B_amt", "KPL_sol", "KPL_mon", "KPL_flk", "KPL_spb", "A2_ALL", "dP1_short", "dP2_siph"]:
        rows.append(_ev20("s_20cm_l1_lowopen", f"DROP_{tag}", "ATOM", l1, s2b1._l1_rescore(l1, tag), km_l1, pack, pk1b)[0])

    pd.DataFrame(rows).to_csv(CUR / "_part_20cm.csv", index=False)
    print(f"[Step2c 20cm DONE in {time.time()-t0:.1f}s] rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
