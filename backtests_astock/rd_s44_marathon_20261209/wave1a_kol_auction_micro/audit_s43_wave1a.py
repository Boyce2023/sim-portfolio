#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_s43_wave1a.py — Exact S4.3 Live C2 single-slot verification of Wave 1A findings (2025-01-02..2026-12-03 & 5Y)."""
from __future__ import annotations
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent.parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
ICE_PQ = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209/mkt_ice_daily_pit.parquet"
for p in (SIM / "scripts", C_DIR, YF_DIR, ATT_DIR, OUT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


def summarize_period(res30: dict, res80: dict, lo: str, hi: str) -> dict:
    cal = res80["cal"]
    m = (cal >= lo) & (cal <= hi)
    d30, d80, c3 = res30["dr"][m], res80["dr"][m], res80["c300"][m]
    n30, n80, c3x = float(np.prod(1.0 + d30)), float(np.prod(1.0 + d80)), float(np.prod(1.0 + c3))
    nav80 = np.cumprod(1.0 + d80)
    pk80 = np.maximum.accumulate(np.concatenate([[1.0], nav80]))[1:]
    mdd80 = float(np.min(nav80 / pk80 - 1.0) * 100.0) if len(nav80) else 0.0
    t80 = res80["tdf"]
    ts = t80[(t80["buy_date"] >= lo) & (t80["buy_date"] <= hi)] if not t80.empty else t80
    r80 = ts["net_ret"].to_numpy(float) if not ts.empty else np.array([])
    ex3_80 = float(np.prod(1.0 + np.sort(r80)[:-3])) if len(r80) > 3 else n80
    yrs = max(len(d80) / 242.0, 0.25)
    cagr80 = (n80 ** (1.0 / yrs) - 1.0) * 100.0
    cal80 = cagr80 / max(abs(mdd80), 1.0)
    return {
        "n": int(len(r80)), "x30": round(n30, 2), "x80": round(n80, 2),
        "ex3_80": round(ex3_80, 2), "ex300_80_x": round(n80 - c3x, 2),
        "mdd80": round(mdd80, 2), "cal80": round(cal80, 2),
        "wr80": round(float((r80 > 0).mean() * 100.0), 1) if len(r80) else 0.0,
    }


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    d30 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), 8.0)
    d80 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), 8.0)
    dm = pd.read_csv(OUT_DIR / "h2a_daily_dt_regime_5y.csv")
    ice = pd.read_parquet(ICE_PQ)[["date", "mkt_ice_streak", "mkt_ice_3d_max"]].copy()
    ice["date"] = ice["date"].astype(str).str[:10]
    ice["t1_ice_stk"] = ice["mkt_ice_streak"].shift(1).fillna(0)
    ice["t1_ice_3d"] = ice["mkt_ice_3d_max"].shift(1).fillna(0)

    for df_x in (d30, d80):
        df_x["bd"] = df_x["buy_date"].astype(str).str[:10]
        m = df_x.merge(dm[["date", "t1_wave1_dt", "t1_wave2_dt", "t1_max_dt", "post3d_wave2"]], left_on="bd", right_on="date", how="left")
        m = m.merge(ice[["date", "t1_ice_stk", "t1_ice_3d"]], left_on="bd", right_on="date", how="left", suffixes=("", "_i"))
        for c in ("t1_wave1_dt", "t1_wave2_dt", "t1_max_dt", "post3d_wave2", "t1_ice_stk", "t1_ice_3d"):
            df_x[c] = m[c].values

    rank_fn = s2b.make_custom_rank_key(s4.S42_PRIO, "s4_default", None)
    cases = [
        ("BASE_S43_LIVE", lambda x: pd.Series(True, index=x.index)),
        ("Veto_20cmL1L2_Wave2DT", lambda x: ~(x["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l2_inst"]) & x["t1_wave2_dt"].fillna(False))),
        ("Veto_20cmAll3_Wave2DT", lambda x: ~(x["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11"]) & x["t1_wave2_dt"].fillna(False))),
        ("Veto_20cmL1_Wave2DT", lambda x: ~((x["sid"] == "s_20cm_l1_lowopen") & x["t1_wave2_dt"].fillna(False))),
        ("Anchor_VetoL4_Ice>=3", lambda x: ~((x["sid"] == "s_20cm_l4_v11") & (x["t1_ice_stk"].fillna(0) >= 3))),
        ("Anchor_Ice>=3 + Veto_L1L2_Wave2", lambda x: ~(((x["sid"] == "s_20cm_l4_v11") & (x["t1_ice_stk"].fillna(0) >= 3)) | (x["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l2_inst"]) & x["t1_wave2_dt"].fillna(False)))),
        ("Veto_20cmAll3_Post3dWave2", lambda x: ~(x["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11"]) & x["post3d_wave2"].fillna(False))),
    ]
    rows = []
    for nm, fn in cases:
        x30, x80 = d30[fn(d30)].reset_index(drop=True), d80[fn(d80)].reset_index(drop=True)
        r30, r80 = s2b.run_9strat_slot_sim(assets, x30, x80, rank_fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
        s25 = summarize_period(r30, r80, "2025-01-02", "2025-12-31")
        s26 = summarize_period(r30, r80, "2026-01-01", "2026-12-03")
        s26_q4 = summarize_period(r30, r80, "2026-10-15", "2026-12-03")
        sf = summarize_period(r30, r80, "2025-01-02", "2026-12-03")
        rows.append({
            "case": nm, "25_n": s25["n"], "25_x80": s25["x80"], "25_mdd": s25["mdd80"],
            "26_n": s26["n"], "26_x80": s26["x80"], "26_ex3": s26["ex3_80"], "26_wr": s26["wr80"],
            "q4_x80": s26_q4["x80"], "2Y_x30": sf["x30"], "2Y_x80": sf["x80"], "2Y_ex3": sf["ex3_80"], "2Y_mdd": sf["mdd80"], "2Y_cal": sf["cal80"],
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "h2a_s43_wave2_merged_sim.csv", index=False)
    print(res_df.to_string(index=False))
    print(f"[S43] Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
