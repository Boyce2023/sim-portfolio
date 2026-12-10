#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""h6_s43_integration.py — Test H6a mainline height gates/ranks inside exact S4.3 C2_LIVE_F8 single-slot sim + C2 post-filter stats."""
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
for p in (OUT_DIR, SIM / "scripts", C_DIR, YF_DIR, ATT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402
import h5_mkt_turnover_regime_s43 as h5  # noqa: E402


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}
    d30 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), 8.0)
    d80 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), 8.0)

    h6 = pd.read_parquet(OUT_DIR / "_cache_h6_features.parquet")
    h6_cols = ["strategy", "buy_date", "code6", "sw2_max_r20", "sw2_max_stk", "kpl_max_r20", "kpl_max_stk", "sec_max_r20", "sec_max_stk"]
    h6_m = h6[h6_cols].drop_duplicates(["strategy", "buy_date", "code6"])

    def _merge_h6(d: pd.DataFrame) -> pd.DataFrame:
        m = d.copy()
        m["buy_date"] = m["buy_date"].astype(str).str[:10]
        m["code6"] = m["code6"].astype(str).str.zfill(6)
        m = m.merge(h6_m, left_on=["sid", "buy_date", "code6"], right_on=["strategy", "buy_date", "code6"], how="left", suffixes=("", "_h6"))
        return m.drop(columns=["strategy_h6"], errors="ignore")

    d30, d80 = _merge_h6(d30), _merge_h6(d80)

    # First check post-C2 isolated stats on s_20cm_l2_inst & s_2to3
    print("=== Post-C2 Isolated H6a Check (2025-2026) ===", flush=True)
    d80_act = d80[(~d80["is_untrig"].fillna(False)) & (d80["buy_date"] >= "2025-02-13")].copy()
    for st, col, thr in [
        ("s_20cm_l2_inst", "kpl_max_stk", 5.0), ("s_20cm_l2_inst", "kpl_max_r20", 1.0),
        ("s_20cm_l1_lowopen", "sec_max_stk", 4.0), ("s_20cm_l1_lowopen", "sec_max_stk", 5.0),
        ("s_20cm_l1_lowopen", "sec_max_r20", 0.6), ("s_20cm_l4_v11", "sec_max_r20", 0.6),
        ("s_20cm_l4_v11", "sw2_max_stk", 4.0), ("s_3to4", "sec_max_stk", 4.0), ("s_high", "sw2_max_r20", 0.6),
    ]:
        g = d80_act[d80_act["sid"] == st]
        m1 = g[col].fillna(-9) >= thr
        g1, g0 = g[m1], g[~m1]
        print(f"  {st:18s} {col}>={thr:4.1f} | HIT({len(g1):3d})={g1.net_ret.mean()*100 if len(g1) else 0:+6.2f}% WR={(g1.net_ret>0).mean()*100 if len(g1) else 0:4.1f}% | NO({len(g0):3d})={g0.net_ret.mean()*100 if len(g0) else 0:+6.2f}% WR={(g0.net_ret>0).mean()*100 if len(g0) else 0:4.1f}%", flush=True)

    rk_fn = s2b.make_custom_rank_key(s4.S42_PRIO, "s4_default", None)

    def _apply(d: pd.DataFrame, scheme: str) -> pd.DataFrame:
        x = d.copy()
        sc = x["score"].astype(float).to_numpy(copy=True)
        st = x["sid"].astype(str).to_numpy()
        keep = np.ones(len(x), dtype=bool)
        if scheme == "V_high_sw2_r20_ge60":
            keep &= ~((st == "s_high") & (x["sw2_max_r20"].fillna(-9).to_numpy() < 0.60))
        elif scheme == "V_3to4_sec_stk_ge4":
            keep &= ~((st == "s_3to4") & (x["sec_max_stk"].fillna(0).to_numpy() >= 4))
        elif scheme == "V_L1_sec_stk_ge4":
            keep &= ~((st == "s_20cm_l1_lowopen") & (x["sec_max_stk"].fillna(0).to_numpy() >= 4))
        elif scheme == "V_L1_sec_stk_ge5":
            keep &= ~((st == "s_20cm_l1_lowopen") & (x["sec_max_stk"].fillna(0).to_numpy() >= 5))
        elif scheme == "R_L1_sec_stk_ge4":
            sc[(st == "s_20cm_l1_lowopen") & (x["sec_max_stk"].fillna(0).to_numpy() >= 4)] -= 5.0
        elif scheme == "R_L2_kpl_stk_ge5_add5":
            sc[(st == "s_20cm_l2_inst") & (x["kpl_max_stk"].fillna(0).to_numpy() >= 5)] += 5.0
        elif scheme == "R_L2_kpl_r20_ge100_add5":
            sc[(st == "s_20cm_l2_inst") & (x["kpl_max_r20"].fillna(-9).to_numpy() >= 1.0)] += 5.0
        elif scheme == "V_L4_sw2_stk_ge4":
            keep &= ~((st == "s_20cm_l4_v11") & (x["sw2_max_stk"].fillna(0).to_numpy() >= 4))
        elif scheme == "V_L4_sec_r20_ge60":
            keep &= ~((st == "s_20cm_l4_v11") & (x["sec_max_r20"].fillna(-9).to_numpy() >= 0.60))
        x["score"] = sc
        return x[keep].reset_index(drop=True)

    schemes = [
        "BASE_S43_LIVE", "V_high_sw2_r20_ge60", "V_3to4_sec_stk_ge4",
        "V_L1_sec_stk_ge4", "V_L1_sec_stk_ge5", "R_L1_sec_stk_ge4",
        "R_L2_kpl_stk_ge5_add5", "R_L2_kpl_r20_ge100_add5", "V_L4_sw2_stk_ge4", "V_L4_sec_r20_ge60",
    ]
    rows = []
    _, base_r80 = s2b.run_9strat_slot_sim(assets, d30, d80, rk_fn, "2025-02-13", "2026-12-03")
    bk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in base_r80["tdf"].itertuples(index=False)}
    for sch in schemes:
        x30, x80 = _apply(d30, sch), _apply(d80, sch)
        r30, r80 = s2b.run_9strat_slot_sim(assets, x30, x80, rk_fn, "2025-02-13", "2026-12-03")
        s25 = h5.summarize_80_30(r30, r80, "2025-02-13", "2025-12-31")
        s26a = h5.summarize_80_30(r30, r80, "2026-01-01", "2026-09-30")
        s26b = h5.summarize_80_30(r30, r80, "2026-10-15", "2026-12-03")
        s26 = h5.summarize_80_30(r30, r80, "2026-01-01", "2026-12-03")
        sf = h5.summarize_80_30(r30, r80, "2025-02-13", "2026-12-03")
        ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
        dr, ad = len(set(bk) - set(ck)), len(set(ck) - set(bk))
        rows.append({
            "scheme": sch, "chg_drop": dr, "chg_add": ad,
            "x80_25": s25["x80"], "x80_26a": s26a["x80"], "x80_26b": s26b["x80"],
            "x80_26": s26["x80"], "ex3_26": s26["ex3_80"], "mdd26": s26["mdd80"],
            "x80_2y": sf["x80"], "x30_2y": sf["x30"], "ex3_2y": sf["ex3_80"], "mdd_2y": sf["mdd80"], "cal_2y": sf["cal80"],
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "h6a_s43_merged_sim.csv", index=False)
    print(res_df.to_string(index=False), flush=True)
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
