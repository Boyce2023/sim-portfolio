#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_gate5_s6_forward_mirror.py — Gate 5 S6.0 12-seat forward mirror + _strip_luck_forward + D15."""
from __future__ import annotations

import gc, json, os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"
S5_CACHE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
W4D_DIR = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
ABN_PQ = OUT_DIR / "sfc_abn_spaces_2021_2026.parquet"

for _p in (
    OUT_DIR, W4D_DIR,
    SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic",
    SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _gate5_engine_helper import (  # noqa: E402
    compute_d15_window,
    run_s6_forward_mirror,
    strip_luck_vs_ref,
)

S42_PRIO = {
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
    "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
}
P421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}

CHASE_10 = {"s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_5ban"}
HIGH4_10 = {"s_4to5", "s_5ban"}
STRATS_20 = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
OFFENSE_10 = CHASE_10 | {"s_high"}


def _attach_sp10_ex(df: pd.DataFrame, abn_lu: dict[tuple[str, str], tuple[float, float]]) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    sp10_v, sp30_v = [], []
    for r in out.itertuples(index=False):
        sd = str(r.sig_date)[:10] if pd.notna(getattr(r, "sig_date", np.nan)) else ""
        parts = [p.strip().zfill(6) for p in str(r.code6).split("|") if p.strip()]
        s10 = [abn_lu[(sd, p)][0] for p in parts if (sd, p) in abn_lu]
        s30 = [abn_lu[(sd, p)][1] for p in parts if (sd, p) in abn_lu]
        sp10_v.append(min(s10) if s10 else 100.0)
        sp30_v.append(min(s30) if s30 else 200.0)
    out["sp10_ex"] = sp10_v
    out["sp30_ex"] = sp30_v
    return out


def _apply_veto(
    df: pd.DataFrame, t2_df: pd.DataFrame | None,
    sids_10: set[str], thr10: float | None,
    sids_20: set[str], thr20: float | None,
    veto_t2_thr: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    d = df.copy()
    m_drop = np.zeros(len(d), dtype=bool)
    if thr10 is not None and sids_10:
        m_drop |= d["sid"].isin(sids_10).to_numpy(bool) & (d["sp10_ex"].to_numpy(float) <= thr10)
    if thr20 is not None and sids_20:
        m_drop |= d["sid"].isin(sids_20).to_numpy(bool) & (d["sp10_ex"].to_numpy(float) <= thr20)
    t2_out = t2_df
    if veto_t2_thr is not None and t2_df is not None and not t2_df.empty:
        mt = t2_df["sp10_ex"].to_numpy(float) <= veto_t2_thr
        t2_out = t2_df[~mt].copy()
    return d[~m_drop].copy(), t2_out


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(S5_CACHE, "rb"))
    w4d = pickle.load(open(W4D_DIR / "w4d_s5_plus_cache.pkl", "rb"))
    cal_h, cal_l = s5["cal_h"], s5["cal_l"]
    prev_all, mkt_amt_t, hs300_map = s5["prev_all"], s5["mkt_amt_t"], s5["hs300_map"]
    v2_base, v3_base = s5["v2_p13"], s5["v3_clean"]
    v2_pa, v3_pa = w4d["v2_plus_a"].copy(), w4d["v3_plus_a"].copy()

    abn_raw = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, s5["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)

    # Collect all codes including s_fangong legs
    all_codes: set[str] = set(t2_abn["code6"].astype(str).str.zfill(6))
    for dfx in (v2_base, v3_base, v2_pa, v3_pa):
        for c6s in dfx["code6"].astype(str):
            for p in c6s.split("|"):
                if p.strip().isdigit():
                    all_codes.add(p.strip().zfill(6))
        if "legs_json" in dfx.columns:
            for lj in dfx["legs_json"].dropna():
                for lg in json.loads(lj):
                    all_codes.add(str(lg["code6"]).zfill(6))

    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")
    zd_df = pa.load_zdjk_records()
    zdjk_fn = pa.make_strict_zdjk_checker(zd_df)

    # Attach exact Gate 0 sp10_ex / sp30_ex
    abn_tbl = pq.read_table(ABN_PQ, columns=["date", "code6", "sp10", "sp30"], filters=[("code6", "in", sorted(all_codes))]).to_pandas()
    abn_lu = {(str(r.date)[:10], str(r.code6).zfill(6)): (float(r.sp10), float(r.sp30)) for r in abn_tbl.itertuples(index=False)}
    del abn_tbl
    gc.collect()

    v2_pa = _attach_sp10_ex(v2_pa, abn_lu)
    v3_pa = _attach_sp10_ex(v3_pa, abn_lu)
    t2_abn = _attach_sp10_ex(t2_abn, abn_lu)

    all_dts = sorted(set(cal_h) | set(cal_l))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), np.nan)) for d in all_dts}
    rk_h = rpe.make_regime_rank_fn(amt_t1_by_dt, S42_PRIO, P421, [], True)
    rk_l = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, [], True)

    # 1. Exact Parity Assertions vs w4d_arch_showdown_matrix.csv
    w4d_mat = pd.read_csv(W4D_DIR / "w4d_arch_showdown_matrix.csv").set_index("arch_id")
    print("=== STEP 4 PARITY CHECK ===")
    for aid, d2, d3, dt2, ym in [
        ("Arch0_S5_Base", v2_base, v3_base, None, "no_yield"),
        ("Arch1a_S5_T9a_L2M30", v2_pa, v3_pa, None, "no_yield"),
        ("Arch2b_T9a_Gold_pA_BestW4", v2_pa, v3_pa, t2_abn, "plan_A"),
    ]:
        for fb in (80.0, 120.0):
            r2 = run_s6_forward_mirror(d2, dt2, stk_map, rk_h, cal_h, prev_all, hs300_map, fb, 30.0, ym)
            r3 = run_s6_forward_mirror(d3, dt2, stk_map, rk_l, cal_l, prev_all, hs300_map, fb, 30.0, ym, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
            m2n = compute_d15_window(r2, "2021-11-16", "2024-12-31")["nav"]
            m3n = compute_d15_window(r3, "2025-02-13", cal_l[-1])["nav"]
            p3n = compute_d15_window(r3, "2026-01-01", cal_l[-1])["nav"]
            fi = int(fb)
            t_m2, t_m3, t_p3 = float(w4d_mat.loc[aid, f"M2_{fi}x"]), float(w4d_mat.loc[aid, f"M3_{fi}x"]), float(w4d_mat.loc[aid, f"P3_{fi}x"])
            print(f"  {aid:26s} {fi}bps: M2={m2n:.4f}(tgt={t_m2:.4f}) M3={m3n:.4f}(tgt={t_m3:.4f}) P3={p3n:.4f}(tgt={t_p3:.4f})", flush=True)
            assert abs(m2n - t_m2) / max(t_m2, 1.0) < 1e-4, f"Parity M2 fail {aid} {fi}: {m2n} vs {t_m2}"
            assert abs(m3n - t_m3) / max(t_m3, 1.0) < 1e-4, f"Parity M3 fail {aid} {fi}: {m3n} vs {t_m3}"
            assert abs(p3n - t_p3) / max(t_p3, 1.0) < 1e-4, f"Parity P3 fail {aid} {fi}: {p3n} vs {t_p3}"

    # 2. Define Baseline + All Gate 5 Variants
    specs = [
        ("00_Arch0_S5_Base", "S5.0纯单仓参照", v2_base, v3_base, None, "no_yield", False),
        ("00_S6_Baseline", "S6.0基准(Arch2b_T9a_Gold_pA)", v2_pa, v3_pa, t2_abn, "plan_A", True),
        # Main variants from prompt
        ("VarA_AllOffense_10_20", "全进攻10cm<=10%/20cm<=20%(含s_high,豁免s_abn12)", *_apply_veto(v2_pa, t2_abn, OFFENSE_10, 10.0, STRATS_20, 20.0)[:1], _apply_veto(v3_pa, t2_abn, OFFENSE_10, 10.0, STRATS_20, 20.0)[0], t2_abn, "plan_A", True),
        ("VarB_BoardChase_10_20", "仅连板追高10cm<=10%/20cm<=20%(豁免s_high/s_abn12)", _apply_veto(v2_pa, t2_abn, CHASE_10, 10.0, STRATS_20, 20.0)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 10.0, STRATS_20, 20.0)[0], t2_abn, "plan_A", True),
        ("VarC_High4p_10", "仅4板+(4to5/5ban)<=10%", _apply_veto(v2_pa, t2_abn, HIGH4_10, 10.0, set(), None)[0], _apply_veto(v3_pa, t2_abn, HIGH4_10, 10.0, set(), None)[0], t2_abn, "plan_A", True),
        # VarD plateaus (A: 6/12, 8/16, 12/24; B: 6/12, 8/16, 10/10, 12/12, 12/24, 15/24; C: 8, 12, 15)
        ("VarD_A_06_12", "全进攻阶梯6%/12%", _apply_veto(v2_pa, t2_abn, OFFENSE_10, 6.0, STRATS_20, 12.0)[0], _apply_veto(v3_pa, t2_abn, OFFENSE_10, 6.0, STRATS_20, 12.0)[0], t2_abn, "plan_A", False),
        ("VarD_A_08_16", "全进攻阶梯8%/16%", _apply_veto(v2_pa, t2_abn, OFFENSE_10, 8.0, STRATS_20, 16.0)[0], _apply_veto(v3_pa, t2_abn, OFFENSE_10, 8.0, STRATS_20, 16.0)[0], t2_abn, "plan_A", False),
        ("VarD_A_12_24", "全进攻阶梯12%/24%", _apply_veto(v2_pa, t2_abn, OFFENSE_10, 12.0, STRATS_20, 24.0)[0], _apply_veto(v3_pa, t2_abn, OFFENSE_10, 12.0, STRATS_20, 24.0)[0], t2_abn, "plan_A", False),
        ("VarD_B_06_12", "连板追高阶梯6%/12%", _apply_veto(v2_pa, t2_abn, CHASE_10, 6.0, STRATS_20, 12.0)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 6.0, STRATS_20, 12.0)[0], t2_abn, "plan_A", False),
        ("VarD_B_08_16", "连板追高阶梯8%/16%", _apply_veto(v2_pa, t2_abn, CHASE_10, 8.0, STRATS_20, 16.0)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 8.0, STRATS_20, 16.0)[0], t2_abn, "plan_A", True),
        ("VarD_B_10_10", "连板追高同值10%/10%", _apply_veto(v2_pa, t2_abn, CHASE_10, 10.0, STRATS_20, 10.0)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 10.0, STRATS_20, 10.0)[0], t2_abn, "plan_A", False),
        ("VarD_B_12_12", "连板追高同值12%/12%", _apply_veto(v2_pa, t2_abn, CHASE_10, 12.0, STRATS_20, 12.0)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 12.0, STRATS_20, 12.0)[0], t2_abn, "plan_A", True),
        ("VarD_B_12_24", "连板追高阶梯12%/24%", _apply_veto(v2_pa, t2_abn, CHASE_10, 12.0, STRATS_20, 24.0)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 12.0, STRATS_20, 24.0)[0], t2_abn, "plan_A", True),
        ("VarD_B_15_24", "连板追高阶梯15%/24%", _apply_veto(v2_pa, t2_abn, CHASE_10, 15.0, STRATS_20, 24.0)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 15.0, STRATS_20, 24.0)[0], t2_abn, "plan_A", False),
        ("VarD_C_08", "仅4板+(4to5/5ban)<=8%", _apply_veto(v2_pa, t2_abn, HIGH4_10, 8.0, set(), None)[0], _apply_veto(v3_pa, t2_abn, HIGH4_10, 8.0, set(), None)[0], t2_abn, "plan_A", True),
        ("VarD_C_12", "仅4板+(4to5/5ban)<=12%", _apply_veto(v2_pa, t2_abn, HIGH4_10, 12.0, set(), None)[0], _apply_veto(v3_pa, t2_abn, HIGH4_10, 12.0, set(), None)[0], t2_abn, "plan_A", False),
        ("VarD_C_15", "仅4板+(4to5/5ban)<=15%", _apply_veto(v2_pa, t2_abn, HIGH4_10, 15.0, set(), None)[0], _apply_veto(v3_pa, t2_abn, HIGH4_10, 15.0, set(), None)[0], t2_abn, "plan_A", False),
        # Isolation & Negative Control
        ("VarE_10cmOnly_BC08", "单边隔离:仅10cm追高<=8%", _apply_veto(v2_pa, t2_abn, CHASE_10, 8.0, set(), None)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 8.0, set(), None)[0], t2_abn, "plan_A", True),
        ("VarE_10cmOnly_BC10", "单边隔离:仅10cm追高<=10%", _apply_veto(v2_pa, t2_abn, CHASE_10, 10.0, set(), None)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 10.0, set(), None)[0], t2_abn, "plan_A", True),
        ("VarE_20cmOnly_12", "单边隔离:仅20cm<=12%", _apply_veto(v2_pa, t2_abn, set(), None, STRATS_20, 12.0)[0], _apply_veto(v3_pa, t2_abn, set(), None, STRATS_20, 12.0)[0], t2_abn, "plan_A", True),
        ("VarE_20cmOnly_20", "单边隔离:仅20cm<=20%", _apply_veto(v2_pa, t2_abn, set(), None, STRATS_20, 20.0)[0], _apply_veto(v3_pa, t2_abn, set(), None, STRATS_20, 20.0)[0], t2_abn, "plan_A", True),
        ("VarF_BadCtrl_KillAbn12", "反例对照:不豁免s_abn12(<=10%)", _apply_veto(v2_pa, t2_abn, CHASE_10, 10.0, STRATS_20, 20.0, 10.0)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 10.0, STRATS_20, 20.0, 10.0)[0], _apply_veto(v3_pa, t2_abn, CHASE_10, 10.0, STRATS_20, 20.0, 10.0)[1], "plan_A", False),
    ]

    # Precompute S6 Baseline 80 & 120 and S5 Base 80 & 120 for strip_luck_vs_ref
    cache_runs: dict[str, dict[int, tuple[dict, dict]]] = {}
    for aid, _, d2, d3, dt2, ym, _ in specs[:2]:
        cache_runs[aid] = {}
        for fb in (80, 120):
            r2 = run_s6_forward_mirror(d2, dt2, stk_map, rk_h, cal_h, prev_all, hs300_map, float(fb), 30.0, ym)
            r3 = run_s6_forward_mirror(d3, dt2, stk_map, rk_l, cal_l, prev_all, hs300_map, float(fb), 30.0, ym, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
            cache_runs[aid][fb] = (r2, r3)

    s6_r2_80, s6_r3_80 = cache_runs["00_S6_Baseline"][80]
    s6_r2_120, s6_r3_120 = cache_runs["00_S6_Baseline"][120]
    s5_r2_80, s5_r3_80 = cache_runs["00_Arch0_S5_Base"][80]
    s5_r2_120, s5_r3_120 = cache_runs["00_Arch0_S5_Base"][120]

    # Physical truncation <= 2024-12-31 check on VarB
    v2_b10 = _apply_veto(v2_pa, t2_abn, CHASE_10, 10.0, STRATS_20, 20.0)[0]
    r2_varb_cut = run_s6_forward_mirror(v2_b10[v2_b10["buy_date"] <= "2024-12-31"], t2_abn[t2_abn["buy_date"] <= "2024-12-31"], stk_map, rk_h, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")

    mat_rows, diff_rows = [], []
    hi_l = cal_l[-1]
    for aid, desc, d2, d3, dt2, ym, do_mc in specs:
        ta = time.time()
        runs = cache_runs.get(aid)
        if runs is None:
            runs = {}
            for fb in (80, 120):
                r2 = run_s6_forward_mirror(d2, dt2, stk_map, rk_h, cal_h, prev_all, hs300_map, float(fb), 30.0, ym)
                r3 = run_s6_forward_mirror(d3, dt2, stk_map, rk_l, cal_l, prev_all, hs300_map, float(fb), 30.0, ym, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
                runs[fb] = (r2, r3)

        r2_80, r3_80 = runs[80]
        r2_120, r3_120 = runs[120]
        if aid == "VarB_BoardChase_10_20":
            drift = abs(float(np.prod(1.0 + r2_varb_cut["dr"])) - float(np.prod(1.0 + r2_80["dr"])))
            assert drift < 1e-10, f"Gate 5 truncation drift: {drift}"
            print(f"  [Gate 5 Truncation <=2024-12-31 VarB] drift={drift:.2e}", flush=True)

        # Strip luck vs S6 Baseline (80 & 120) and vs S5 Base (80)
        st2_s6_80 = strip_luck_vs_ref(v2_pa, s6_r2_80["tdf"], d2, dt2, r2_80, stk_map, rk_h, cal_h, prev_all, hs300_map, 80.0, ym, ref_t2_df=t2_abn)
        st3_s6_80 = strip_luck_vs_ref(v3_pa, s6_r3_80["tdf"], d3, dt2, r3_80, stk_map, rk_l, cal_l, prev_all, hs300_map, 80.0, ym, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
        st2_s6_120 = strip_luck_vs_ref(v2_pa, s6_r2_120["tdf"], d2, dt2, r2_120, stk_map, rk_h, cal_h, prev_all, hs300_map, 120.0, ym, ref_t2_df=t2_abn)
        st3_s6_120 = strip_luck_vs_ref(v3_pa, s6_r3_120["tdf"], d3, dt2, r3_120, stk_map, rk_l, cal_l, prev_all, hs300_map, 120.0, ym, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
        st3_s5_80 = strip_luck_vs_ref(v3_base, s5_r3_80["tdf"], d3, dt2, r3_80, stk_map, rk_l, cal_l, prev_all, hs300_map, 80.0, ym, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

        # 200x MC shuffle at 150bps if flagged
        mc2_p10 = mc3_p10 = np.nan
        if do_mc:
            mc2 = [float(np.prod(1.0 + run_s6_forward_mirror(d2, dt2, stk_map, rk_h, cal_h, prev_all, hs300_map, 150.0, 30.0, ym, rand_seed=s)["dr"])) for s in range(200)]
            mc3 = [float(np.prod(1.0 + run_s6_forward_mirror(d3, dt2, stk_map, rk_l, cal_l, prev_all, hs300_map, 150.0, 30.0, ym, rand_seed=s, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)["dr"])) for s in range(200)]
            mc2_p10, mc3_p10 = round(float(np.percentile(mc2, 10)), 2), round(float(np.percentile(mc3, 10)), 2)

        # Window metrics
        wins_80 = {
            "M2": compute_d15_window(r2_80, "2021-11-16", "2024-12-31"),
            "M3": compute_d15_window(r3_80, "2025-02-13", hi_l),
            "P2_25": compute_d15_window(r3_80, "2025-02-13", "2025-12-31"),
            "P3_26": compute_d15_window(r3_80, "2026-01-01", hi_l),
            "P4_26H2": compute_d15_window(r3_80, "2026-07-01", hi_l),
        }
        wins_120 = {
            "M2": compute_d15_window(r2_120, "2021-11-16", "2024-12-31"),
            "M3": compute_d15_window(r3_120, "2025-02-13", hi_l),
            "P2_25": compute_d15_window(r3_120, "2025-02-13", "2025-12-31"),
            "P3_26": compute_d15_window(r3_120, "2026-01-01", hi_l),
            "P4_26H2": compute_d15_window(r3_120, "2026-07-01", hi_l),
        }
        # StripCasc across windows
        sc_m2_80 = compute_d15_window(st2_s6_80["res_casc"], "2021-11-16", "2024-12-31")["nav"]
        sc_m3_80 = compute_d15_window(st3_s6_80["res_casc"], "2025-02-13", hi_l)["nav"]
        sc_p3_80 = compute_d15_window(st3_s6_80["res_casc"], "2026-01-01", hi_l)["nav"]
        sc_p4_80 = compute_d15_window(st3_s6_80["res_casc"], "2026-07-01", hi_l)["nav"]
        sc_m2_120 = compute_d15_window(st2_s6_120["res_casc"], "2021-11-16", "2024-12-31")["nav"]
        sc_m3_120 = compute_d15_window(st3_s6_120["res_casc"], "2025-02-13", hi_l)["nav"]
        sc_s5_m3_80 = compute_d15_window(st3_s5_80["res_casc"], "2025-02-13", hi_l)["nav"]

        row: dict[str, Any] = {
            "variant": aid, "desc": desc,
            "M2_dropS6": st2_s6_80["drop_n"], "M2_swapS6": st2_s6_80["swap_n"], "M2_cascS6": st2_s6_80["casc_n"],
            "M3_dropS6": st3_s6_80["drop_n"], "M3_swapS6": st3_s6_80["swap_n"], "M3_cascS6": st3_s6_80["casc_n"],
            "M2_stC_80x": sc_m2_80, "M2_stC_120x": sc_m2_120,
            "M3_stC_80x": sc_m3_80, "M3_stC_120x": sc_m3_120, "M3_stC_vsS5_80x": sc_s5_m3_80,
            "P3_stC_80x": sc_p3_80, "P4_stC_80x": sc_p4_80,
            "M2_rand150_p10": mc2_p10, "M3_rand150_p10": mc3_p10,
        }
        for wk in ("M2", "M3", "P2_25", "P3_26", "P4_26H2"):
            w8, w12 = wins_80[wk], wins_120[wk]
            row.update({
                f"{wk}_n": w8["n"], f"{wk}_80x": w8["nav"], f"{wk}_120x": w12["nav"],
                f"{wk}_mdd80%": w8["mdd%"], f"{wk}_mdd120%": w12["mdd%"],
                f"{wk}_wr80%": w8["wr%"], f"{wk}_plr80": w8["plr"],
                f"{wk}_avg80%": w8["avg_ret%"], f"{wk}_dew80%": w8["dew_day%"], f"{wk}_bl7_80%": w8["bl7%"],
                f"{wk}_c300x": w8["c300_x"], f"{wk}_ex300_80pp": w8["ex300_pp"], f"{wk}_gex300_80x": w8["geo_ex300_x"],
                f"{wk}_ex300_120pp": w12["ex300_pp"], f"{wk}_gex300_120x": w12["geo_ex300_x"],
            })
        mat_rows.append(row)

        if aid in ("VarA_AllOffense_10_20", "VarB_BoardChase_10_20", "VarC_High4p_10", "VarD_B_08_16", "VarD_B_12_12", "VarE_10cmOnly_BC10", "VarE_20cmOnly_12", "VarE_20cmOnly_20"):
            for ep, lk in [("M2", st2_s6_80), ("M3", st3_s6_80)]:
                for k in lk["dr"]:
                    diff_rows.append({"variant": aid, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["b_keys"][k][0], "ret80%": round(lk["b_keys"][k][1] * 100.0, 2)})
                for kd, ks in [("SWAP", lk["swaps"]), ("CASCADE", lk["cascs"]), ("UNLOCK", lk["unlocks"])]:
                    for k in ks:
                        diff_rows.append({"variant": aid, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100.0, 2)})

        print(
            f"  [{aid:24s}] M2_80={row['M2_80x']:9.1f}x(stC={sc_m2_80:9.1f}x) M3_80={row['M3_80x']:9.1f}x(stC={sc_m3_80:9.1f}x,120={row['M3_120x']:8.1f}x,mdd={row['M3_mdd80%']:6.2f}%) P3={row['P3_26_80x']:6.1f}x P4={row['P4_26H2_80x']:5.2f}x ({time.time()-ta:.1f}s)",
            flush=True,
        )

    df_mat = pd.DataFrame(mat_rows)
    df_mat.to_csv(OUT_DIR / "gate5_s6_ablation_matrix.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(OUT_DIR / "gate5_s6_trade_diffs.csv", index=False)

    # 3. Secondary check: Pocket 2 (Sub4_Opt & V3 五核) impact of s_duli_20cm <= 20%
    from _w4d_eval_engine import eval_subaccount_dr
    legs = {
        "Y4a_1s": (_norm_tr(RD_V3 / "track1_y4a_y5/y4a/opt_trades.parquet"), 1),
        "M5b_1s": (_norm_tr(RD_V3 / "track2_abn_m5b/m5b/opt_trades.parquet"), 1),
        "C1_2s": (_norm_tr(RD_V3 / "track3_20cm_4b/c1_deepdip/opt_trades.parquet"), 2),
        "Duli20_2s": (_norm_tr(RD_V3 / "track3_20cm_4b/duli20cm/opt_trades.parquet"), 2),
        "Abn_1s": (abn_raw, 1),
        "Y5_2s": (_norm_tr(RD_V3 / "track1_y4a_y5/y5/opt_trades.parquet"), 2),
    }
    d20_df = legs["Duli20_2s"][0].copy()
    d20_df["sp10_ex"] = [abn_lu.get((str(r.sig_date)[:10], str(r.code6).zfill(6)), (100.0, 200.0))[0] for r in d20_df.itertuples(index=False)]
    legs_veto20 = {**legs, "Duli20_2s": (d20_df[d20_df["sp10_ex"] > 20.0].copy(), 2)}
    wts_sub4 = [("Y4a_1s", 0.30), ("M5b_1s", 0.25), ("C1_2s", 0.30), ("Duli20_2s", 0.15)]
    p2_rows = []
    for lbl, lg in [("Sub4_BASE", legs), ("Sub4_VetoDuli20<=20%", legs_veto20)]:
        dr2 = eval_subaccount_dr(lg, wts_sub4, cal_h, 80.0)
        dr3 = eval_subaccount_dr(lg, wts_sub4, cal_l, 80.0)
        dr3_120 = eval_subaccount_dr(lg, wts_sub4, cal_l, 120.0)
        p2_rows.append({"tag": lbl, "M2_80x": round(float(np.prod(1.0 + dr2)), 4), "M3_80x": round(float(np.prod(1.0 + dr3)), 4), "M3_120x": round(float(np.prod(1.0 + dr3_120)), 4)})
    pd.DataFrame(p2_rows).to_csv(OUT_DIR / "gate5_pocket2_duli20_check.csv", index=False)
    print("\n=== POCKET 2 (Sub4_Opt) Duli20<=20% CHECK ===")
    print(pd.DataFrame(p2_rows).to_string(index=False))
    print(f"\n[DONE step4 in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
