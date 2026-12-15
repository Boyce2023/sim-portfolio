#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s6_overlap_and_mirror.py — S6.0 holding collision + Gate 5 12-seat forward mirror & stripCasc."""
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_abn10d_t1_timing_and_line_20261215"
S5_CACHE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
W4D_DIR = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
GATE5_PREV = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"

for _p in (
    OUT_DIR, GATE5_PREV, W4D_DIR,
    RD_V3 / "track4_v3_critic",
    SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_pit_audit as fpa  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _gate5_engine_helper import compute_d15_window, run_s6_forward_mirror, strip_luck_vs_ref  # noqa: E402
import lib_5m_sim as l5  # noqa: E402

S42_PRIO = {
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
    "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
}
P421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}


def _cand_to_ledger(
    cand: pd.DataFrame, lu_5m: dict[tuple[str, str], dict[str, Any]],
    mask: pd.Series, buy_hhmm: int, pxc: str, sell_rule: str, strat_nm: str,
) -> pd.DataFrame:
    sub = cand[mask].sort_values(["date", "t1_amt_yi", "code6"], ascending=[True, False, True], kind="mergesort")
    # Pick deterministic rank #1 per buy_date
    sub = sub.drop_duplicates("date", keep="first")
    rows = []
    for r in sub.to_dict("records"):
        bpx = float(r.get(pxc, np.nan) or np.nan)
        res = l5.sim_sell_rule(r, lu_5m, bpx, sell_rule, strict_through=False)
        if not res["ok"]:
            continue
        ek = int(res["exit_k"])
        qf0 = float(r["qfq_factor"])
        prev_adj = bpx / qf0
        segs = []
        for k in range(0, ek + 1):
            dk = str(r["date"] if k == 0 else r[f"d{k}_date"])[:10]
            if k < ek:
                cl_k = float(r["close"] if k == 0 else r[f"d{k}_close"])
                qf_k = float(r["qfq_factor"] if k == 0 else r[f"d{k}_qfq_factor"])
                cur_adj = cl_k / qf_k
                m = cur_adj / prev_adj
                prev_adj = cur_adj
            else:
                m = ((1.0 + float(res["gross_ret"])) * (bpx / qf0) * 0.992) / prev_adj
            segs.append([dk, float(m)])
        rows.append({
            "buy_date": str(r["date"])[:10],
            "sig_date": str(r["t1_date"])[:10],
            "buy_hhmm": int(buy_hhmm),
            "exit_date": str(res["exit_date"])[:10],
            "exit_hhmm": int(res["exit_hhmm"]),
            "code6": str(r["code6"]).zfill(6),
            "name": str(r["name"]),
            "strategy": strat_nm,
            "score": float(r["t1_amt_yi"]),
            "tie_amt_bps": float(r["t1_amt_yi"]),
            "gross_ret": float(res["gross_ret"]),
            "net_ret_080": (1.0 + float(res["gross_ret"])) * 0.992 - 1.0,
            "mtm_pairs_json": json.dumps(segs),
        })
    return pd.DataFrame(rows)


def _audit_s6_holding_collision(cand: pd.DataFrame, s6_r2: dict, s6_r3: dict, cal_h: list[str], cal_l: list[str]) -> pd.DataFrame:
    """Check how often candidate D0 days are already occupied or holding the same stock in S6.0."""
    busy_days: dict[str, tuple[str, str, str, int]] = {}
    for res in (s6_r2, s6_r3):
        tdf = res["tdf"]
        if tdf.empty:
            continue
        for r in tdf.itertuples(index=False):
            bd, ed, eh = str(r.buy_date)[:10], str(r.exit_date)[:10], int(r.exit_hhmm)
            c6, sid = str(r.code6).zfill(6), str(r.sid)
            cal_use = cal_h if bd <= "2024-12-31" else cal_l
            for d in cal_use:
                if bd <= d < ed or (d == ed and eh > 1450):
                    busy_days[d] = (sid, c6, str(getattr(r, "name", "")), eh)

    rows = []
    for lbl, m in [
        ("5bp_sp10_buy0925", (cand["t1_streak"] >= 5) & (cand["t1_sp10"] <= 10.0) & cand["clean_a14"] & cand["buyable_0925"]),
        ("5bp_sp10_B3_1455", (cand["t1_streak"] >= 5) & (cand["t1_sp10"] <= 10.0) & cand["clean_a14"] & cand["buyable_0925"] & cand["buyable_1455"].fillna(False) & cand["under_px100_1455"].fillna(False)),
        ("5bp_sp10_B3_NoTouch", (cand["t1_streak"] >= 5) & (cand["t1_sp10"] <= 10.0) & cand["clean_a14"] & cand["buyable_0925"] & cand["buyable_1455"].fillna(False) & cand["under_px100_1455"].fillna(False) & (~cand["touched_zt_1455"].fillna(True))),
        ("5bp_sp12_B3_NoTouch", (cand["t1_streak"] >= 5) & (cand["t1_sp10"] <= 12.0) & cand["clean_a14"] & cand["buyable_0925"] & cand["buyable_1455"].fillna(False) & cand["under_px100_1455"].fillna(False) & (~cand["touched_zt_1455"].fillna(True))),
    ]:
        sub = cand[m].copy()
        for ep, em in [("M2_21_24", sub["date"] <= "2024-12-31"), ("M3_25_26", sub["date"] >= "2025-02-13"), ("2026_OOS", sub["date"] >= "2026-01-01"), ("2026_H2", sub["date"] >= "2026-07-01")]:
            se = sub[em]
            n = len(se)
            busy_n = sum(r.date in busy_days for r in se.itertuples(index=False))
            same_n = sum((r.date in busy_days) and (busy_days[r.date][1] == r.code6) for r in se.itertuples(index=False))
            s5b_same = sum((r.date in busy_days) and (busy_days[r.date][1] == r.code6) and (busy_days[r.date][0] == "s_5ban") for r in se.itertuples(index=False))
            rows.append({
                "pool": lbl, "epoch": ep, "n_cand": n, "free_slot_n": n - busy_n,
                "busy_s6_n": busy_n, "busy_pct%": round(busy_n / n * 100, 1) if n else 0.0,
                "same_stk_held_n": same_n, "same_stk_s5ban_n": s5b_same,
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(S5_CACHE, "rb"))
    w4d = pickle.load(open(W4D_DIR / "w4d_s5_plus_cache.pkl", "rb"))
    cal_h, cal_l = s5["cal_h"], s5["cal_l"]
    prev_all, mkt_amt_t, hs300_map = s5["prev_all"], s5["mkt_amt_t"], s5["hs300_map"]
    v2_pa, v3_pa = w4d["v2_plus_a"].copy(), w4d["v3_plus_a"].copy()

    abn_raw = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, s5["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)
    d4b_raw = _norm_tr(RD_V3 / "track3_20cm_4b/duli4b/opt_trades.parquet")
    d4b_raw = d4b_raw[d4b_raw["buy_date"] >= "2026-10-15"].copy()
    t2_d4b = prepare_tier2_candidates(d4b_raw, "Duli4b_26", prev_all, mkt_amt_t, s5["ice_3d_max"], min_amt_t=1.3, sub_prio=0.8)

    cand = pd.read_parquet(OUT_DIR / "cand_enriched.parquet")
    m5_df = pd.read_parquet(OUT_DIR / "_cache_5m_pool.parquet")
    lu_5m = l5.build_5m_lookup(m5_df)
    del m5_df
    gc.collect()

    all_codes: set[str] = set(t2_abn["code6"].astype(str).str.zfill(6)) | set(cand["code6"].astype(str).str.zfill(6))
    for dfx in (v2_pa, v3_pa):
        for c6s in dfx["code6"].astype(str):
            for p in c6s.split("|"):
                if p.strip().isdigit():
                    all_codes.add(p.strip().zfill(6))
        if "legs_json" in dfx.columns:
            for lj in dfx["legs_json"].dropna():
                for lg in json.loads(lj):
                    all_codes.add(str(lg["code6"]).zfill(6))

    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")
    zd_df = fpa.load_zdjk_records()
    zdjk_fn = fpa.make_strict_zdjk_checker(zd_df)

    all_dts = sorted(set(cal_h) | set(cal_l))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), np.nan)) for d in all_dts}
    rk_h = rpe.make_regime_rank_fn(amt_t1_by_dt, S42_PRIO, P421, [], True)
    rk_l = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, [], True)

    # S6 Baseline parity
    s6_r2_80 = run_s6_forward_mirror(v2_pa, t2_abn, stk_map, rk_h, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
    s6_r3_80 = run_s6_forward_mirror(v3_pa, t2_abn, stk_map, rk_l, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    s6_r2_120 = run_s6_forward_mirror(v2_pa, t2_abn, stk_map, rk_h, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    s6_r3_120 = run_s6_forward_mirror(v3_pa, t2_abn, stk_map, rk_l, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

    m2n = compute_d15_window(s6_r2_80, "2021-11-16", "2024-12-31")["nav"]
    m3n = compute_d15_window(s6_r3_80, "2025-02-13", cal_l[-1])["nav"]
    p3n = compute_d15_window(s6_r3_80, "2026-01-01", cal_l[-1])["nav"]
    print(f"[S6 Baseline Parity] M2={m2n:.2f}x M3={m3n:.2f}x P3_26={p3n:.2f}x", flush=True)
    assert abs(m2n - 47304.82) / 47304.82 < 1e-3
    assert abs(m3n - 161438.06) / 161438.06 < 1e-3

    # Holding collision audit
    col_df = _audit_s6_holding_collision(cand, s6_r2_80, s6_r3_80, cal_h, cal_l)
    col_df.to_csv(OUT_DIR / "s6_holding_collision_audit.csv", index=False)
    print("\n=== S6 HOLDING COLLISION AUDIT ===")
    print(col_df.to_string(index=False))

    # Build candidate tier2 ledgers
    m_5b10 = (cand["t1_streak"] >= 5) & (cand["t1_sp10"] <= 10.0) & cand["clean_a14"]
    m_5b12 = (cand["t1_streak"] >= 5) & (cand["t1_sp10"] <= 12.0) & cand["clean_a14"]
    m_b3_all = cand["buyable_0925"] & cand["buyable_1455"].fillna(False) & cand["under_px100_1455"].fillna(False)
    m_b3_nt = m_b3_all & (~cand["touched_zt_1455"].fillna(True))
    m_b3_vwap = m_b3_all & cand["above_vwap_1455"].fillna(False)
    m_b1_ltm3 = cand["buyable_0925"] & (cand["open_ret"] < -0.03)

    cand_defs = [
        ("00_S6_Baseline", "S6.0基准(Abn12_pA)", None, None, "plan_A"),
        ("00_S6_Plus_Duli4b", "S6.0+独立四板(26.10+)", None, t2_d4b, "plan_A"),
        ("Cand1_5b10_B3NT_1455_pA", "5b+sp10尾盘未炸_1455出(planA)", (m_5b10 & m_b3_nt, 1500, "exec_1455", "T_D1_1455_notzt", None), None, "plan_A"),
        ("Cand2_5b10_B3NT_px99_pA", "5b+sp10尾盘未炸_px99出(planA)", (m_5b10 & m_b3_nt, 1500, "exec_1455", "L_px99_fb_1455notzt", None), None, "plan_A"),
        ("Cand3_5b10_B3NT_px95_pA", "5b+sp10尾盘未炸_px95出(planA)", (m_5b10 & m_b3_nt, 1500, "exec_1455", "L_px95_fb_1455notzt", None), None, "plan_A"),
        ("Cand4_5b10_B3NT_D2_pA", "5b+sp10尾盘未炸_D2出(planA)", (m_5b10 & m_b3_nt, 1500, "exec_1455", "T_D2_1455", None), None, "plan_A"),
        ("Cand5_5b10_B3NT_25p_13T_pA", "5b+sp10尾盘未炸_25+>=1.3T(planA)", (m_5b10 & m_b3_nt & (cand["date"] >= "2025-01-01"), 1500, "exec_1455", "L_px99_fb_1455notzt", 1.3), None, "plan_A"),
        ("Cand6_5b10_B3NT_26H2_13T_pA", "5b+sp10尾盘未炸_26H2>=1.3T(planA)", (m_5b10 & m_b3_nt & (cand["date"] >= "2026-07-01"), 1500, "exec_1455", "L_px99_fb_1455notzt", 1.3), None, "plan_A"),
        ("Cand7_5b10_B3ALL_px99_pA", "5b+sp10尾盘全_px99出(planA)", (m_5b10 & m_b3_all, 1500, "exec_1455", "L_px99_fb_1455notzt", None), None, "plan_A"),
        ("Cand8_5b10_B3VWAP_px99_pA", "5b+sp10尾盘VWAP_px99出(planA)", (m_5b10 & m_b3_vwap, 1500, "exec_1455", "L_px99_fb_1455notzt", None), None, "plan_A"),
        ("Cand9_5b12_B3NT_1455_pA", "5b+sp12尾盘未炸_1455出(planA)", (m_5b12 & m_b3_nt, 1500, "exec_1455", "T_D1_1455_notzt", None), None, "plan_A"),
        ("Cand10_5b10_B1ltm3_1030_pA", "5b+sp10深开<-3%_1030出(planA)", (m_5b10 & m_b1_ltm3, 925, "exec_0925", "T_D1_1030", None), None, "plan_A"),
        ("Cand11_5b10_B3NT_px99_NoYield", "5b+sp10尾盘未炸_px99(noYield全队)", (m_5b10 & m_b3_nt, 1500, "exec_1455", "L_px99_fb_1455notzt", None), None, "no_yield"),
    ]

    mat_rows, diff_rows = [], []
    hi_l = cal_l[-1]
    for vid, desc, cfg, extra_t2, ym in cand_defs:
        t2_use = t2_abn.copy()
        if extra_t2 is not None and not extra_t2.empty:
            t2_use = pd.concat([t2_use, extra_t2], ignore_index=True)
        if cfg is not None:
            msk, bh, pxc, s_rule, min_t = cfg
            ldg = _cand_to_ledger(cand, lu_5m, msk, bh, pxc, s_rule, vid)
            t2_new = prepare_tier2_candidates(ldg, vid, prev_all, mkt_amt_t, s5["ice_3d_max"], min_amt_t=min_t, sub_prio=0.5)
            if not t2_new.empty:
                t2_use = pd.concat([t2_use, t2_new], ignore_index=True)

        r2_80 = run_s6_forward_mirror(v2_pa, t2_use, stk_map, rk_h, cal_h, prev_all, hs300_map, 80.0, 30.0, ym)
        r3_80 = run_s6_forward_mirror(v3_pa, t2_use, stk_map, rk_l, cal_l, prev_all, hs300_map, 80.0, 30.0, ym, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        r2_120 = run_s6_forward_mirror(v2_pa, t2_use, stk_map, rk_h, cal_h, prev_all, hs300_map, 120.0, 30.0, ym)
        r3_120 = run_s6_forward_mirror(v3_pa, t2_use, stk_map, rk_l, cal_l, prev_all, hs300_map, 120.0, 30.0, ym, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

        st2 = strip_luck_vs_ref(v2_pa, s6_r2_80["tdf"], v2_pa, t2_use, r2_80, stk_map, rk_h, cal_h, prev_all, hs300_map, 80.0, ym, ref_t2_df=t2_abn)
        st3 = strip_luck_vs_ref(v3_pa, s6_r3_80["tdf"], v3_pa, t2_use, r3_80, stk_map, rk_l, cal_l, prev_all, hs300_map, 80.0, ym, zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)

        w2 = compute_d15_window(r2_80, "2021-11-16", "2024-12-31")
        w3 = compute_d15_window(r3_80, "2025-02-13", hi_l)
        w26 = compute_d15_window(r3_80, "2026-01-01", hi_l)
        w26h2 = compute_d15_window(r3_80, "2026-07-01", hi_l)
        w2_120 = compute_d15_window(r2_120, "2021-11-16", "2024-12-31")
        w3_120 = compute_d15_window(r3_120, "2025-02-13", hi_l)
        w26_120 = compute_d15_window(r3_120, "2026-01-01", hi_l)
        c2 = compute_d15_window(st2["res_casc"], "2021-11-16", "2024-12-31")
        c3 = compute_d15_window(st3["res_casc"], "2025-02-13", hi_l)
        c26 = compute_d15_window(st3["res_casc"], "2026-01-01", hi_l)

        new_taken_m2 = int((r2_80["tdf"]["strategy"] == vid).sum()) if not r2_80["tdf"].empty else 0
        new_taken_m3 = int((r3_80["tdf"]["strategy"] == vid).sum()) if not r3_80["tdf"].empty else 0
        mat_rows.append({
            "var_id": vid, "desc": desc, "new_m2_n": new_taken_m2, "new_m3_n": new_taken_m3,
            "M2_80x": w2["nav"], "M2_120x": w2_120["nav"], "M2_stCasc80": c2["nav"], "M2_mdd80%": w2["mdd%"],
            "M3_80x": w3["nav"], "M3_120x": w3_120["nav"], "M3_stCasc80": c3["nav"], "M3_mdd80%": w3["mdd%"],
            "M3_ex300_pp": w3["ex300_pp"], "M3_c300x": w3["c300_x"], "M3_wr%": w3["wr%"], "M3_plr": w3["plr"],
            "P26_80x": w26["nav"], "P26_120x": w26_120["nav"], "P26_stCasc80": c26["nav"], "P26_mdd80%": w26["mdd%"],
            "P26H2_80x": w26h2["nav"], "drop_m3": st3["drop_n"], "add_m3": st3["add_n"], "casc_m3": st3["casc_n"],
        })
        for grp_tag, stx in [("M2", st2), ("M3", st3)]:
            for k in stx["dr"]:
                diff_rows.append({"var_id": vid, "era": grp_tag, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": stx["b_keys"][k][0], "ret80%": round(stx["b_keys"][k][1]*100, 2)})
            for k in stx["ad"]:
                kd = "SWAP" if k in stx["swaps"] else ("UNLOCK" if k in stx["unlocks"] else "CASC")
                diff_rows.append({"var_id": vid, "era": grp_tag, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": stx["v_keys"][k][0], "ret80%": round(stx["v_keys"][k][1]*100, 2)})

    mdf = pd.DataFrame(mat_rows)
    mdf.to_csv(OUT_DIR / "gate5_s6_injection_matrix.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(OUT_DIR / "gate5_s6_injection_diffs.csv", index=False)
    print("\n=== GATE 5 S6.0 INJECTION MATRIX ===")
    cols_p = ["var_id", "new_m2_n", "new_m3_n", "M2_80x", "M2_stCasc80", "M3_80x", "M3_stCasc80", "M3_mdd80%", "P26_80x", "P26_stCasc80", "P26H2_80x", "drop_m3", "add_m3"]
    print(mdf[cols_p].to_string(index=False))
    print(f"\n[Step2 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
