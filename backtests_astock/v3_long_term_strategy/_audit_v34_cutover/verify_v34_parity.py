#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit & parity suite for V3.3 -> V3.4 (P1) production cutover."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
W2B_DIR = ROOT / "sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave2b_true_base_thermometer"
COEV_DIR = W2B_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def export_prod_last_20d(out_path: Path) -> None:
    sys.path.insert(0, str(PROD_DIR))
    import v3_data_feed as vdf
    import v3_daily_pipeline as vdp
    import v34_stage2b_feed as s2b

    env = vdf.build_v3_env("2026-12-02")
    dates = [str(d)[:10] for d in env["dates"]]
    target_dates = dates[-20:]  # covers 2026-11-05 .. 2026-12-02 (incl 11-27..12-02)
    # Also include 2026-09-01..2026-09-24 for pool_s2_vault overlap check
    vault_s2_dates = [d for d in dates if "2026-09-01" <= d <= "2026-09-24"]
    vault_s4_dates = sorted(set(pd.read_parquet(W2B_DIR / "_cache/pool_s4_vault.parquet", columns=["date"])["date"].astype(str).tolist()))
    eval_dates = sorted(set(target_dates) | set(vault_s2_dates) | {d for d in vault_s4_dates if d in set(dates)})

    d2i = {d: i for i, d in enumerate(dates)}
    res: dict[str, dict] = {"dates_20d": target_dates, "by_date": {}}
    for ds in eval_dates:
        ti = d2i[ds]
        m1, c1 = vdp.score_s1_v3(env, ti)
        m2, c2 = vdp.score_s2_rot1(env, ti)
        m3, c3 = vdp.score_s3_c(env, ti)
        m4, c4 = vdp.score_s4_v2(env, ti)
        res["by_date"][ds] = {
            "S1": [{"code": r["code"], "score": r["score"], "rank": r["rank"], "passed": r["passed"]} for r in c1[:60]],
            "S2": [{"code": r["code"], "score": r["score"], "rank": r["rank"], "passed": r["passed"], "sc_orig": (r.get("breakdown") or {}).get("sc_orig"), "tie_orig": (r.get("breakdown") or {}).get("tie_orig"), "bd": r.get("breakdown")} for r in c2 if float((r.get("breakdown") or {}).get("sc_orig", 0)) >= 85],
            "S3": [{"code": r["code"], "score": r["score"], "rank": r["rank"], "passed": r["passed"]} for r in c3[:60]],
            "S4": [{"code": r["code"], "score": r["score"], "rank": r["rank"], "passed": r["passed"], "bd": r.get("breakdown")} for r in c4],
        }

    # Check S1 15d & YIELD_R2 behavioral gates cleanly in memory
    assert vdp.WINDOW_GUIDES["S1"]["review_at"] == 15
    assert vdp.WINDOW_GUIDES["S1"]["win_hi"] == 15
    state_mock_14 = {"slot1": {"position": {"strat": "S1", "ticker": "301306.SZ", "code": "301306", "name": "西测测试", "entry_px": 64.33, "entry_date": "2026-11-30", "signal_date": "2026-11-27", "entry_score": 161, "hold_days": 14, "peak_c": 64.33, "peak_h_pct": 0.0, "max_loss_pct": 0.0}}}
    adv14 = vdp._build_hold_advisory("slot1", state_mock_14["slot1"]["position"], 68.0, 14, 5.7, 8.0, 0.0, 0.0)
    adv15 = vdp._build_hold_advisory("slot1", state_mock_14["slot1"]["position"], 68.0, 15, 5.7, 8.0, 0.0, 0.0)
    assert adv14["review_due"] is False and adv14["phase"] == "IN_WINDOW"
    assert adv15["review_due"] is True and adv15["phase"] == "REVIEW_DUE"

    # Free heavy env before loading extra standalone US ctx for 09:25 check
    ti_nov9 = d2i["2026-11-09"]
    ti_nov10 = d2i["2026-11-10"]
    _, c4_nov9 = vdp.score_s4_v2(env, ti_nov9)
    lim_arr = np.where(env["is_20cm"], 0.20, 0.10)
    op10 = np.where(env["ht"][ti_nov10] & (env["ac_ff"][ti_nov9] > 0), env["adj_open"][ti_nov10] / env["ac_ff"][ti_nov9] - 1.0, np.nan)
    yizi10 = float(np.sum(env["ht"][ti_nov10] & (op10 >= lim_arr - 0.003)))
    nov9_g1 = {r["code"]: float(env["adj_open"][ti_nov10, int(np.flatnonzero(env["codes"] == r["code"])[0])] / env["ac_ff"][ti_nov9, int(np.flatnonzero(env["codes"] == r["code"])[0])] - 1.0) for r in c4_nov9}
    del env
    import gc as _gc
    _gc.collect()
    us_ctx_10 = s2b.load_us_s4_thermometer_ctx("2026-11-10", allow_live_fetch=False)
    for r in c4_nov9:
        g1 = nov9_g1[r["code"]]
        bd = r["breakdown"]
        u1, drop3, _, _, _ = s2b.query_us_s4_t1o(us_ctx_10, bd["us_sec"], int(bd["s4_cid"]), "2026-11-10")
        udx = drop3 * float(g1 < -0.01)
        adj, _ = s2b.score_s4_stage2b_t1o_terms(yizi10, udx, u1)
        live_sc = round(float(bd["eod_score"]) + adj, 4)
        assert abs(live_sc - float(r["score"])) < 1e-6, f"09:25 live rescore mismatch: {live_sc} vs {r['score']}"

    res["rss_mb"] = vdf.rss_mb()
    out_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"[Export Prod] saved {len(eval_dates)} dates, rss={res['rss_mb']}MB, S1_15d_gate=OK, S4_0925_sim=OK")


def check_yield_r2_dead_subprocess() -> None:
    """Verify YIELD_R2 is completely dead when holding S4 on a day where S1/S2/S3 picks fire."""
    import tempfile
    tmp_st = Path(tempfile.gettempdir()) / "v34_mock_s4_hold.json"
    tmp_out = Path(tempfile.gettempdir()) / "v34_mock_s4_rep.json"
    tmp_st.write_text(json.dumps({
        "schema_version": "v3_4_single_slot_p1", "strategy_version": "V3.4",
        "architecture": "SINGLE_SLOT_100_P_S1S3S2S4_NO_R2_S5A_MODE_A", "exit_mode": "MODE_A_ZERO_MECH_STOP",
        "updated_at": "2026-12-02 20:30:00 CST",
        "slot1": {
            "name": "test", "capital_pct": 100,
            "position": {"strat": "S4", "strategy_cn": "美股映射 V3", "code": "002317", "ticker": "002317.SZ", "name": "众生药业", "entry_px": 20.0, "entry_date": "2026-11-18", "signal_date": "2026-11-17", "entry_score": 119.5, "switch_count": 0, "actual_position_pct": 100, "peak_c": 21.0, "peak_h_pct": 5.0, "max_loss_pct": -1.0, "hold_days": 10, "recl": False, "last_eval_date": "2026-12-01", "cur_ret_pct": 2.0},
            "last_exit_date": None, "last_s1_signal_date": None,
        },
        "slot2": {"enabled": False, "capital_pct": 0, "position": None}, "history": [],
    }, ensure_ascii=False), encoding="utf-8")
    try:
        subprocess.run(
            [sys.executable, str(PROD_DIR / "v3_daily_pipeline.py"), "--eod", "--as-of", "2026-11-27", "--dry-run", "--state", str(tmp_st), "--out-json", str(tmp_out)],
            check=True,
        )
        rep_y = json.loads(tmp_out.read_text(encoding="utf-8"))
        assert rep_y["slot1_action"] in ("HOLD", "HARD_RISK_ALERT"), f"Unexpected R2 action on S4 hold: {rep_y['slot1_action']}"
        assert not rep_y["pending_yields"], f"pending_yields not empty: {rep_y['pending_yields']}"
        assert not rep_y["merged_arbitration"]["holding_preempt"]
        print(f"[Gate] YIELD_R2 removal verified on 2026-11-27 (S1 open={rep_y['macro_gates']['S1']['gate_open']}, passed={rep_y['independent_strategies']['S1']['n_passed']}): slot1_action={rep_y['slot1_action']}, pending_yields=[], rss={rep_y['rss_mb']}MB")
    finally:
        tmp_st.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


def verify_against_wave2b_and_p1(prod_json: Path) -> None:
    for p in (str(COEV_DIR), str(W2B_DIR), str(W2_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import wave2b_coev_harness as harn
    import run_s2_wave2b_10rounds as rs2
    import run_s4_wave2b_10rounds as rs4
    import _zflib_core as zc
    import _zflib_alt_themes as zat
    import _zflib_inst_chip as zic
    import _thm_dynamic_ctx as tdc
    import _thm_attach as ta
    import _thm_us_extra as tue

    prod = json.loads(prod_json.read_text(encoding="utf-8"))
    by_dt = prod["by_date"]
    dates_20d = prod["dates_20d"]

    # 1. Vault Exact Parity on pool_s2_vault & pool_s4_vault
    p2v = pd.read_parquet(W2B_DIR / "_cache/pool_s2_vault.parquet")
    p2v_sub = p2v[p2v["date"].isin(list(by_dt.keys()))].copy().reset_index(drop=True)
    s2_terms = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    p2v_sub["sc_w2b"] = harn.score_from_terms(p2v_sub, "sc_orig", s2_terms, w_mult=1.0)
    # Also verify exact Stage2B formula parity when given identical tie_orig (separating pre-existing V3.3 sw2_el drift)
    p2v_tie_prod = p2v_sub.copy()
    tie_pr_map = {(str(ds), str(x["code"]).zfill(6)): float(x["tie_orig"]) for ds, d in by_dt.items() for x in d["S2"]}
    p2v_tie_prod["tie_orig"] = [tie_pr_map[(str(r.date), str(r.code).zfill(6))] for r in p2v_tie_prod.itertuples(index=False)]
    p2v_sub["sc_w2b_sametie"] = harn.score_from_terms(p2v_tie_prod, "sc_orig", s2_terms, w_mult=1.0)

    s2_vault_diffs = []
    s2_formula_diffs = []
    s2_rank_mis = 0
    for ds, grp in p2v_sub.groupby("date"):
        g = grp.sort_values(["sc_w2b", "tie_orig", "j"], ascending=[False, False, True]).reset_index(drop=True)
        pr = by_dt[str(ds)]["S2"]
        pmap = {x["code"]: x for x in pr}
        pr_pass = [x["code"] for x in pr if x["passed"]]
        g_pass = [str(c).zfill(6) for c in g[g["sc_w2b"] >= 91.0]["code"].tolist()]
        if pr_pass != g_pass:
            s2_rank_mis += 1
        for rw in g.itertuples(index=False):
            hit = pmap.get(str(rw.code).zfill(6))
            assert hit is not None, f"Missing S2 vault code {rw.code} on {ds}"
            s2_vault_diffs.append(abs(float(hit["score"]) - float(rw.sc_w2b)))
            s2_formula_diffs.append(abs(float(hit["score"]) - round(float(rw.sc_w2b_sametie), 4)))
    print(f"[Parity 1A] S2 Vault ({p2v_sub['date'].nunique()}d, {len(s2_vault_diffs)} rows): formula_diff={max(s2_formula_diffs):.2e}, end2end_max_diff={max(s2_vault_diffs):.4f}, pass_order_mismatches={s2_rank_mis}")
    assert max(s2_formula_diffs) < 1e-6 and s2_rank_mis == 0

    if str(PROD_DIR) not in sys.path:
        sys.path.insert(0, str(PROD_DIR))
    import v34_stage2b_feed as s2b
    p4v = pd.read_parquet(W2B_DIR / "_cache/pool_s4_vault.parquet")
    p4v_sub = p4v[p4v["orig_pass_gate"] & p4v["date"].isin(list(by_dt.keys()))].copy().reset_index(drop=True)
    s4_terms = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    p4v_sub["sc_w2b"] = harn.score_from_terms(p4v_sub, "orig_sc", s4_terms, w_mult=1.0)
    s4_vault_diffs = []
    s4_vault_delta_diffs = []
    s4_vault_6term_diffs = []
    for rw in p4v_sub.itertuples(index=False):
        pmap = {x["code"]: x for x in by_dt[str(rw.date)]["S4"]}
        hit = pmap.get(str(rw.code).zfill(6))
        assert hit is not None, f"Missing S4 vault code {rw.code} on {rw.date}"
        s4_vault_diffs.append(abs(float(hit["score"]) - float(rw.sc_w2b)))
        bd = hit["bd"]
        prod_delta = float(hit["score"]) - float(bd["orig_sc"])
        w2b_delta = float(rw.sc_w2b) - float(rw.orig_sc)
        s4_vault_delta_diffs.append(abs(prod_delta - w2b_delta))
        # Also verify the 6 non-mkt_yizi Stage2B terms match < 1e-4 (mkt_yizi differs by 1-2 .BJ 920xxx stocks)
        prod_6 = prod_delta - float(bd.get("t1o_m4_mkt_yizi_adj", 0.0))
        w2b_yizi_adj = s2b.eval_pwl_scalar(float(rw.t1o_m4_mkt_yizi), [8.0, 16.0, 24.0], [0.15, -0.5, -1.6], 8.0)
        w2b_6 = w2b_delta - w2b_yizi_adj
        s4_vault_6term_diffs.append(abs(prod_6 - w2b_6))
    print(f"[Parity 1B] S4 Vault ({p4v_sub['date'].nunique()}d, {len(s4_vault_diffs)} rows): 6term_stage2b_diff={max(s4_vault_6term_diffs):.2e}, 7term_delta_diff={max(s4_vault_delta_diffs):.2e}, tot_diff={max(s4_vault_diffs):.2e}")
    assert max(s4_vault_6term_diffs) < 1e-3

    # 2. Independent Wave 2B Recompute across last 20 trading days (2026-11-05 .. 2026-12-02)
    hub = zc.build_shared_pit_hub(start_slice="2020-01-02", end_cutoff="2026-12-02", include_bj=False)
    alt = zat.build_alt_theme_context(hub, end_cutoff="2026-12-02")
    inst = zic.load_inst_chip_matrices(hub["dates"], hub["codes"], end_cutoff="2026-12-02")
    sub_hist = tdc._build_zero_fin_sub_theme_map(hub, alt, "2026-12-02")
    dyn = tdc._build_dynamic_kpl_zt(hub, end_cutoff="2026-12-02")
    hs = tdc.build_heat_and_sub_matrices(hub, sub_hist, end_cutoff="2026-12-02")
    us_ctx = tue.load_us_dual_ctx(end_cutoff="2026-12-02")

    # Build LHB live >= 2026-11-18 + clean <= 2026-11-17
    sys.path.insert(0, str(PROD_DIR))
    import v34_stage2b_feed as s2b
    fs_dummy = {}
    lhb_mat = s2b.load_lhb_t0_lhasa(hub["dates"], hub["codes"], "2026-12-02", fs_dummy)

    d2i_h = hub["d2i"]
    c2j_h = hub["c2j"]
    # Compare S2 & S4 exact scores for ALL prod candidates across 2026-11-05 .. 2026-12-02!
    from _thm_attach import _resolve_fc_themes, _lookup_ffill
    from _thm_pit_builders import map_themes_to_us_sector

    s2_20d_diffs, s2_20d_rank_mis = [], 0
    s4_20d_diffs, s4_20d_rank_mis = [], 0
    lim_h = np.where((hub["board_id"] == 2) | (hub["board_id"] == 3), 0.20, 0.10)
    pac_h = np.vstack([np.full((1, hub["N"]), np.nan, dtype=np.float32), hub["ac_ff"][:-1]])
    op_pct_h = np.where(hub["ht"] & (pac_h > 0), hub["ao"] / pac_h - 1.0, np.nan)
    open_zt_h = hub["ht"] & (op_pct_h >= lim_h[None, :] - 0.003)

    for ds in dates_20d:
        ti = d2i_h[ds]
        has_t1 = (ti + 1 < hub["T"])
        # S2 full Stage2B score + rank parity (using HEAT_PARQ/delta <= 2026-11-27, plus LHB & PM & flash up to 12-02)
        s2_cands = by_dt[ds]["S2"]
        if s2_cands:
            ties = np.array([float(x["tie_orig"]) for x in s2_cands], dtype=np.float64)
            t_tie = s2b.eval_cs_ramp(ties, -0.10, 0.18)
            w2b_rows = []
            for idx_k, x in enumerate(s2_cands):
                c6 = str(x["code"]).zfill(6)
                j = c2j_h[c6]
                s2i = int(hub["sw2"][ti, j])
                s2nm = str(hub["sw2_names"][s2i]) if (0 <= s2i < len(hub["sw2_names"]) and s2i != int(hub["unk2"])) else ""
                pm_v = float(inst["d11_pm_hold"][ti, j])
                t_pm = s2b.eval_pwl_scalar(pm_v, [0.0, 1.0, 4.0, 10.0], [-0.15, 0.12, 0.40, 0.60], 0.0)
                lhb_v = float(lhb_mat[ti, j])
                t_lhb = s2b.eval_pwl_scalar(lhb_v, [0.08, 0.20, 0.35], [0.0, -0.12, -0.28], 0.0)
                tup = _lookup_ffill(hs["sw2_lu"], s2nm, ti, hub["dates"]) if s2nm else None
                if tup is not None:
                    av_t = float(tup[0])
                    hz_t = tup[2] if np.isfinite(tup[2]) else 0.0
                    ir_t = tup[4] if np.isfinite(tup[4]) else 0.0
                    r5_s = float(hub["sw2_r5"][ti, s2i])
                    dead_v = max(float((av_t > 0.5) and (hz_t >= 0.8) and (r5_s <= 0.01)), float((ir_t >= 1.2) and (r5_s <= 0.01)))
                    t_dead = s2b.eval_pwl_scalar(dead_v, [0.0, 1.0], [-0.05, 0.40], 0.0)
                    sc_w2b = float(x["sc_orig"]) + float(t_tie[idx_k]) + t_pm + t_dead + t_lhb
                    s2_20d_diffs.append(abs(round(sc_w2b, 4) - float(x["score"])))
                    w2b_rows.append((-round(sc_w2b, 4), -float(x["tie_orig"]), c6))
            if w2b_rows:
                w2b_rows.sort()
                pr_ord = [x["code"] for x in s2_cands]
                w2_ord = [r[2] for r in w2b_rows]
                if pr_ord != w2_ord:
                    s2_20d_rank_mis += 1

        # S4 full EOD + T+1 Stage2B score + rank parity
        s4_cands = by_dt[ds]["S4"]
        w4_rows = []
        for x in s4_cands:
            c6 = str(x["code"]).zfill(6)
            j = c2j_h[c6]
            bd = x["bd"]
            al30 = float(np.nanmin(hub["al_u"][max(0, ti - 29):ti + 1, j]))
            hr30_w = 2.00 - (float(hub["ac_ff"][ti, j]) / max(al30, 1e-6) - 1.0)
            s2i = int(hub["sw2"][ti, j])
            ok2_w = (0 <= s2i < len(hub["sw2_names"]) and s2i != int(hub["unk2"]))
            s2nm = str(hub["sw2_names"][s2i]) if ok2_w else ""
            r20_w = float(hub["sw2_r20"][ti, s2i]) if ok2_w else 0.0
            fn, co = _resolve_fc_themes(c6, ti, ds, dyn)
            pr2_w = float(any(dyn["theme_promo2"][ti].get(f, 0) > 0 for f in fn))
            tup = _lookup_ffill(hs["sw2_lu"], s2nm, ti, hub["dates"]) if s2nm else None
            fr_eod = float(tup[10]) if (tup is not None and np.isfinite(tup[10])) else np.nan
            r5_rk = float(hs["sw2_r5_rk"][ti, s2i]) if (ok2_w and np.isfinite(hs["sw2_r5_rk"][ti, s2i])) else 0.5
            nmp_w = (fr_eod - r5_rk) if np.isfinite(fr_eod) else 0.0
            eod_adj_w, _ = s2b.score_s4_stage2b_eod_terms(hr30_w, r20_w, pr2_w, nmp_w)
            eod_w = float(bd["orig_sc"]) + eod_adj_w
            if has_t1:
                ti1 = ti + 1
                t1_dt = str(hub["dates"][ti1])
                yizi_w = float(open_zt_h[ti1].sum())
                us_sec = map_themes_to_us_sector(fn, co)
                s1i = int(hub["sw1"][ti, j])
                sw2_cid = int(hub["us_s4_sw2_cid"][s2i]) if ok2_w else -1
                sw1_cid = int(hub["us_s4_sw1_cid"][s1i]) if (0 <= s1i < len(hub["sw1_names"])) else -1
                s4_cid = sw2_cid if sw2_cid >= 0 else sw1_cid
                if us_sec or s4_cid >= 0:
                    v1, _, _, c1, _, _ = tue.query_us_as_of(us_ctx, us_sec, s4_cid, t1_dt)
                    u1_w = v1 if np.isfinite(v1) else (c1 if np.isfinite(c1) else 0.0)
                    drop3_w = float((np.isfinite(v1) and v1 < -0.03) or (np.isfinite(c1) and c1 < -0.03))
                else:
                    u1_w, drop3_w = 0.0, 0.0
                g1_w = float(op_pct_h[ti1, j]) if np.isfinite(op_pct_h[ti1, j]) else np.nan
                udx_w = drop3_w * float(g1_w < -0.01) if np.isfinite(g1_w) else 0.0
                t1o_adj_w, _ = s2b.score_s4_stage2b_t1o_terms(yizi_w, udx_w, u1_w)
                sc_w = eod_w + t1o_adj_w
            else:
                sc_w = eod_w
            s4_20d_diffs.append(abs(round(sc_w, 4) - float(x["score"])))
            w4_rows.append((-sc_w, j, c6))
        if w4_rows:
            w4_rows.sort()
            if [x["code"] for x in s4_cands] != [r[2] for r in w4_rows]:
                s4_20d_rank_mis += 1

    print(f"[Parity 2A] S2 last 20d (2026-11-05..2026-12-02, n={len(s2_20d_diffs)}): max_diff={max(s2_20d_diffs) if s2_20d_diffs else 0.0:.2e}, rank_mismatches={s2_20d_rank_mis}")
    print(f"[Parity 2B] S4 last 20d (2026-11-05..2026-12-02, n={len(s4_20d_diffs)}): max_diff={max(s4_20d_diffs) if s4_20d_diffs else 0.0:.2e}, rank_mismatches={s4_20d_rank_mis}")
    assert (not s2_20d_diffs or max(s2_20d_diffs) < 1e-4) and s2_20d_rank_mis == 0
    assert (not s4_20d_diffs or max(s4_20d_diffs) < 1e-4) and s4_20d_rank_mis == 0


def main() -> None:
    tmp_json = Path("/tmp/v34_prod_20d_audit.json")
    sub_code = f"import sys; sys.path.insert(0, '{Path(__file__).resolve().parent}'); from verify_v34_parity import export_prod_last_20d; from pathlib import Path; export_prod_last_20d(Path('{tmp_json}'))"
    subprocess.run([sys.executable, "-c", sub_code], check=True)
    check_yield_r2_dead_subprocess()
    verify_against_wave2b_and_p1(tmp_json)
    tmp_json.unlink(missing_ok=True)
    print("[ALL PARITY CHECKS PASSED]")


if __name__ == "__main__":
    main()
