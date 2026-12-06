#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_run_20cm_legs_audit.py — Independent DEV_2025 & OOS_2026 audit of M1..M4 on L4, L2_Inst, L1_LowOpen."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
AUDIT_CAP_DIR = SIM / "backtests_astock/rd_20cm_l2_l4_independent_cap_audit_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"

BUWEN_DIR = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"

for _p in (str(OUT_DIR), str(AUDIT_CAP_DIR), str(U31_DIR), str(BUWEN_DIR), str(YF_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _audit_lib as alib  # noqa: E402
import _audit_m_features as amf  # noqa: E402
import _buwen_scorer as bs  # noqa: E402
import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402


def build_raw_leg_df(d: dict[str, Any], ns: dict[str, tuple[float, float]], leg: str, cfg: dict[str, float] | None = None, p_mult: np.ndarray | None = None) -> pd.DataFrame:
    """Build pre-threshold candidate dataframe for L4_V11_DeepOpen, L2_Inst, or L1_LowOpen."""
    c = {**sc.DEFAULT_CFG, **(cfg or {})}
    if leg == "L2_Inst":
        src = d["l2_all"][d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0.0) >= 0.8].copy()
        thr, sd = ns["L2"]
        src["base_score"] = 70.0 + (src["score_l2"].to_numpy(float) - thr) / sd * 10.0 + c["l2_shift"]
        src["score_uni"] = src["base_score"] + sc._compute_pillar_deltas(src, "L2", c, alib.FINAL_4_ACT, p_mult)
        src["ret_use"] = src["simp_ret_030"]
        src["ed_use"] = src["simp_exit_date"]
        src["tie_bps"] = src["stk_amt_mkt_bps"].fillna(0.0)
    elif leg == "L4_V11_DeepOpen":
        src = d["l4"].copy()
        thr, sd = ns["L4"]
        pm7 = p_mult[7] if p_mult is not None else 1.0
        src["base_score"] = 70.0 + c["w_l4_v11"] * pm7 * (src["v11_score"].to_numpy(float) - thr) / sd * 10.0
        src["score_uni"] = src["base_score"] + 0.5 * sc._compute_pillar_deltas(src, "L4", c, alib.FINAL_4_ACT - {"P2_cross"}, p_mult)
        src["ret_use"] = src["v11_4b_ret_030"]
        src["ed_use"] = src["v11_4b_exit_date"]
        src["tie_bps"] = src["stk_amt_mkt_bps"].fillna(0.0)
    elif leg == "L1_LowOpen":
        src = d["l1"].copy()
        thr, sd = ns["L1"]
        src["base_score"] = 70.0 + (src["score_l1"].to_numpy(float) - thr) / sd * 10.0
        src["score_uni"] = src["base_score"] + sc._compute_pillar_deltas(src, "L1", c, alib.FINAL_4_ACT, p_mult)
        src["ret_use"] = np.where(src["open_ret"].between(-0.10, -0.03), src["v11_4b_ret_030"], src["simp_ret_030"])
        src["ed_use"] = np.where(src["open_ret"].between(-0.10, -0.03), src["v11_4b_exit_date"], src["simp_exit_date"])
        src["tie_bps"] = src["prev_stk_amt_mkt_bps"].fillna(0.0)
    else:
        raise ValueError(leg)
    return src.reset_index(drop=True)


def attach_features_to_leg(src: pd.DataFrame, collision_set: set[str], ns: dict[str, tuple[float, float]], leg: str) -> pd.DataFrame:
    """Attach strictly T-1 PIT M1..M4 features to leg dataframe."""
    f1 = amf.attach_t1_price_and_sw2_features(src[["dt", "c6"]])
    f2 = amf.attach_t1_w4b1_and_name_theme_features(src[["dt", "c6"]], f1["sig_dt"])
    out = pd.concat([src.reset_index(drop=True), f1.reset_index(drop=True), f2.reset_index(drop=True)], axis=1)

    # M4: compute clean score_uni when collided tickers have ZSXQ set to 0
    is_col = out["c6"].isin(collision_set).to_numpy(bool)
    out["m4_is_collision"] = is_col
    sc_clean = out["score_uni"].to_numpy(float).copy()
    if leg == "L2_Inst" and is_col.any():
        tmp = out.loc[is_col].copy()
        tmp["zsxq_rep_solid_60d"] = 0.0
        _, sd2 = ns["L2"]
        sc_l2_old = bs.compute_buwen_scores(out.loc[is_col])["total"]
        sc_l2_new = bs.compute_buwen_scores(tmp)["total"]
        p3_old = sc._compute_pillar_deltas(out.loc[is_col], "L2", sc.DEFAULT_CFG, {"P3a_L2"})
        p3_new = sc._compute_pillar_deltas(tmp, "L2", sc.DEFAULT_CFG, {"P3a_L2"})
        sc_clean[is_col] = sc_clean[is_col] + (sc_l2_new - sc_l2_old) / sd2 * 10.0 + (p3_new - p3_old)
    out["score_uni_m4clean"] = sc_clean
    return out


def apply_mechanism_variant(df: pd.DataFrame, leg: str, var_name: str, thr_uni: float = 70.0) -> tuple[pd.DataFrame, int]:
    """Apply ONE mechanism independently on ONE leg, returning (filtered candidate df, trigger_count)."""
    s = df["score_uni"].to_numpy(float).copy()
    mask = np.ones(len(df), dtype=bool)
    trig = 0

    if var_name == "BASE":
        pass
    elif var_name == "M1_Soft5":
        trig = int((df["w2c_cont"] > 0).sum())
        s = s - 5.0 * df["w2c_cont"].to_numpy(float)
    elif var_name == "M1_Soft8":
        trig = int((df["w2c_cont"] > 0).sum())
        s = s - 8.0 * df["w2c_cont"].to_numpy(float)
    elif var_name == "M1_Soft10":
        trig = int((df["w2c_cont"] > 0).sum())
        s = s - 10.0 * df["w2c_cont"].to_numpy(float)
    elif var_name == "M1_Hard":
        mask = ~df["w2c_hard"].to_numpy(bool)
        trig = int((~mask).sum())
    elif var_name == "M2_CrowdPen35":
        pen = np.clip((df["full_fc"].to_numpy(float) - 350.0) / 200.0, 0.0, 1.0) * (df["pm1_nh"].to_numpy(float) == 0)
        trig = int((pen > 0).sum())
        s = s - 3.5 * pen
    elif var_name == "M2_CrowdPen60":
        pen = np.clip((df["full_fc"].to_numpy(float) - 350.0) / 200.0, 0.0, 1.0) * (df["pm1_nh"].to_numpy(float) == 0)
        trig = int((pen > 0).sum())
        s = s - 6.0 * pen
    elif var_name == "M2_CrowdHard":
        mask = ~df["crowd350_zero_pm"].to_numpy(bool)
        trig = int((~mask).sum())
    elif var_name == "M2_ActPM3":
        act = df["act_sizable"].to_numpy(float)
        trig = int((act > 0).sum())
        s = s + 3.0 * act
    elif var_name == "M2_ActPM5":
        act = df["act_sizable"].to_numpy(float)
        trig = int((act > 0).sum())
        s = s + 5.0 * act
    elif var_name == "M2_Combo":
        pen = np.clip((df["full_fc"].to_numpy(float) - 350.0) / 200.0, 0.0, 1.0) * (df["pm1_nh"].to_numpy(float) == 0)
        act = df["act_sizable"].to_numpy(float)
        trig = int(((pen > 0) | (act > 0)).sum())
        s = s - 3.5 * pen + 3.0 * act
    elif var_name == "M3_B1_Soft4":
        b1 = df["b1_250"].to_numpy(float)
        trig = int((b1 >= 1).sum())
        s = s - np.minimum(8.0, 4.0 * b1)
    elif var_name == "M3_B1_Hard":
        mask = df["b1_250"].to_numpy(float) == 0
        trig = int((~mask).sum())
    elif var_name == "M3_B2_Soft6":
        b2 = df["b2_clean"].to_numpy(bool)
        trig = int(b2.sum())
        s = s - 6.0 * b2.astype(float)
    elif var_name == "M3_B2_Hard":
        mask = ~df["b2_clean"].to_numpy(bool)
        trig = int((~mask).sum())
    elif var_name == "M3_TM_BadSoft6":
        tb = df["tm_bad_or_b2"].to_numpy(bool)
        trig = int(tb.sum())
        s = s - 6.0 * tb.astype(float)
    elif var_name == "M3_TM_BadHard":
        mask = ~df["tm_bad_or_b2"].to_numpy(bool)
        trig = int((~mask).sum())
    elif var_name == "M3_TM_3CharHard":
        mask = ~df["tm_3char_cold"].to_numpy(bool)
        trig = int((~mask).sum())
    elif var_name == "M3_TM_GoodBoost3":
        tg = df["tm_good"].to_numpy(bool)
        trig = int(tg.sum())
        s = s + 3.0 * tg.astype(float)
    elif var_name == "M4_ZSXQ_Clean":
        s = df["score_uni_m4clean"].to_numpy(float).copy()
        trig = int(df["m4_is_collision"].sum())
    else:
        raise ValueError(var_name)

    f = df[(s >= thr_uni) & mask].copy()
    f["_sc_var"] = s[(s >= thr_uni) & mask]
    out = pd.DataFrame({
        "dt": f["dt"], "exit_dt": f["ed_use"], "hhmm": 925, "c6": f["c6"],
        "name": f["name"], "ret_gross": (1.0 + f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": f["_sc_var"], "tie_bps": f["tie_bps"],
        "buy_ao": f["adj_open"], "leg": leg,
        "prev_float_mv_yi": f["prev_float_mv_yi"], "prev_zt_cnt_20d": f["prev_zt_cnt_20d"],
    })
    out = out.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    return out.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True), trig


VARIANTS = [
    "BASE",
    "M1_Soft5", "M1_Soft8", "M1_Soft10", "M1_Hard",
    "M2_CrowdPen35", "M2_CrowdPen60", "M2_CrowdHard", "M2_ActPM3", "M2_ActPM5", "M2_Combo",
    "M3_B1_Soft4", "M3_B1_Hard", "M3_B2_Soft6", "M3_B2_Hard",
    "M3_TM_BadSoft6", "M3_TM_BadHard", "M3_TM_3CharHard", "M3_TM_GoodBoost3",
    "M4_ZSXQ_Clean",
]

LEG_TO_SID = {
    "L4_V11_DeepOpen": "s_20cm_l4_v11",
    "L2_Inst": "s_20cm_l2_inst",
    "L1_LowOpen": "s_20cm_l1_lowopen",
}


def _extract_epoch_row(ev: dict[str, Any], ep: str) -> dict[str, Any]:
    e = ev[ep]
    ew = e["daily_ew"]
    return {
        "n": int(e["n"]), "wr_pct": float(e["wr_pct"]),
        "avg_30bps_pct": float(e["avg_30bps_pct"]), "avg_80bps_pct": float(e["avg_80bps_pct"]),
        "ex3_pct": float(e["ex3_pct"]), "nav": float(e["nav"]), "nav_80bps": float(e["nav_80bps"]),
        "mdd_pct": float(e["mdd_pct"]), "calmar": float(e["calmar"]),
        "csi300_excess_pp": float(e["csi300_excess_pp"]),
        "daily_ew_mean_pct": float(ew["mean_pct"]), "daily_ew_ex3_pct": float(ew["ex3_pct"]),
        "daily_ew_wr_pct": float(ew["wr_pct"]), "daily_ew_n": int(ew["n"]),
    }


def _check_pass_both_epochs(base_res: dict[str, Any], var_res: dict[str, Any]) -> bool:
    """Strict GO criterion: beats or matches baseline on BOTH DEV_2025 AND OOS_2026 in NAV & avg_30bps & ex3 (with real change)."""
    d0, o0 = base_res["dev_2025"], base_res["oos_2026"]
    d1, o1 = var_res["dev_2025"], var_res["oos_2026"]
    changed = (d1["nav"] != d0["nav"]) or (o1["nav"] != o0["nav"]) or (d1["n"] != d0["n"]) or (o1["n"] != o0["n"])
    if not changed:
        return False
    dev_ok = (d1["nav"] >= d0["nav"] * 1.001) and (d1["avg_30bps_pct"] >= d0["avg_30bps_pct"] - 0.05) and (d1["ex3_pct"] >= d0["ex3_pct"] - 0.05)
    oos_ok = (o1["nav"] >= o0["nav"] * 1.001) and (o1["avg_30bps_pct"] >= o0["avg_30bps_pct"] - 0.05) and (o1["ex3_pct"] >= o0["ex3_pct"] - 0.05)
    return bool(dev_ok and oos_ok)


def run_pure_s41_and_pert_check(
    passing_specs: dict[str, str],
    leg_feat_dfs: dict[str, pd.DataFrame],
    d: dict[str, Any],
    ns: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """Verify Pure S4.1 (retired old '20cm' stripped!) + 50x +-10% joint perturbation on passing leg mechanisms."""
    import _yf_data_lib as ydl
    import _yf_metrics_lib as yml
    import _yf_sim_engine as yse
    import _sim_eval_lib as sel

    assets = ydl.load_all_assets()
    # Strip retired old "20cm" from ra_full & tf_base in-memory to enforce Pure S4.1!
    for fm in ("030", "080"):
        blk = assets["ra_full"]["vp_v232"]["pools_by_fee"][fm]
        blk["pool6"] = blk["pool6"][blk["pool6"]["strategy"] != "20cm"].copy()
        blk["ut_df"] = blk["ut_df"][blk["ut_df"]["strategy"] != "20cm"].copy()
    assets["tf_base_030"]["20cm"] = []
    assets["tf_base_080"]["20cm"] = []

    def _build_recs(mod_map: dict[str, str], p_mult: np.ndarray | None = None, thr_uni: float = 70.0) -> dict[str, list[dict[str, Any]]]:
        frames = []
        for lg in ("L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"):
            vn = mod_map.get(lg, "BASE")
            if p_mult is None and vn == "BASE":
                df_l = leg_feat_dfs[lg]
            elif p_mult is None:
                df_l = leg_feat_dfs[lg]
            else:
                raw_l = build_raw_leg_df(d, ns, lg, p_mult=p_mult)
                df_l = raw_l.merge(
                    leg_feat_dfs[lg][["dt", "c6", "w2c_cont", "w2c_hard", "full_fc", "pm1_nh", "crowd350_zero_pm", "act_sizable", "b1_250", "b2_clean", "tm_good", "tm_bad_or_b2", "tm_3char_cold", "m4_is_collision", "score_uni_m4clean"]].drop_duplicates(["dt", "c6"]),
                    on=["dt", "c6"], how="left",
                )
                df_l["score_uni_m4clean"] = np.where(df_l["m4_is_collision"].fillna(False), df_l["score_uni_m4clean"].fillna(df_l["score_uni"]), df_l["score_uni"])
            cands, _ = apply_mechanism_variant(df_l, lg, vn, thr_uni=thr_uni)
            frames.append(cands)
        uni = pd.concat(frames, ignore_index=True)
        uni = uni.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
        uni = uni.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)

        out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
        d20 = assets["d20"]
        for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
            recs = []
            for r in uni.itertuples(index=False):
                bd, c6, leg = str(r.dt)[:10], str(r.c6).zfill(6), str(r.leg)
                dc = d20.get(c6)
                if dc is None or bd not in dc["d2i"]:
                    continue
                b0 = dc["d2i"][bd]
                if leg == "L4_V11_DeepOpen":
                    ex = ydl.sim_v11_4branch_exact(dc, bd, assets["mkt_risk_full"], assets["stk_inst_full"], c6, fee=fee)
                    br, is_b2 = ex["branch"], ex["is_b2"]
                elif leg == "L1_LowOpen":
                    prev_c = float(dc["close"][b0 - 1]) if b0 > 0 else float(dc["open"][b0])
                    op_r = float(dc["open"][b0]) / prev_c - 1.0 if prev_c > 0 else 0.0
                    if -0.10 <= op_r <= -0.03:
                        ex = ydl.sim_v11_4branch_exact(dc, bd, assets["mkt_risk_full"], assets["stk_inst_full"], c6, fee=fee)
                        br, is_b2 = ex["branch"], ex["is_b2"]
                    else:
                        ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                        br, is_b2 = "Simple2", False
                else:
                    ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                    br, is_b2 = "Simple2", False
                if not np.isfinite(ex["net_ret"]):
                    continue
                recs.append({
                    "buy_date": bd, "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
                    "exit_hhmm": int(ex["exit_hhmm"]), "code6": c6, "name": str(r.name),
                    "strategy": "20cm_tail", "tier": leg, "leg": leg, "score": float(r.score),
                    "net_ret": float(ex["net_ret"]), "is_untrig": False,
                    "mtm_pairs_json": json.dumps(ex["mtm"]), "tie_amt_bps": float(r.tie_bps),
                    "v11_branch": br, "is_b2_multiday": bool(is_b2), "d1_is_zt": bool(dc["is_zt"][b0]),
                })
            out[fm] = recs
        return out

    # Pure S4.1 baseline vs Pure S4.1 + passing mechanisms
    r_m0 = yse.run_unified_s4_yield_sim(assets, "030", None, "none", "any_s4", True)
    r_m0_80 = yse.run_unified_s4_yield_sim(assets, "080", None, "none", "any_s4", True)
    ev_m0 = yml.eval_sim_dual_epochs("Pure_S4_No20cm", r_m0, r_m0_80, None)
    m0_oos_30 = float(ev_m0["OOS_2026"]["slot"]["nav"])
    m0_oos_80 = float(ev_m0["OOS_2026"]["slot"]["nav_80bps"])

    out_s41: dict[str, Any] = {"Pure_S4_No20cm": {"DEV_2025": ev_m0["DEV_2025"]["slot"], "OOS_2026": ev_m0["OOS_2026"]["slot"]}}
    configs = [("Pure_S41_BASE", {})]
    if passing_specs:
        configs.append(("Pure_S41_PASSING", passing_specs))
    for nm, mmap in configs:
        rt = _build_recs(mmap)
        s3 = yse.run_unified_s4_yield_sim(assets, "030", rt["030"], "keep_zt", "925_only", True)
        s8 = yse.run_unified_s4_yield_sim(assets, "080", rt["080"], "keep_zt", "925_only", True)
        ev = yml.eval_sim_dual_epochs(nm, s3, s8, None)

        # 50x perturbation
        rng = np.random.default_rng(20261204)
        nav30s, nav80s, beat30, beat80 = [], [], 0, 0
        for _ in range(50):
            pm = rng.uniform(0.90, 1.10, size=8)
            tv = 70.0 * float(rng.uniform(0.97, 1.03))
            rp = _build_recs(mmap, p_mult=pm, thr_uni=tv)
            sp3 = yse.run_unified_s4_yield_sim(assets, "030", rp["030"], "keep_zt", "925_only", True)
            sp8 = yse.run_unified_s4_yield_sim(assets, "080", rp["080"], "keep_zt", "925_only", True)
            ep = yml.eval_sim_dual_epochs("p", sp3, sp8, None)
            n30 = float(ep["OOS_2026"]["slot"]["nav"])
            n80 = float(ep["OOS_2026"]["slot"]["nav_80bps"])
            nav30s.append(n30); nav80s.append(n80)
            if n30 > m0_oos_30: beat30 += 1
            if n80 > m0_oos_80: beat80 += 1
        out_s41[nm] = {
            "DEV_2025": ev["DEV_2025"]["slot"], "OOS_2026": ev["OOS_2026"]["slot"],
            "pert_50x": {
                "beat_m0_oos_30": f"{beat30}/50 ({beat30*2}%)",
                "beat_m0_oos_80": f"{beat80}/50 ({beat80*2}%)",
                "oos_nav30_med": round(float(np.median(nav30s)), 2),
                "oos_nav30_p10": round(float(np.percentile(nav30s, 10)), 2),
                "oos_nav80_med": round(float(np.median(nav80s)), 2),
            },
        }
    return out_s41


def main() -> None:
    t0 = time.time()
    print("[Step 1] Loading PIT 20cm data & asserting zero lookahead...", flush=True)
    d, ns, adjc, all_dts, pit_info = alib.load_and_verify_pit_data()
    pool20_c6 = set(d["l1"]["c6"]) | set(d["l2_all"]["c6"]) | set(d["l4"]["c6"])

    print("[Step 1.1] Running M4 ZSXQ Generic-Name Keyword-Collision Audit...", flush=True)
    m4_df = amf.audit_zsxq_keyword_collisions(pool20_c6)
    m4_df.to_csv(OUT_DIR / "m4_collision_audit.csv", index=False)
    collision_set = set(m4_df["code6"].astype(str).str.zfill(6))
    print(f"  Flagged {len(m4_df)} ZSXQ collision stocks ({int(m4_df['in_audit_pool'].sum())} in 20cm pool).", flush=True)

    rows_csv: list[dict[str, Any]] = []
    results_json: dict[str, Any] = {"pit_info": pit_info, "legs": {}}
    leg_feat_dfs: dict[str, pd.DataFrame] = {}
    passing_specs: dict[str, str] = {}

    for leg in ("L4_V11_DeepOpen", "L2_Inst", "L1_LowOpen"):
        print(f"\n[Step 1.2] Building T-1 PIT features & testing M1..M4 independently on {leg}...", flush=True)
        raw_df = build_raw_leg_df(d, ns, leg)
        feat_df = attach_features_to_leg(raw_df, collision_set, ns, leg)
        leg_feat_dfs[leg] = feat_df

        base_cands, _ = apply_mechanism_variant(feat_df, leg, "BASE")
        base_ev = alib.eval_standalone_d15(base_cands, d, adjc, all_dts, n_slots=1, sim_mode="fifo")
        base_summary = {"dev_2025": _extract_epoch_row(base_ev, "dev_2025"), "oos_2026": _extract_epoch_row(base_ev, "oos_2026")}

        leg_vars: dict[str, Any] = {}
        best_pass_name = None
        best_pass_score = -1e9
        for vn in VARIANTS:
            cands, trig = apply_mechanism_variant(feat_df, leg, vn)
            ev = alib.eval_standalone_d15(cands, d, adjc, all_dts, n_slots=1, sim_mode="fifo")
            d25 = _extract_epoch_row(ev, "dev_2025")
            o26 = _extract_epoch_row(ev, "oos_2026")
            diff_dev = alib.compute_refill_diff(base_ev["dev_2025"]["_picked"], ev["dev_2025"]["_picked"], feat_df)
            diff_oos = alib.compute_refill_diff(base_ev["oos_2026"]["_picked"], ev["oos_2026"]["_picked"], feat_df)
            is_pass = False if vn == "BASE" else _check_pass_both_epochs(base_summary, {"dev_2025": d25, "oos_2026": o26})
            verdict = "BASE" if vn == "BASE" else ("GO" if is_pass else "NO-GO")
            if is_pass:
                comb_gain = (d25["nav"] / base_summary["dev_2025"]["nav"] - 1.0) + (o26["nav"] / base_summary["oos_2026"]["nav"] - 1.0)
                if comb_gain > best_pass_score:
                    best_pass_score = comb_gain
                    best_pass_name = vn

            rec = {
                "leg": leg, "sid": LEG_TO_SID[leg], "variant": vn, "verdict": verdict,
                "trig_raw": trig,
                "dev_drop_refill": f"-{diff_dev['dropped_n']}/+{diff_dev['refilled_n']}",
                "oos_drop_refill": f"-{diff_oos['dropped_n']}/+{diff_oos['refilled_n']}",
                "dev_2025": d25, "oos_2026": o26,
                "refill_dev": {k: diff_dev[k] for k in ("dropped_n", "refilled_n", "dropped_mean_pct", "refilled_mean_pct")},
                "refill_oos": {k: diff_oos[k] for k in ("dropped_n", "refilled_n", "dropped_mean_pct", "refilled_mean_pct")},
            }
            leg_vars[vn] = rec
            rows_csv.append({
                "leg": leg, "sid": LEG_TO_SID[leg], "variant": vn, "verdict": verdict, "trig_raw": trig,
                "dev_n": d25["n"], "dev_wr": d25["wr_pct"], "dev_30": d25["avg_30bps_pct"], "dev_80": d25["avg_80bps_pct"],
                "dev_ex3": d25["ex3_pct"], "dev_ew": d25["daily_ew_mean_pct"], "dev_nav": d25["nav"],
                "dev_mdd": d25["mdd_pct"], "dev_cal": d25["calmar"], "dev_diff": rec["dev_drop_refill"],
                "oos_n": o26["n"], "oos_wr": o26["wr_pct"], "oos_30": o26["avg_30bps_pct"], "oos_80": o26["avg_80bps_pct"],
                "oos_ex3": o26["ex3_pct"], "oos_ew": o26["daily_ew_mean_pct"], "oos_nav": o26["nav"],
                "oos_mdd": o26["mdd_pct"], "oos_cal": o26["calmar"], "oos_diff": rec["oos_drop_refill"],
            })
            print(
                f"  {vn:18s} [{verdict:5s}] trig={trig:3d}"
                f" | DEV: n={d25['n']:3d} nav={d25['nav']:6.3f}x avg={d25['avg_30bps_pct']:5.2f}% ex3={d25['ex3_pct']:5.2f}% ({rec['dev_drop_refill']})"
                f" | OOS: n={o26['n']:3d} nav={o26['nav']:6.3f}x avg={o26['avg_30bps_pct']:5.2f}% ex3={o26['ex3_pct']:5.2f}% ({rec['oos_drop_refill']})",
                flush=True,
            )
        if best_pass_name:
            passing_specs[leg] = best_pass_name
        results_json["legs"][leg] = leg_vars

    print(f"\n[Step 1.3] Pure S4.1 + 50x perturbation check (passing_specs={passing_specs})...", flush=True)
    results_json["pure_s41"] = run_pure_s41_and_pert_check(passing_specs, leg_feat_dfs, d, ns)

    pd.DataFrame(rows_csv).to_csv(OUT_DIR / "20cm_legs_audit.csv", index=False)
    (OUT_DIR / "20cm_legs_audit.json").write_text(json.dumps(results_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Step 1 DONE in {time.time()-t0:.1f}s] Saved 20cm_legs_audit.csv/json & m4_collision_audit.csv", flush=True)


if __name__ == "__main__":
    main()
