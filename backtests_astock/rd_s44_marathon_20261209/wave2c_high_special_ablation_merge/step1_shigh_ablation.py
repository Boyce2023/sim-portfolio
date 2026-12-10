#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_shigh_ablation.py — Exact LOO factor ablation, veto audit & local replacements for s_high (2022-2026)."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2c_lib as w2c  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


FACTORS_22 = [
    "f_brk_r10", "f_n_zt", "f_csi5", "f_d1_op", "f_op2", "f_d0_tight",
    "f_pelo_dom", "f_lh1", "f_in1", "f_price", "f_turn_boards", "f_deep_dip",
    "f_lock_fmcap", "f_qu1", "f_kpl_hist", "f_kpl_theme", "f_top_locked",
    "f_lh_heavy", "f_net_pos", "f_day_surf", "f_early_seal", "f_tech",
]


def compute_factor_breakdown(r: pd.Series) -> dict[str, int]:
    """Return exact 22 integer factor contributions matching V5.1 production scorecard."""
    return {
        "f_brk_r10": 12 if r["brk_r10"] >= 0.20 else -8,
        "f_n_zt": 10 if r["n_zt"] < 70 else (-10 if r["n_zt"] >= 95 else 0),
        "f_csi5": 8 if r["csi5"] >= -0.005 else (-10 if r["csi5"] < -0.025 else 0),
        "f_d1_op": 8 if r["d1_op"] < 0.0 else 0,
        "f_op2": 8 if r["op2"] < 0.0 else (6 if 0.0 <= r["op2"] <= 0.025 else 0),
        "f_d0_tight": 6 if (r["obc"] == 0 and r["d0_tight"] >= 35.0) else 0,
        "f_pelo_dom": 6 if (r["pelo"] < 135.0 and (not r["dom"])) else 0,
        "f_lh1": 6 if r["lh1"] == 0 else (-10 if r["lh1"] == 2 else 0),
        "f_in1": -6 if r["in1"] >= 1 else 0,
        "f_price": 5 if r["low_price_le20"] else (-10 if r["high_price_gt35"] else 0),
        "f_turn_boards": 5 if r["turn_boards_ge4"] else (-5 if r["turn_boards_cnt"] <= 2 else 0),
        "f_deep_dip": 5 if r["d1_deep_dip_le6"] else 0,
        "f_lock_fmcap": 6 if ((r["lock"] >= 45.0) or (r["fmcap"] >= 45.0)) else -6,
        "f_qu1": 4 if (r["qu1"] >= 1 and r["lh1"] <= 1) else 0,
        "f_kpl_hist": 6 if r["kpl_hist_1y_has_ge5"] else (3 if r["kpl_hist_3y_has_ge5"] else 0),
        "f_kpl_theme": 3 if r["kpl_old_stock_old_theme"] else (-5 if r["kpl_old_stock_new_theme"] else 0),
        "f_top_locked": 5 if r["lhb_d0_top_locked"] else 0,
        "f_lh_heavy": -10 if r["lhb_d1_lhasa_heavy"] else 0,
        "f_net_pos": -5 if r["lhb_d1_net_positive"] else 0,
        "f_day_surf": -6 if r["lhb_d0_day_surf_buy"] else 0,
        "f_early_seal": -5 if r["kpl_d0_seal_early_0935"] else 0,
        "f_tech": -4 if r["kpl_reason_tech"] else 0,
    }


def build_shigh_master(px_b: dict[str, Any], lu_5m: dict[tuple[str, str], np.ndarray], cal_5y: list[str]) -> pd.DataFrame:
    pf = pickle.load(open(w2c.SIM / "backtests_astock/rd_v231_theme_upgrade_20261203/_cache/pit_features_full.pkl", "rb"))
    hv = pf["high_v5_119"].copy()
    hv["code6"] = hv["code"].astype(str).str.zfill(6)
    hv["sig_date"] = hv["d1"].astype(str).str[:10]
    hv["buy_date"] = hv["buy_date"].astype(str).str[:10]

    pairs = list(zip(hv["sig_date"], hv["code6"]))
    abn_df = w1c.compute_pit_abn_for_pairs(pairs)
    hv = hv.merge(abn_df, on=["sig_date", "code6"], how="left")

    # Compute exact PIT real_turn_pct from stock_flow_chip_pit
    sfc = pd.read_parquet(w2c.SFC_PQ, columns=["date", "code6", "amt_yi", "turn_pct", "real_free_mcap_yi", "lock_top10_pct"])
    sfc["sig_date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].isin(set(hv["code6"])) & sfc["sig_date"].isin(set(hv["sig_date"]))].drop_duplicates(["sig_date", "code6"])
    hv = hv.merge(sfc[["sig_date", "code6", "amt_yi", "turn_pct", "real_free_mcap_yi", "lock_top10_pct"]], on=["sig_date", "code6"], how="left")
    hv["real_turn_pct"] = np.where(
        hv["real_free_mcap_yi"].fillna(0) > 0,
        hv["amt_yi"] / hv["real_free_mcap_yi"] * 100.0,
        hv["d1_to"] / np.maximum(0.05, 1.0 - hv["lock"].fillna(38.0) / 100.0),
    )
    return hv


def attach_shigh_sim(hv: pd.DataFrame, px_b: dict[str, Any], lu_5m: dict[tuple[str, str], np.ndarray], cal_5y: list[str]) -> pd.DataFrame:
    cal_set = set(cal_5y)
    rows = []
    for idx, r in hv.iterrows():
        bd_dict = compute_factor_breakdown(r)
        sim = w2c.sim_shigh_candidate(r["code6"], r["buy_date"], float(r["op2"]), px_b, lu_5m, cal_set=cal_set)
        rec = dict(r)
        rec.update(bd_dict)
        rec["base_v51"] = 60 + sum(bd_dict.values())
        if sim is None:
            rec["sim_ok"] = False
        else:
            rec["sim_ok"] = True
            rec.update(sim)
        rows.append(rec)
    out = pd.DataFrame(rows)
    out["tie_amt_bps"] = out["amt_yi"].fillna(10.0)
    return out


def make_shigh_records(
    df: pd.DataFrame,
    thr: float = 88.0,
    drop_factors: list[str] | None = None,
    use_us_veto: bool = True,
    use_early_veto: bool = True,
    use_sreg_veto: bool = True,
    use_tox_veto: bool = True,
    use_exreg5_veto: bool = True,
    use_lh1_veto: bool = True,
    turn_mode: str = "nom_le35",  # nom_le35 | real_le45/50/55/60/65/70 | none
    reg_risk_bonus: int = 0,
    sweet_bonus: int = 6,
    use_a3_a4: bool = False,
) -> pd.DataFrame:
    d = df[df["sim_ok"]].copy()
    sc = d["base_v51"].to_numpy(float).copy()
    if drop_factors:
        for f in drop_factors:
            sc -= d[f].to_numpy(float)
    if reg_risk_bonus != 0:
        sc += np.where(d["reg_risk_10d"].fillna(0).to_numpy(float) > 0, float(reg_risk_bonus), 0.0)
    if sweet_bonus != 0:
        # Apply M1 sweet bonus ONLY to candidates already >= thr (matching V23.1)
        sc = np.where((sc >= thr) & d["in_pion_sweet"].fillna(False).to_numpy(bool), sc + float(sweet_bonus), sc)

    veto = (d["op2"] > 0.045) | (d["op2"] < -0.065)
    if use_sreg_veto:
        veto |= d["s_reg"].fillna(False).astype(bool)
    if use_tox_veto:
        veto |= d["tox"].fillna(False).astype(bool)
    if use_exreg5_veto:
        veto |= d["ex_reg5"].fillna(0) >= 2
    if use_lh1_veto:
        veto |= d["lh1"].fillna(0) >= 3
    if use_us_veto:
        veto |= d["us_drop_veto"].fillna(False).astype(bool)
    if use_early_veto:
        veto |= d["early_launch_veto"].fillna(False).astype(bool)
    if turn_mode == "nom_le35":
        veto |= d["d1_to"] > 35.0
    elif turn_mode.startswith("real_le"):
        cap = float(turn_mode.replace("real_le", ""))
        veto |= d["real_turn_pct"] > cap
    if use_a3_a4:
        veto |= (d["space_10d100_t1"].fillna(100.0) <= 0.0) | (d["space_30d200_t1"].fillna(200.0) <= 15.0)
    veto |= d["zdjk_active"].fillna(False).astype(bool) | (d["reg_letter_10d"].fillna(0) > 0)

    sel = d[(~veto) & (sc >= thr)].copy()
    sel["score"] = sc[(~veto) & (sc >= thr)]
    sel["sid"] = "s_high"
    sel["strategy"] = "high"
    sel["tier"] = np.where(sel["score"] >= 96.0, "high_S(>=96)", "high_A(88-95)")
    return sel


def to_s43_records(sel: pd.DataFrame, fee_tag: str) -> pd.DataFrame:
    if sel.empty:
        return pd.DataFrame()
    rows = []
    for r in sel.itertuples(index=False):
        mtm = getattr(r, f"mtm_{fee_tag}")
        nr = float(getattr(r, f"net_ret_{fee_tag}"))
        rows.append({
            "buy_date": r.buy_date, "buy_hhmm": int(r.buy_hhmm), "exit_date": r.exit_date,
            "exit_hhmm": int(r.exit_hhmm), "code6": r.code6, "name": r.name,
            "strategy": "high", "tier": r.tier, "score": float(r.score),
            "net_ret": nr, "is_untrig": bool(r.is_untrig),
            "mtm_pairs_json": json.dumps(mtm), "prio": 2.0,
            "t0_date": r.sig_date, "legs_json": None, "tie_amt_bps": float(r.tie_amt_bps),
            "exit_reason": "shigh_sim", "dt_deferred": False, "open_pct": float(r.op2 * 100.0),
            "is_open_mtm": False, "leg_details": None, "sid": "s_high",
            "leg": "s_high", "v11_branch": "shigh_sim", "is_b2_multiday": False, "d1_is_zt": False,
            "space_10d100_t1": float(r.space_10d100_t1) if pd.notna(r.space_10d100_t1) else 100.0,
            "space_30d200_t1": float(r.space_30d200_t1) if pd.notna(r.space_30d200_t1) else 200.0,
            "reg_risk_10d": int(r.reg_risk_10d) if pd.notna(r.reg_risk_10d) else 0,
            "reg_letter_10d": int(r.reg_letter_10d) if pd.notna(r.reg_letter_10d) else 0,
            "halt_10d": int(r.halt_10d) if pd.notna(r.halt_10d) else 0,
            "zdjk_active": bool(r.zdjk_active) if pd.notna(r.zdjk_active) else False,
            "zdjk_json_same_dt": bool(r.zdjk_json_same_dt) if pd.notna(r.zdjk_json_same_dt) else False,
            "sig_date": r.sig_date, "mkt_ice_3d_max": 0,
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    bundle = w2c.load_s43_base_bundle()
    px_b = pickle.load(open(w2c.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    lu_5m = w2c.load_5m_lookup()
    cal_5y = sorted([d for d in px_b["sh_map"].keys() if "2022-01-04" <= d <= "2026-12-03"])
    hs_map, _, _ = w2c.hdc.load_hs300_nav()

    hv = build_shigh_master(px_b, lu_5m, cal_5y)
    hv_sim = attach_shigh_sim(hv, px_b, lu_5m, cal_5y)
    hv_sim.to_pickle(w2c.CACHE_DIR / "shigh_119_sim.pkl")

    # 1. Verify exact baseline parity vs df80_9['s_high'] (41 rows)
    base_sel = make_shigh_records(hv_sim)
    print(f"[Parity Check] base_sel rows={len(base_sel)} (expect 41), untriggered={int(base_sel['is_untrig'].sum())}")

    # 2. LOO 22 factors + Veto ablations + Local replacements (5Y standalone CB=True & CB=False)
    specs: list[tuple[str, dict[str, Any]]] = [("00_BASE_V51_V231", {})]
    for f in FACTORS_22:
        specs.append((f"LOO_drop_{f}", {"drop_factors": [f]}))
    specs += [
        ("VETO_drop_us_drop", {"use_us_veto": False}),
        ("VETO_drop_early_launch", {"use_early_veto": False}),
        ("VETO_drop_both_v231_veto", {"use_us_veto": False, "use_early_veto": False}),
        ("VETO_drop_exreg5", {"use_exreg5_veto": False}),
        ("VETO_drop_lh1_ge3", {"use_lh1_veto": False}),
        ("VETO_drop_tox", {"use_tox_veto": False}),
        ("VETO_add_A3A4", {"use_a3_a4": True}),
        ("TURN_real_le45", {"turn_mode": "real_le45"}),
        ("TURN_real_le50", {"turn_mode": "real_le50"}),
        ("TURN_real_le55", {"turn_mode": "real_le55"}),
        ("TURN_real_le60", {"turn_mode": "real_le60"}),
        ("TURN_real_le65", {"turn_mode": "real_le65"}),
        ("TURN_real_le70", {"turn_mode": "real_le70"}),
        ("TURN_real_le75", {"turn_mode": "real_le75"}),
        ("TURN_none", {"turn_mode": "none"}),
        ("THR_84", {"thr": 84.0}),
        ("THR_92", {"thr": 92.0}),
        ("THR_96", {"thr": 96.0}),
        ("THR_97", {"thr": 97.0}),
        ("REG_bonus_p4", {"reg_risk_bonus": 4}),
        ("REG_bonus_p6", {"reg_risk_bonus": 6}),
        ("REG_bonus_p8", {"reg_risk_bonus": 8}),
        ("REG_bonus_p10", {"reg_risk_bonus": 10}),
        ("SWEET_drop", {"sweet_bonus": 0}),
    ]

    st_rows = []
    for nm, kw in specs:
        sel = make_shigh_records(hv_sim, **kw)
        for cb in (True, False):
            r30, r80 = w2c.run_single_slot_5y(sel, cal_5y, hs_map, use_cb=cb)
            st_rows.extend(w2c.eval_5y_periods(r30, r80, f"{nm}__CB{int(cb)}"))
    st_df = pd.DataFrame(st_rows)
    st_df.to_csv(w2c.OUT_DIR / "step1_shigh_ablation_5y.csv", index=False)
    print(f"[Saved step1_shigh_ablation_5y.csv] elapsed={time.time()-t0:.1f}s")

    # 3. Also test promising local replacements & combinations on 5Y + S4.3 Dual Baselines
    combos: list[tuple[str, dict[str, Any]]] = [
        ("00_PIT_BASE", {}),
        ("C1_RegRisk_p6", {"reg_risk_bonus": 6}),
        ("C2_RegRisk_p8", {"reg_risk_bonus": 8}),
        ("C3_RealTurn_le55", {"turn_mode": "real_le55"}),
        ("C4_RealTurn_le60", {"turn_mode": "real_le60"}),
        ("C5_RealTurn_le65", {"turn_mode": "real_le65"}),
        ("C6_RealTurn_le70", {"turn_mode": "real_le70"}),
        ("C7_RealTurn_none", {"turn_mode": "none"}),
        ("C8_RealTurn65_RegRisk6", {"turn_mode": "real_le65", "reg_risk_bonus": 6}),
        ("C9_RealTurn70_RegRisk6", {"turn_mode": "real_le70", "reg_risk_bonus": 6}),
        ("C10_DropUsDropVeto", {"use_us_veto": False}),
        ("C11_DropEarlyVeto", {"use_early_veto": False}),
        ("C12_Thr97", {"thr": 97.0}),
        ("C13_Thr96", {"thr": 96.0}),
    ]
    # Check IS-negative penalty factors in LOO -> test dropping worst penalties
    is_base = st_df[(st_df["scheme"] == "00_BASE_V51_V231__CB1") & (st_df["window"] == "IS_22_25")].iloc[0]["nav80_x"]
    is_loo = st_df[(st_df["scheme"].str.startswith("LOO_drop_")) & (st_df["scheme"].str.endswith("__CB1")) & (st_df["window"] == "IS_22_25")].copy()
    is_loo["gain"] = is_loo["nav80_x"] - is_base
    bad_pen = [
        s.replace("LOO_drop_", "").replace("__CB1", "")
        for s, g in zip(is_loo["scheme"], is_loo["gain"])
        if g > 0.05 and any(k in s for k in ("in1", "lh_heavy", "net_pos", "day_surf", "early_seal", "tech", "kpl_theme"))
    ]
    if bad_pen:
        combos.append(("C14_DropISBadPenalties", {"drop_factors": bad_pen}))
        combos.append(("C15_DropISBadPen_Reg6_Real65", {"drop_factors": bad_pen, "reg_risk_bonus": 6, "turn_mode": "real_le65"}))
        combos.append(("C16_DropISBadPen_DropUs_Reg6", {"drop_factors": bad_pen, "use_us_veto": False, "reg_risk_bonus": 6}))
    print(f"[IS-selected bad penalties to test drop]: {bad_pen}")

    # Evaluate combos in 5Y standalone & S4.3 dual baselines
    combo_5y, s43_rows = [], []
    for nm, kw in combos:
        sel = make_shigh_records(hv_sim, **kw)
        for cb in (True, False):
            r30, r80 = w2c.run_single_slot_5y(sel, cal_5y, hs_map, use_cb=cb)
            combo_5y.extend(w2c.eval_5y_periods(r30, r80, f"{nm}__CB{int(cb)}"))

    for scope in ("live_9", "live_t0", "w1_9", "w1_t0"):
        b30, b80, pmap = bundle[scope]
        rk = s2b.make_custom_rank_key(pmap, "s4_default", None)
        r30_o, r80_o = s2b.run_9strat_slot_sim(bundle["assets"], b30, b80, rk, "2025-01-02", "2026-12-03")
        s43_rows.append(w2c.eval_s43_curve(r30_o, r80_o, scope, "00_ORIG_S43"))

        b30_no_h = b30[b30["sid"] != "s_high"].copy()
        b80_no_h = b80[b80["sid"] != "s_high"].copy()
        for nm, kw in combos:
            sel = make_shigh_records(hv_sim, **kw)
            h30 = to_s43_records(sel, "030")
            h80 = to_s43_records(sel, "080")
            d30 = pd.concat([b30_no_h, h30], ignore_index=True)
            d80 = pd.concat([b80_no_h, h80], ignore_index=True)
            r30, r80 = s2b.run_9strat_slot_sim(bundle["assets"], d30, d80, rk, "2025-01-02", "2026-12-03")
            s43_rows.append(w2c.eval_s43_curve(r30, r80, scope, nm, {"sh_n": int((r80["tdf"]["sid"] == "s_high").sum())}))

    pd.DataFrame(combo_5y).to_csv(w2c.OUT_DIR / "step1_shigh_combos_5y.csv", index=False)
    pd.DataFrame(s43_rows).to_csv(w2c.OUT_DIR / "step1_shigh_s43_dual.csv", index=False)
    print(f"[step1 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
