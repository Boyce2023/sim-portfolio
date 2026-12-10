#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t2_common.py — Shared Wave 5B Forward-Mirror & Decay Curve utilities for Track 2."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

T2_DIR = Path(__file__).resolve().parent
SIM = T2_DIR.parent.parent.parent
MAR = SIM / "backtests_astock/rd_s44_marathon_20261209"
W5B_DIR = MAR / "wave5b_forward_mirror_audit"
W4A_DIR = MAR / "wave4a_s44_final_showdown"
W2C_DIR = MAR / "wave2c_high_special_ablation_merge"
W1C_DIR = MAR / "wave1c_abn_and_s4_refine"
HD_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"

for _p in (W5B_DIR, W4A_DIR, W2C_DIR, W1C_DIR, HD_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _fm_pit_audit as pa  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import run_wave5b_audit as w5b  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402


def load_w5b_context() -> dict[str, Any]:
    """Load full Wave 5B assets, enriched M2(21-24) and M3(25-26) pools, and exact baselines."""
    raw_pit = pa.recompute_causal_sfc_tables()
    zd_df = pa.load_zdjk_records()
    zdjk_fn = pa.make_strict_zdjk_checker(zd_df)
    comp = wb.load_w4a_bundle()
    assets = comp["assets"]
    cal_all = raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    enr_dfs = pa.enrich_missing_pit_features(
        [
            comp["pack"]["d30_9"], comp["pack"]["d80_9"],
            pd.DataFrame(comp["o34_d"][0]), pd.DataFrame(comp["o34_d"][1]),
            pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1]),
        ],
        prev_all, raw_pit["ice_3d_max"],
    )
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr_dfs[0], enr_dfs[1]
    comp["o34_d"] = (enr_dfs[2].to_dict("records"), enr_dfs[3].to_dict("records"))
    comp["o45_h"] = (enr_dfs[4].to_dict("records"), enr_dfs[5].to_dict("records"))

    cfg_m2 = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
    cfg_m3 = wb.cfg_full(s6_u5_abn12_p14=False)
    cal_9s = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    cal_l2 = [d for d in assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
    cal_f2 = [d for d in cal_all if "2025-01-02" <= d <= "2026-12-03"]

    d30_m2, pm2, sp2 = w5b._build_2124_df(comp, cfg_m2, "030", "2021-11-16")
    d80_m2, _, _ = w5b._build_2124_df(comp, cfg_m2, "080", "2021-11-16")
    d30_m3, pm3, sp3 = wb.build_step_dfs(comp, cfg_m3, "TrackB_Tier0_SZ", "030")
    d80_m3, _, _ = wb.build_step_dfs(comp, cfg_m3, "TrackB_Tier0_SZ", "080")

    rk2 = s2b.make_custom_rank_key(pm2, "s4_default", sp2)
    rk3 = s2b.make_custom_rank_key(pm3, "s4_default", sp3)
    r30_m2 = fe.run_daybyday_forward_mirror(assets, d30_m2, rk2, cal_9s, prev_all, raw_pit["hs300_map"], "030", ice_3d_map=raw_pit["ice_3d_max"])
    r80_m2 = fe.run_daybyday_forward_mirror(assets, d80_m2, rk2, cal_9s, prev_all, raw_pit["hs300_map"], "080", ice_3d_map=raw_pit["ice_3d_max"])
    r30_m3 = fe.run_daybyday_forward_mirror(assets, d30_m3, rk3, cal_l2, prev_all, raw_pit["hs300_map"], "030", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])
    r80_m3 = fe.run_daybyday_forward_mirror(assets, d80_m3, rk3, cal_l2, prev_all, raw_pit["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])

    return {
        "raw_pit": raw_pit, "zd_df": zd_df, "zdjk_fn": zdjk_fn, "comp": comp,
        "assets": assets, "cal_all": cal_all, "prev_all": prev_all,
        "cal_9s": cal_9s, "cal_l2": cal_l2, "cal_f2": cal_f2,
        "d30_m2": d30_m2, "d80_m2": d80_m2, "pm2": pm2, "sp2": sp2, "r30_m2": r30_m2, "r80_m2": r80_m2,
        "d30_m3": d30_m3, "d80_m3": d80_m3, "pm3": pm3, "sp3": sp3, "r30_m3": r30_m3, "r80_m3": r80_m3,
    }


def eval_w5b_variant(
    ctx: dict[str, Any],
    label: str,
    d30_m2: pd.DataFrame, d80_m2: pd.DataFrame,
    d30_m3: pd.DataFrame, d80_m3: pd.DataFrame,
    base_m2: tuple[pd.DataFrame, dict] | None = None,
    base_m3: tuple[pd.DataFrame, dict] | None = None,
    pm2: dict[str, float] | None = None, sp2: dict[str, float] | None = None,
    pm3: dict[str, float] | None = None, sp3: dict[str, float] | None = None,
    apply_u6_5ban_amt: bool = True,
    mkt_amt_lim: float = 2.2,
    do_strip: bool = True,
    target_sid: str | None = None,
) -> dict[str, Any]:
    """Run strict Wave 5B M2(21-24) and M3(25-26) + 2026 OOS + stripCasc verification."""
    assets, prev_all, rp = ctx["assets"], ctx["prev_all"], ctx["raw_pit"]
    p2, s2 = (pm2 or ctx["pm2"]), (sp2 if sp2 is not None else ctx["sp2"])
    p3, s3 = (pm3 or ctx["pm3"]), (sp3 if sp3 is not None else ctx["sp3"])
    rk2 = s2b.make_custom_rank_key(p2, "s4_default", s2)
    rk3 = s2b.make_custom_rank_key(p3, "s4_default", s3)

    r30_2 = fe.run_daybyday_forward_mirror(assets, d30_m2, rk2, ctx["cal_9s"], prev_all, rp["hs300_map"], "030", ice_3d_map=rp["ice_3d_max"])
    r80_2 = fe.run_daybyday_forward_mirror(assets, d80_m2, rk2, ctx["cal_9s"], prev_all, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    m2 = fe.calc_full_d15_metrics(r30_2["dr"], r80_2["dr"], r80_2["c300"], r80_2["tdf"], r80_2["cal"], "2021-11-16", "2024-12-31")

    # Handle custom mkt_amt_lim for s_5ban by pre-filtering inside d30_m3/d80_m3 if mkt_amt_lim != 2.2
    u6_flag = apply_u6_5ban_amt and (abs(mkt_amt_lim - 2.2) < 1e-9)
    r30_3 = fe.run_daybyday_forward_mirror(assets, d30_m3, rk3, ctx["cal_l2"], prev_all, rp["hs300_map"], "030", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=u6_flag, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    r80_3 = fe.run_daybyday_forward_mirror(assets, d80_m3, rk3, ctx["cal_l2"], prev_all, rp["hs300_map"], "080", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=u6_flag, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    m3 = fe.calc_full_d15_metrics(r30_3["dr"], r80_3["dr"], r80_3["c300"], r80_3["tdf"], r80_3["cal"], "2025-02-13", "2026-12-03")
    m25 = fe.calc_full_d15_metrics(r30_3["dr"], r80_3["dr"], r80_3["c300"], r80_3["tdf"], r80_3["cal"], "2025-02-13", "2025-12-31")
    m26 = fe.calc_full_d15_metrics(r30_3["dr"], r80_3["dr"], r80_3["c300"], r80_3["tdf"], r80_3["cal"], "2026-01-01", "2026-12-03")

    bm2_df, bm2_r = base_m2 if base_m2 is not None else (ctx["d80_m2"], ctx["r80_m2"])
    bm3_df, bm3_r = base_m3 if base_m3 is not None else (ctx["d80_m3"], ctx["r80_m3"])

    row: dict[str, Any] = {
        "scheme": label,
        "m2_n": m2["n"], "m2_80x": m2["nav_80x"], "m2_30x": m2["nav_30x"], "m2_ex3x": m2["exTop3_x"], "m2_mdd": m2["mdd%"], "m2_cal": m2["calmar"], "m2_wr": m2["wr%"],
        "m3_n": m3["n"], "m3_80x": m3["nav_80x"], "m3_30x": m3["nav_30x"], "m3_ex3x": m3["exTop3_x"], "m3_mdd": m3["mdd%"], "m3_cal": m3["calmar"], "m3_wr": m3["wr%"], "m3_bl7": m3["big_loss_lt7%"],
        "y25_80x": m25["nav_80x"], "y25_mdd": m25["mdd%"],
        "y26_n": m26["n"], "y26_80x": m26["nav_80x"], "y26_ex3x": m26["exTop3_x"], "y26_mdd": m26["mdd%"], "y26_wr": m26["wr%"],
    }
    if target_sid:
        row["m2_sid_n"] = int((r80_2["tdf"]["sid"] == target_sid).sum()) if not r80_2["tdf"].empty else 0
        row["m3_sid_n"] = int((r80_3["tdf"]["sid"] == target_sid).sum()) if not r80_3["tdf"].empty else 0
        row["y26_sid_n"] = int(((r80_3["tdf"]["sid"] == target_sid) & (r80_3["tdf"]["buy_date"] >= "2026-01-01")).sum()) if not r80_3["tdf"].empty else 0

    if do_strip:
        lk2 = w5b._strip_luck_forward(assets, bm2_df, bm2_r["tdf"], d30_m2, d80_m2, r80_2["tdf"], p2, s2, ctx["cal_9s"], prev_all, rp["hs300_map"], ctx["zdjk_fn"], False, False, rp["mkt_amt_t"])
        lk3 = w5b._strip_luck_forward(assets, bm3_df, bm3_r["tdf"], d30_m3, d80_m3, r80_3["tdf"], p3, s3, ctx["cal_l2"], prev_all, rp["hs300_map"], ctx["zdjk_fn"], True, u6_flag, rp["mkt_amt_t"])
        row.update({
            "m2_dr": lk2["drop_n"], "m2_ad": lk2["add_n"], "m2_casc_n": lk2["cascade_bridge_n"], "m2_stripCasc": lk2["stripCascade_80x"], "m2_stripNonDt": lk2["stripAllNonSameDt_80x"],
            "m3_dr": lk3["drop_n"], "m3_ad": lk3["add_n"], "m3_casc_n": lk3["cascade_bridge_n"], "m3_stripCasc": lk3["stripCascade_80x"], "m3_stripNonDt": lk3["stripAllNonSameDt_80x"],
        })
    return row


def summarize_rets(r: np.ndarray, prefix: str = "") -> dict[str, Any]:
    r = r[np.isfinite(r)]
    n = int(len(r))
    if n == 0:
        return {f"{prefix}n": 0, f"{prefix}wr%": np.nan, f"{prefix}avg%": np.nan, f"{prefix}med%": np.nan, f"{prefix}bl7%": np.nan, f"{prefix}nav_x": 1.0}
    return {
        f"{prefix}n": n,
        f"{prefix}wr%": round(float((r > 0).mean() * 100.0), 1),
        f"{prefix}avg%": round(float(r.mean() * 100.0), 2),
        f"{prefix}med%": round(float(np.median(r) * 100.0), 2),
        f"{prefix}bl7%": round(float((r < -0.07).mean() * 100.0), 1),
        f"{prefix}nav_x": round(float(np.prod(1.0 + r)), 2),
    }


def eval_decay_buckets(
    df: pd.DataFrame,
    factor: str,
    buckets: list[tuple[str, pd.Series]],
    ret_col: str = "net_ret_080",
    date_col: str = "buy_date",
    periods: list[tuple[str, str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Compute fine-grained probability decay table across 21-24, 25, 26 OOS, and ALL."""
    if periods is None:
        periods = [
            ("21_24", "2021-01-01", "2024-12-31"),
            ("25", "2025-01-01", "2025-12-31"),
            ("26_OOS", "2026-01-01", "2026-12-31"),
            ("ALL", "2021-01-01", "2026-12-31"),
        ]
    rows = []
    dts = df[date_col].astype(str).str[:10]
    for bname, bmask in buckets:
        rec: dict[str, Any] = {"factor": factor, "bucket": bname}
        bm = bmask.fillna(False).to_numpy(bool) if isinstance(bmask, pd.Series) else np.asarray(bmask, bool)
        for pnm, lo, hi in periods:
            pm = bm & (dts >= lo) & (dts <= hi)
            r = pd.to_numeric(df.loc[pm, ret_col], errors="coerce").to_numpy(float)
            rec.update(summarize_rets(r, prefix=f"{pnm}_"))
        rows.append(rec)
    return rows
