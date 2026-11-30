#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
S2 Sub-Sector Rotation V2.1 single-lever polarity sweep worker.
Separates rule-matrix prep (--mode prep) from simulation (--mode sim) so every process stays strictly < 1.8 GB RSS.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common as cm  # noqa: E402

S2_V21_DIR = cm.SIM / "backtests_astock/astock_beta_v2/s2_rotation_card_v21"
S2_V2_DIR = cm.SIM / "backtests_astock/astock_beta_v2/s2_rotation_card"
NOFIN_DIR = cm.SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin"
CACHE_FULL = NOFIN_DIR / "_cache_nofin_full"
COMMON_DIR = cm.SIM / "backtests_astock/astock_beta_v1/common"

for _p in (str(S2_V21_DIR), str(S2_V2_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s2_v2_engine as s2e  # noqa: E402
import s2_v21_cache as c21  # noqa: E402
import s2_v21_engine as e21  # noqa: E402
import run_s2_scorecard_v21 as r21  # noqa: E402


def _build_funnel_with_dl(env: dict, elig_custom: np.ndarray) -> np.ndarray:
    orig_elig = env["elig"]
    env["elig"] = elig_custom
    fnl, _, _ = s2e.build_funnel(env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)
    env["elig"] = orig_elig
    return fnl


def _build_fast_or_nolock_funnel(env: dict, mode: str, sec_fast: dict, sw3_sl: np.ndarray) -> np.ndarray:
    T, N = env["T"], env["N"]
    ac, ma20, ma60 = env["ac"], env["ma20"], env["ma60"]
    p180, dd60, dd120, r1, r3 = env["pos180"], env["dd60"], env["dd120"], env["r1"], env["r3"]
    cand_a = (ac > ma20) & np.isfinite(p180) & (p180 >= 0.45) & (p180 <= 0.90)
    cand_b = (ma20 < ma60) & ((dd60 <= -0.20) | (dd120 <= -0.30)) & ((r1 >= 0.03) | (r3 >= 0.04)) & (env["amtr20"] >= 1.2) & (p180 < 0.65)
    cand = env["elig"] & (cand_a | cand_b)
    if mode == "NO_SECTOR_LOCK":
        return cand

    assert np.array_equal(env["dates"], sec_fast["dates"])
    sw2_ok_k = sec_fast["sw2_v21_ok"]
    sw3_ok_k = sec_fast["sw3_v21_ok"]
    K2, K3 = env["K2"], len(sec_fast["sw3_names"])
    sw2_m = env["sw2"]

    fnl = np.zeros((T, N), dtype=bool)
    for t in range(T):
        ok = cand[t].copy()
        if not env["mkt_rot"][t]:
            g2t = sw2_m[t]
            ok2 = (g2t >= 0) & (g2t < K2) & (g2t != env["unk2"])
            rm = np.zeros(N, dtype=bool)
            rm[ok2] = env["k2_rot_base"][t, g2t[ok2]]
            ok &= rm
        in_sec = np.zeros(N, dtype=bool)
        g2 = sw2_m[t]
        m2 = (g2 >= 0) & (g2 < K2)
        in_sec[m2] = sw2_ok_k[t, g2[m2]]
        g3 = sw3_sl[t]
        m3 = (g3 >= 0) & (g3 < K3)
        in_sec[m3] |= sw3_ok_k[t, g3[m3]]
        fnl[t] = ok & in_sec
    return fnl


def run_s2_prep(mats_dir: Path, sec_fast_path: Path, aux_path: Path) -> None:
    """Precompute base scorecard, rule deltas, and funnel masks in an isolated process (< 1.7 GB RSS)."""
    t0 = time.time()
    mats_dir.mkdir(parents=True, exist_ok=True)
    npz_sf = np.load(sec_fast_path, allow_pickle=True)
    sec_fast = {
        "dates": npz_sf["dates"], "sw2_names": list(npz_sf["sw2_names"]),
        "sw3_names": list(npz_sf["sw3_names"]),
        "sw2_v21_ok": npz_sf["sw2_v21_ok"], "sw3_v21_ok": npz_sf["sw3_v21_ok"],
    }
    npz_sf.close()

    env = c21.load_s2_v21_env(CACHE_FULL, Path("/tmp/polarity_s2_extra_full"), cutoff_date=cm.CUTOFF_DATE)
    T, N = env["T"], env["N"]

    sc_base, sA_base, sB_base = e21.compute_scorecard_v21(env, require_sb_inst_floor=True, no_kpl_bonus=True, balanced_sb=True)
    np.save(mats_dir / "sc_base.npy", sc_base)
    np.save(mats_dir / "sA_base.npy", sA_base)
    np.save(mats_dir / "sB_base.npy", sB_base)

    fnl_base, _, _ = s2e.build_funnel(env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)
    np.save(mats_dir / "fnl_base.npy", fnl_base)
    del fnl_base

    # L1 & L3 rule arrays
    r12_base = e21.compute_single_rule_v21(env, "R12_pm_crowd", sA_base, sB_base)
    np.save(mats_dir / "r12_base.npy", r12_base)
    del r12_base
    with s2e._stream_npy(env, "pm_prev4q_max.npy") as pmp4, s2e._stream_npy(env, "fh_cnt.npy") as fhc:
        tier_hi = (pmp4 >= 3) | (fhc >= 265)
        tier_lo = ((pmp4 >= 2) | (fhc >= 150)) & (~tier_hi)
    np.save(mats_dir / "tier_hi.npy", tier_hi)
    np.save(mats_dir / "tier_lo.npy", tier_lo)
    del tier_hi, tier_lo

    r9_raw = e21.compute_single_rule_v21(env, "R9_xq_gb", sA_base, sB_base)
    np.save(mats_dir / "r9_raw.npy", r9_raw)
    del r9_raw
    with s2e._stream_npy(env, "rk_xq_surge.npy", is_extra=True) as xq, s2e._stream_npy(env, "rk_gb_euph.npy", is_extra=True) as gb:
        hot_pos = np.zeros((T, N), dtype=np.int8)
        hot_pos[(np.isfinite(xq) & (xq >= 0.4929)) | (env["xq_5v60"] > 0.0) | (np.isfinite(gb) & (gb >= 0.869))] = 6
    np.save(mats_dir / "hot_pos.npy", hot_pos)
    del hot_pos

    # L5 reverse & zero scenarios
    r1_b = e21.compute_single_rule_v21(env, "R1_cycle", sA_base, sB_base)
    r7_b = e21.compute_single_rule_v21(env, "R7_inst_theme", sA_base, sB_base)
    r8_b = e21.compute_single_rule_v21(env, "R8_scen_tag", sA_base, sB_base)
    sc_no_178 = (sc_base - r1_b - r7_b - r8_b).astype(np.int16)
    del r1_b, r7_b, r8_b, sc_base, sA_base, sB_base
    gc.collect()

    hl_orig = env["h_lead"].copy()
    env["h_lead"] = -hl_orig
    sA_rev, sB_rev = e21.compute_scenarios_v21(env, require_sb_inst_floor=False)
    sc_rev = (sc_no_178 + e21.compute_single_rule_v21(env, "R1_cycle", sA_rev, sB_rev)
              + e21.compute_single_rule_v21(env, "R7_inst_theme", sA_rev, sB_rev)
              + e21.compute_single_rule_v21(env, "R8_scen_tag", sA_rev, sB_rev)).astype(np.int16)
    np.save(mats_dir / "sc_rev.npy", sc_rev); np.save(mats_dir / "sA_rev.npy", sA_rev); np.save(mats_dir / "sB_rev.npy", sB_rev)
    del sc_rev, sA_rev, sB_rev

    env["h_lead"] = np.full((T, N), np.nan, dtype=np.float32)
    sA_z, sB_z = e21.compute_scenarios_v21(env, require_sb_inst_floor=False)
    sc_z = (sc_no_178 + e21.compute_single_rule_v21(env, "R1_cycle", sA_z, sB_z)
            + e21.compute_single_rule_v21(env, "R7_inst_theme", sA_z, sB_z)
            + e21.compute_single_rule_v21(env, "R8_scen_tag", sA_z, sB_z)).astype(np.int16)
    np.save(mats_dir / "sc_z.npy", sc_z); np.save(mats_dir / "sA_z.npy", sA_z); np.save(mats_dir / "sB_z.npy", sB_z)
    del sc_z, sA_z, sB_z, sc_no_178
    env["h_lead"] = hl_orig
    del hl_orig
    gc.collect()

    # L6 & L7 funnels
    aux = np.load(aux_path)
    for tag, dl_k in (("dl120", "dl_ge120"), ("dl20", "dl_ge20")):
        pool_dl = env["ht"] & aux["tr_sl"] & (~aux["st_sl"]) & (~env["is_bj"][None, :]) & aux[dl_k] & (env["cr"] >= 1.2) & (env["a20"] >= 2.0)
        elig_dl = pool_dl & (~env["gov"])
        del pool_dl
        np.save(mats_dir / f"fnl_{tag}.npy", _build_funnel_with_dl(env, elig_dl))
        del elig_dl
    np.save(mats_dir / "fnl_fast.npy", _build_fast_or_nolock_funnel(env, "SW2_OR_SW3_FAST5", sec_fast, aux["sw3_sl"]))
    np.save(mats_dir / "fnl_nolock.npy", _build_fast_or_nolock_funnel(env, "NO_SECTOR_LOCK", sec_fast, aux["sw3_sl"]))
    aux.close()

    c21.close_s2_v21_env(env)
    rss = cm.rss_mb()
    print(f"[S2 Prep] Done in {round(time.time() - t0, 1)}s RSS={rss} MB")
    assert rss < 1800.0, f"S2 Prep RSS exceeded 1.8 GB: {rss}"


def run_s2_worker(out_json_path: Path, mats_dir: Path, aux_path: Path) -> None:
    t0 = time.time()
    env = c21.load_s2_v21_env(CACHE_FULL, Path("/tmp/polarity_s2_extra_full"), cutoff_date=cm.CUTOFF_DATE)
    pit_names = r21.load_pit_names(env["cutoff_date"])
    dates = env["dates"]
    T, N = env["T"], env["N"]

    sc_base = np.load(mats_dir / "sc_base.npy")
    sA_base = np.load(mats_dir / "sA_base.npy")
    sB_base = np.load(mats_dir / "sB_base.npy")
    fnl_base = np.load(mats_dir / "fnl_base.npy")

    def _sim(sc_m=sc_base, sA_m=sA_base, sB_m=sB_base, fnl_m=fnl_base, force_bear=False, be_pk=e21.BREAKEVEN_PEAK_RET):
        res = e21.simulate_s2_v21(
            env, sc_m, sA_m, sB_m, fnl_m, pit_names, r21.lookup_pit_name,
            cm.TUNE_START, None, 30, thr=e21.ENTRY_THRESHOLD,
            bear_gate_name=e21.BEAR_GATE_NAME, force_bear_exit=force_bear,
            be_peak_ret=be_pk, be_buf_ret=e21.BREAKEVEN_BUF_RET,
        )
        return res["trades"], res["daily_ret"]

    tr_base, nav_base = _sim()
    m_is = cm.window_metrics(tr_base, nav_base, dates, cm.TUNE_START, cm.TUNE_END)
    m_oos = cm.window_metrics(tr_base, nav_base, dates, cm.BLIND_START, cm.CUTOFF_DATE)
    assert m_is["n_trades"] == 22 and abs(m_is["ret_30bps_pct"] - 1537.94) < 0.05, f"S2 IS baseline mismatch: {m_is}"
    assert m_oos["n_trades"] == 9 and abs(m_oos["ret_30bps_pct"] - 64.84) < 0.05, f"S2 OOS baseline mismatch: {m_oos}"

    rows = [cm.make_matrix_row("S2_轮动", "L0_BASE", "V2.1锁定基准", "BASELINE", "0", True, tr_base, nav_base, dates)]

    # --- L1: PM crowding ---
    r12_base = np.load(mats_dir / "r12_base.npy")
    sc_no_r12 = (sc_base - r12_base).astype(np.int16)
    del r12_base
    tier_hi = np.load(mats_dir / "tier_hi.npy")
    tier_lo = np.load(mats_dir / "tier_lo.npy")
    inst_neg = np.isfinite(env["h_lead"]) & (env["h_lead"] < 0.0)
    for pol, pdir, is_b, (v_hi, v_lo), only_neg in [
        ("NEG_HEAVY", "-", False, (-24, -10), False),
        ("NEG_MILD", "-", True, (-10, -4), False),
        ("DYN_INST_NEG", "-", False, (-8, -4), True),
        ("ZERO", "0", False, (0, 0), False),
        ("POS_MILD", "+", False, (6, 3), False),
        ("POS_MED", "+", False, (12, 6), False),
    ]:
        if is_b:
            tr_r, nav_r = tr_base, nav_base
        else:
            r12_new = np.zeros((T, N), dtype=np.int8)
            if v_hi != 0 or v_lo != 0:
                r12_new[tier_lo & inst_neg if only_neg else tier_lo] = v_lo
                r12_new[tier_hi & inst_neg if only_neg else tier_hi] = v_hi
            sc_tmp = (sc_no_r12 + r12_new).astype(np.int16)
            del r12_new
            tr_r, nav_r = _sim(sc_m=sc_tmp)
            del sc_tmp
        rows.append(cm.make_matrix_row("S2_轮动", "L1_PM_CROWD", "公募持股拥挤度", pol, pdir, is_b, tr_r, nav_r, dates))
    del sc_no_r12, tier_hi, tier_lo, inst_neg
    gc.collect()

    # --- L2: R11 Short-term surge & high close (precomputed int8 matrices from aux) ---
    aux = np.load(aux_path)
    for pol, pdir, is_b, k_aux in [
        ("NEG_ANTI_BREAKOUT", "-", False, "r11_neg"),
        ("ZERO", "0", True, None),
        ("POS_REWARD_BREAKOUT", "+", False, "r11_pos"),
    ]:
        if is_b:
            tr_r, nav_r = tr_base, nav_base
        else:
            sc_tmp = (sc_base + aux[k_aux]).astype(np.int16)
            tr_r, nav_r = _sim(sc_m=sc_tmp)
            del sc_tmp
        rows.append(cm.make_matrix_row("S2_轮动", "L2_R11_BREAKOUT", "短期涨速与高收盘", pol, pdir, is_b, tr_r, nav_r, dates))

    # --- L3: R9 Xueqiu + Guba sentiment polarity ---
    r9_raw = np.load(mats_dir / "r9_raw.npy")
    sc_no_r9 = (sc_base - r9_raw).astype(np.int16)
    hot_pos = np.load(mats_dir / "hot_pos.npy")
    for pol, pdir, is_b, r9_new in [
        ("NEG_UNCAP", "-", True, None),
        ("NEG_CAP16", "-", False, np.maximum(r9_raw, -16).astype(np.int8)),
        ("NEG_CAP8", "-", False, np.maximum(r9_raw, -8).astype(np.int8)),
        ("ZERO", "0", False, np.zeros((T, N), dtype=np.int8)),
        ("POS_HEAT_MOMENTUM", "+", False, hot_pos),
    ]:
        if is_b:
            tr_r, nav_r = tr_base, nav_base
        else:
            sc_tmp = (sc_no_r9 + r9_new).astype(np.int16)
            tr_r, nav_r = _sim(sc_m=sc_tmp)
            del sc_tmp
        rows.append(cm.make_matrix_row("S2_轮动", "L3_R10_SENTIMENT", "舆情雪球股吧热度", pol, pdir, is_b, tr_r, nav_r, dates))
    del sc_no_r9, r9_raw, hot_pos
    gc.collect()

    # --- L4: KPL concept first add PIT (20d & 60d) ---
    for lid, lnm, k_key in [("L4_KPL_NEW_20D", "开盘啦新概念首纳20d", "kpl20"), ("L4_KPL_NEW_60D", "开盘啦新概念首纳60d", "kpl60")]:
        kmask = aux[k_key]
        for pol, pdir, is_b, pts in [("NEG_AVOID", "-", False, -8), ("ZERO", "0", True, 0), ("POS_CHASE", "+", False, 6)]:
            if is_b:
                tr_r, nav_r = tr_base, nav_base
            else:
                sc_tmp = (sc_base + np.where(kmask, pts, 0).astype(np.int8)).astype(np.int16)
                tr_r, nav_r = _sim(sc_m=sc_tmp)
                del sc_tmp
            rows.append(cm.make_matrix_row("S2_轮动", lid, lnm, pol, pdir, is_b, tr_r, nav_r, dates))
        del kmask
    aux.close()
    gc.collect()

    # --- L5: 3-layer institutional lead ---
    for pol, pdir, is_b, tag in [("NEG_REVERSE", "-", False, "rev"), ("ZERO", "0", False, "z")]:
        sc_m = np.load(mats_dir / f"sc_{tag}.npy")
        sA_m = np.load(mats_dir / f"sA_{tag}.npy")
        sB_m = np.load(mats_dir / f"sB_{tag}.npy")
        tr_r, nav_r = _sim(sc_m=sc_m, sA_m=sA_m, sB_m=sB_m)
        del sc_m, sA_m, sB_m
        rows.append(cm.make_matrix_row("S2_轮动", "L5_INST_LEAD3", "三层机构先导t1", pol, pdir, is_b, tr_r, nav_r, dates))
    rows.append(cm.make_matrix_row("S2_轮动", "L5_INST_LEAD3", "三层机构先导t1", "POS_SOFT", "+", True, tr_base, nav_base, dates))
    inst3_ok = np.isfinite(env["sw2_inst_lead3_t1"]) & (env["sw2_inst_lead3_t1"] >= 0.0)
    tr_hf, nav_hf = _sim(fnl_m=(fnl_base & inst3_ok))
    del inst3_ok
    rows.append(cm.make_matrix_row("S2_轮动", "L5_INST_LEAD3", "三层机构先导t1", "POS_HARD_FLOOR", "+", False, tr_hf, nav_hf, dates))

    # --- L6: Days listed gate ---
    for pol, pdir, is_b, f_nm in [("DL_120", "120", False, "fnl_dl120.npy"), ("DL_60", "60", True, None), ("DL_20", "20", False, "fnl_dl20.npy")]:
        if is_b:
            tr_r, nav_r = tr_base, nav_base
        else:
            fnl_dl = np.load(mats_dir / f_nm)
            tr_r, nav_r = _sim(fnl_m=fnl_dl)
            del fnl_dl
        rows.append(cm.make_matrix_row("S2_轮动", "L6_DAYS_LISTED", "上市天数硬门槛", pol, pdir, is_b, tr_r, nav_r, dates))

    # --- L7: Sector gate ---
    for pol, pdir, is_b, f_nm in [("SW2_STRICT_TOP3", "+", True, None), ("SW2_OR_SW3_FAST5", "+", False, "fnl_fast.npy"), ("NO_SECTOR_LOCK", "0", False, "fnl_nolock.npy")]:
        if is_b:
            tr_r, nav_r = tr_base, nav_base
        else:
            fnl_m = np.load(mats_dir / f_nm)
            tr_r, nav_r = _sim(fnl_m=fnl_m)
            del fnl_m
        rows.append(cm.make_matrix_row("S2_轮动", "L7_SECTOR_GATE", "板块准入门槛", pol, pdir, is_b, tr_r, nav_r, dates))

    # --- L8: Bear gate exit mode ---
    tr_bfe, nav_bfe = _sim(force_bear=True)
    rows.append(cm.make_matrix_row("S2_轮动", "L8_BEAR_GATE", "熊市开关退场模式", "ENTRY_ONLY", "0", True, tr_base, nav_base, dates))
    rows.append(cm.make_matrix_row("S2_轮动", "L8_BEAR_GATE", "熊市开关退场模式", "FORCE_EXIT", "-", False, tr_bfe, nav_bfe, dates))

    # --- L9: Breakeven guard ---
    tr_nobe, nav_nobe = _sim(be_pk=None)
    tr_be15, nav_be15 = _sim(be_pk=0.15)
    for pol, pdir, is_b, tr_r, nav_r in [
        ("OFF", "0", False, tr_nobe, nav_nobe),
        ("BE_15", "+", False, tr_be15, nav_be15),
        ("BE_17", "+", True, tr_base, nav_base),
    ]:
        rows.append(cm.make_matrix_row("S2_轮动", "L9_BREAKEVEN", "大涨后成本保本防线", pol, pdir, is_b, tr_r, nav_r, dates))

    del sc_base, sA_base, sB_base, fnl_base
    c21.close_s2_v21_env(env)
    gc.collect()

    out_obj = {"strategy": "S2_轮动", "rows": rows, "peak_rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1)}
    assert out_obj["peak_rss_mb"] < 1800.0, f"S2 RSS exceeded 1.8 GB: {out_obj['peak_rss_mb']}"
    out_json_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[S2 Worker] Done {len(rows)} rows in {out_obj['elapsed_sec']}s RSS={out_obj['peak_rss_mb']} MB")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prep":
        run_s2_prep(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        run_s2_worker(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
