import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
"""RD066 Modules A, B, C1, D1, D2 experiment specs (strict DEV25 freeze -> single 2026 OOS unbox)."""

from typing import Any, Callable
import numpy as np


def _add(
    out: list[dict[str, Any]], mod: str, fam: str, name: str,
    branch: str, mode: str, eq_tr: bool,
    delta_fn: Callable[[dict[str, Any], float, float], np.ndarray] | None = None,
    veto_fn: Callable[[dict[str, Any], float], np.ndarray] | None = None,
) -> None:
    out.append({
        "mod": mod, "fam": fam, "name": name, "branch": branch,
        "mode": mode, "eq_tr": eq_tr, "delta_fn": delta_fn, "veto_fn": veto_fn,
    })


def build_l53_experiment_specs() -> list[dict[str, Any]]:
    """Structured experiment matrix for Modules A, B, C1, D1, D2 inside L5.3."""
    specs: list[dict[str, Any]] = []

    # === MODULE A: Anti-Overextension Trio (r3, rel_r120, fast_onset, turn20_over10) ===
    for br in ("ALL", "NONPOL", "POL"):
        for w in (3.0, 5.0):
            _add(specs, "MOD_A", "A_R3_RR", f"A_R3_RR_W{int(w)}_{br}", br, "rerank_only", False,
                 delta_fn=lambda f, ws, ts, w0=w: f["z_r3_mkt"] * (w0 * ws))
            _add(specs, "MOD_A", "A_REL120_RR", f"A_REL120_RR_W{int(w)}_{br}", br, "rerank_only", False,
                 delta_fn=lambda f, ws, ts, w0=w: -f["z_rel_l1_mkt"] * (w0 * ws))
            _add(specs, "MOD_A", "A_FAST_ONSET_RR", f"A_FO_MKT_RR_W{int(w)}_{br}", br, "rerank_only", False,
                 delta_fn=lambda f, ws, ts, w0=w: f["fast_onset_mkt"] * (w0 * ws))
            _add(specs, "MOD_A", "A_FAST_ONSET_UC", f"A_FO_MKT_UC_W{int(w)}_{br}", br, "passed_unclamp", False,
                 delta_fn=lambda f, ws, ts, w0=w: f["fast_onset_mkt"] * (w0 * ws))
        _add(specs, "MOD_A", "A_FO_TRK_RR", f"A_FO_TRK_RR_W4_{br}", br, "rerank_only", False,
             delta_fn=lambda f, ws, ts: f["fast_onset_trk"] * (4.0 * ws))
        _add(specs, "MOD_A", "A_FO_L2REL_RR", f"A_FO_L2REL_RR_W4_{br}", br, "rerank_only", False,
             delta_fn=lambda f, ws, ts: f["fast_onset_l2rel"] * (4.0 * ws))

    # Turn20 > 10 penalty (individual)
    for br in ("ALL", "NONPOL", "POL", "SGPB"):
        for a in (0.4, 0.8, 1.2):
            _add(specs, "MOD_A", "A_TURN20_RR", f"A_T20_RR_A{int(a*10)}_{br}", br, "rerank_only", False,
                 delta_fn=lambda f, ws, ts, a0=a: -np.minimum(f["turn20_over10"], 15.0) * (a0 * ws))
            _add(specs, "MOD_A", "A_TURN20_UC", f"A_T20_UC_A{int(a*10)}_{br}", br, "passed_unclamp", False,
                 delta_fn=lambda f, ws, ts, a0=a: -np.minimum(f["turn20_over10"], 15.0) * (a0 * ws))
    for sw_nm, lo_yi in [("ALLMKT", 0.0), ("GE13T", 13000.0), ("GE17T", 17000.0), ("GE20T", 20000.0)]:
        for br in ("ALL", "NONPOL", "SGPB", "POL"):
            for t_cap in (10.0, 12.0, 15.0):
                _add(specs, "MOD_A", "A_TURN20_NB", f"A_T20_GT{int(t_cap)}_NB_{sw_nm}_{br}", br, "non_bumping", False,
                     veto_fn=lambda f, ts, ly=lo_yi, tc=t_cap: (f["mkt_amt"] >= ly * ts) & (f["real_turn_20d"] > tc * ts))
            _add(specs, "MOD_A", "A_REL120_NB", f"A_REL120_GT50_NB_{sw_nm}_{br}", br, "non_bumping", False,
                 veto_fn=lambda f, ts, ly=lo_yi: (f["mkt_amt"] >= ly * ts) & (np.nan_to_num(f["rel_r120_l1"], nan=0.0) > 0.50 * ts))

    # Combined Trio (fast_onset + turn20_over10)
    for br in ("ALL", "NONPOL", "POL"):
        for w, a in ((3.0, 0.5), (4.0, 0.8), (5.0, 1.0)):
            _add(specs, "MOD_A", "A_TRIO_RR", f"A_TRIO_RR_W{int(w)}_A{int(a*10)}_{br}", br, "rerank_only", False,
                 delta_fn=lambda f, ws, ts, w0=w, a0=a: f["fast_onset_mkt"] * (w0 * ws) - np.minimum(f["turn20_over10"], 15.0) * (a0 * ws))
            _add(specs, "MOD_A", "A_TRIO_UC", f"A_TRIO_UC_W{int(w)}_A{int(a*10)}_{br}", br, "passed_unclamp", False,
                 delta_fn=lambda f, ws, ts, w0=w, a0=a: f["fast_onset_mkt"] * (w0 * ws) - np.minimum(f["turn20_over10"], 15.0) * (a0 * ws))
    for sw_nm, lo_yi in [("ALLMKT", 0.0), ("GE13T", 13000.0), ("GE17T", 17000.0), ("GE20T", 20000.0)]:
        _add(specs, "MOD_A", "A_TRIO_GE", f"A_TRIO_RR_{sw_nm}_ALL", "ALL", "rerank_only", False,
             delta_fn=lambda f, ws, ts, ly=lo_yi: np.where(f["mkt_amt"] >= ly * ts, f["fast_onset_mkt"] * (4.0 * ws) - np.minimum(f["turn20_over10"], 15.0) * (0.8 * ws), 0.0))
        _add(specs, "MOD_A", "A_TRIO_NB", f"A_TRIO_NB_FO_T20_{sw_nm}_NONPOL", "NONPOL", "non_bumping", False,
             veto_fn=lambda f, ts, ly=lo_yi: (f["mkt_amt"] >= ly * ts) & ((f["real_turn_20d"] > 12.0 * ts) | (f["fast_onset_mkt"] < -0.75)))

    # === MODULE B: Strictly-PIT ZSXQ Consensus & Mention Surge Inside L5.3 ===
    for pfx in ("zp15", "zeod"):
        for w in (3.0, 5.0):
            _add(specs, "MOD_B", f"B_CONS_{pfx}", f"B_CONS_{pfx}_RR_W{int(w)}_ALL", "ALL", "rerank_only", False,
                 delta_fn=lambda f, ws, ts, p=pfx, w0=w: f[f"{p}_cons"] * (w0 * ws))
            _add(specs, "MOD_B", f"B_CONS_{pfx}", f"B_CONS_{pfx}_UC_W{int(w)}_ALL", "ALL", "passed_unclamp", False,
                 delta_fn=lambda f, ws, ts, p=pfx, w0=w: f[f"{p}_cons"] * (w0 * ws))
        # High-surge non-overextended soft boost (high surge & low rel_r120 & turn20 <= 10)
        def _hi_sg_unext(f: dict[str, Any], p: str = pfx, ts: float = 1.0) -> np.ndarray:
            in_w = f["ds_str"] >= "2025-05-15"
            hi_s = (f[f"{p}_cnt30"] >= 3.0) & (f[f"{p}_surge60"] >= 1.5 * ts)
            unext = (np.nan_to_num(f["rel_r120_l1"], nan=0.0) <= 0.15) & (f["real_turn_20d"] <= 10.0 * ts)
            return in_w & hi_s & unext

        _add(specs, "MOD_B", f"B_HISG_UNEXT_{pfx}", f"B_HISG_UNEXT_{pfx}_RR_P5", "ALL", "rerank_only", False,
             delta_fn=lambda f, ws, ts, p=pfx: np.where(_hi_sg_unext(f, p, ts), 5.0 * ws, 0.0))
        _add(specs, "MOD_B", f"B_HISG_UNEXT_{pfx}", f"B_HISG_UNEXT_{pfx}_RESCUE_P5", "ALL", "rescue_unclamp", False,
             delta_fn=lambda f, ws, ts, p=pfx: np.where(_hi_sg_unext(f, p, ts), 5.0 * ws, 0.0))
        # Weak consensus Non-Bumping Guard (>= 2025-05-15)
        for br in ("ALL", "NONPOL", "POL"):
            _add(specs, "MOD_B", f"B_WEAK_NB_{pfx}", f"B_WEAK_BR2_NB_{pfx}_{br}", br, "non_bumping", False,
                 veto_fn=lambda f, ts, p=pfx: (f["ds_str"] >= "2025-05-15") & (f[f"{p}_breadth30"] < 2.0))
            _add(specs, "MOD_B", f"B_WEAK_NB_{pfx}", f"B_WEAK_SURGE_NB_{pfx}_{br}", br, "non_bumping", False,
                 veto_fn=lambda f, ts, p=pfx: (f["ds_str"] >= "2025-05-15") & ((f[f"{p}_cnt30"] < 3.0) | (f[f"{p}_surge60"] < 1.0 * ts)))

    # === MODULE C1: Strictly-PIT 82-L2 Probe -> 32-L1 Dedup -> L1 Core Inside L5.3 ===
    for pcol in ("l1_p_top3", "l1_p_early", "l1_p_pb", "l1_p_zt"):
        _add(specs, "MOD_C1", "C1_PROBE_RR", f"C1_{pcol}_CORE_AO_RR_ALL", "ALL", "rerank_only", False,
             delta_fn=lambda f, ws, ts, pc=pcol: (
                 np.where(f[pc] == 1, 4.0 * ws, 0.0)
                 + np.where(f["is_t12"], 3.0 * ws, -2.0 * ws)
                 + np.where(f["miss_s"] < 2.0, 2.0 * ws, -4.0 * ws)
                 + 2.5 * f["fast_onset_mkt"] * ws
             ))
        _add(specs, "MOD_C1", "C1_PROBE_UC", f"C1_{pcol}_CORE_AO_UC_ALL", "ALL", "passed_unclamp", False,
             delta_fn=lambda f, ws, ts, pc=pcol: (
                 np.where(f[pc] == 1, 3.0 * ws, -2.0 * ws)
                 + np.where(f["is_t12"], 2.0 * ws, -2.0 * ws)
                 + 2.0 * f["fast_onset_mkt"] * ws
             ))
    _add(specs, "MOD_C1", "C1_NB_UNPROBED", "C1_NB_UNPROBED_OR_T34_NONPOL_GE13T", "NONPOL", "non_bumping", False,
         veto_fn=lambda f, ts: (f["mkt_amt"] >= 13000.0 * ts) & ((f["l1_p_early"] == 0) & (f["l1_p_pb"] == 0) & (~f["is_t12"])))

    # === MODULE D1: Multi-Candidate Day Reranking inside L5.3 (T1/T2 + Elo + Anti-Overextension + ZSXQ) ===
    for eq_tr in (False, True):
        sfx = "_EQTR" if eq_tr else ""
        _add(specs, "MOD_D1", "D1_TIER_ELO", f"D1_TIER_ELO_RR{sfx}", "ALL", "rerank_only", eq_tr,
             delta_fn=lambda f, ws, ts: (
                 np.where(f["is_t1"], 8.0, np.where(f["is_t2"], 4.0, np.where(f["is_t3"], -4.0, -8.0))) * ws
                 + 4.0 * f["u_elo"] * ws
                 - np.where(f["miss_s"] >= 2.0, 6.0 * ws, 0.0)
             ))
        _add(specs, "MOD_D1", "D1_TIER_ELO_AO", f"D1_TIER_ELO_AO_RR{sfx}", "ALL", "rerank_only", eq_tr,
             delta_fn=lambda f, ws, ts: (
                 np.where(f["is_t1"], 8.0, np.where(f["is_t2"], 4.0, np.where(f["is_t3"], -4.0, -8.0))) * ws
                 + 4.0 * f["u_elo"] * ws
                 - np.where(f["miss_s"] >= 2.0, 6.0 * ws, 0.0)
                 + 3.0 * f["fast_onset_mkt"] * ws
                 - 0.6 * np.minimum(f["turn20_over10"], 15.0) * ws
             ))
        _add(specs, "MOD_D1", "D1_TIER_ELO_AO_ZS", f"D1_TIER_ELO_AO_ZS_RR{sfx}", "ALL", "rerank_only", eq_tr,
             delta_fn=lambda f, ws, ts: (
                 np.where(f["is_t1"], 8.0, np.where(f["is_t2"], 4.0, np.where(f["is_t3"], -4.0, -8.0))) * ws
                 + 4.0 * f["u_elo"] * ws
                 - np.where(f["miss_s"] >= 2.0, 6.0 * ws, 0.0)
                 + 3.0 * f["fast_onset_mkt"] * ws
                 - 0.6 * np.minimum(f["turn20_over10"], 15.0) * ws
                 + 2.5 * f["zp15_cons"] * ws
             ))
        _add(specs, "MOD_D1", "D1_T12_STRONG", f"D1_T12_STRONG_RR{sfx}", "ALL", "rerank_only", eq_tr,
             delta_fn=lambda f, ws, ts: (
                 np.where(f["is_t1"], 14.0, np.where(f["is_t2"], 8.0, np.where(f["is_t3"], -6.0, -12.0))) * ws
                 + 5.0 * f["u_elo"] * ws
                 - np.where(f["miss_s"] >= 2.0, 8.0 * ws, 0.0)
                 + 3.0 * f["fast_onset_mkt"] * ws
                 - 0.6 * np.minimum(f["turn20_over10"], 15.0) * ws
                 + 2.5 * f["zp15_cons"] * ws
             ))

    # === MODULE D2: 10cm Core Parity Test ===
    _add(specs, "MOD_D2", "D2_RED_IS20", "D2_REDUCE_IS20_5_RR", "ALL", "rerank_only", False,
         delta_fn=lambda f, ws, ts: np.where(f["is_20cm"], -5.0 * ws, 0.0))
    _add(specs, "MOD_D2", "D2_RED_IS20", "D2_REDUCE_IS20_5_RESCUE", "ALL", "rescue_unclamp", False,
         delta_fn=lambda f, ws, ts: np.where(f["is_20cm"], -5.0 * ws, 0.0))
    _add(specs, "MOD_D2", "D2_RED_IS20", "D2_REDUCE_IS20_7_RESCUE", "ALL", "rescue_unclamp", False,
         delta_fn=lambda f, ws, ts: np.where(f["is_20cm"], -7.0 * ws, 0.0))
    for boost in (4.0, 6.0, 8.0):
        _add(specs, "MOD_D2", "D2_10CM_T1_ELO", f"D2_10CM_T1_MISS0_P{int(boost)}_RR", "ALL", "rerank_only", False,
             delta_fn=lambda f, ws, ts, b0=boost: np.where((~f["is_20cm"]) & f["is_t1"] & (f["miss_s"] == 0.0) & (~f["defect"]), b0 * ws, 0.0))
        _add(specs, "MOD_D2", "D2_10CM_T1_ELO", f"D2_10CM_T1_MISS0_P{int(boost)}_RESCUE", "ALL", "rescue_unclamp", False,
             delta_fn=lambda f, ws, ts, b0=boost: np.where((~f["is_20cm"]) & f["is_t1"] & (f["miss_s"] == 0.0) & (~f["defect"]), b0 * ws, 0.0))
        _add(specs, "MOD_D2", "D2_10CM_T12_ELO", f"D2_10CM_T12_MISS0_P{int(boost)}_RESCUE", "ALL", "rescue_unclamp", False,
             delta_fn=lambda f, ws, ts, b0=boost: np.where((~f["is_20cm"]) & f["is_t12"] & (f["miss_s"] == 0.0) & (~f["defect"]), b0 * ws, 0.0))

    # === SYNTHESIS CANDIDATES (D1 + D2 + A + B) ===
    _add(specs, "SYNTH", "SYN_D1_D2", "SYN_D1_TIER_AO_ZS_PLUS_10CM_T1_P6", "ALL", "rescue_unclamp", False,
         delta_fn=lambda f, ws, ts: (
             np.where((~f["is_20cm"]) & f["is_t1"] & (f["miss_s"] == 0.0) & (~f["defect"]), 6.0 * ws, 0.0)
             + np.where(f["is_t1"], 6.0, np.where(f["is_t2"], 3.0, np.where(f["is_t3"], -3.0, -5.0))) * ws
             + 3.0 * f["u_elo"] * ws + 2.5 * f["fast_onset_mkt"] * ws
             - 0.5 * np.minimum(f["turn20_over10"], 15.0) * ws + 2.0 * f["zp15_cons"] * ws
         ))
    _add(specs, "SYNTH", "SYN_D1_D2", "SYN_D1_T12_STRONG_PLUS_10CM_T12_P6", "ALL", "rescue_unclamp", False,
         delta_fn=lambda f, ws, ts: (
             np.where((~f["is_20cm"]) & f["is_t12"] & (f["miss_s"] == 0.0) & (~f["defect"]), 6.0 * ws, 0.0)
             + np.where(f["is_t1"], 8.0, np.where(f["is_t2"], 4.0, np.where(f["is_t3"], -4.0, -8.0))) * ws
             + 4.0 * f["u_elo"] * ws + 2.5 * f["fast_onset_mkt"] * ws
             - 0.5 * np.minimum(f["turn20_over10"], 15.0) * ws + 2.0 * f["zp15_cons"] * ws
         ))
    _add(specs, "SYNTH", "SYN_RR", "SYN_RR_D1_D2_A_B", "ALL", "rerank_only", False,
         delta_fn=lambda f, ws, ts: (
             np.where((~f["is_20cm"]) & f["is_t12"] & (f["miss_s"] == 0.0) & (~f["defect"]), 6.0 * ws, 0.0)
             + np.where(f["is_t1"], 8.0, np.where(f["is_t2"], 4.0, np.where(f["is_t3"], -4.0, -8.0))) * ws
             + 4.0 * f["u_elo"] * ws + 2.5 * f["fast_onset_mkt"] * ws
             - 0.5 * np.minimum(f["turn20_over10"], 15.0) * ws + 2.0 * f["zp15_cons"] * ws
         ))
    return specs
