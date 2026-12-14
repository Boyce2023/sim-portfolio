import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from pathlib import Path
from typing import Any, Callable
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/l51_factor_lab"))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"))

import l50_referee as ref  # noqa: E402
import l51_lab_core as core  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402


def _pwl(x: np.ndarray, xp: list[float], fp: list[float], fill: float | None = None) -> np.ndarray:
    fval = xp[0] if fill is None else fill
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=fval)
    return np.round(np.interp(arr, xp, fp), 4)


def build_exact_l52_base(df: pd.DataFrame, px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Exact L5.2 base matching L52_BASELINE_PARITY, plus pre-gate sc_pre_l52 & old theme vectors."""
    base = core.build_l51_base(df, px, cutoff)
    br = base["br"]
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    new_pb = np.where((dma20 >= -0.03) & (dma20 <= 0.08), 15.0, 0.0)
    is_pb = br == "PB"

    sc_pre_l52 = np.where(is_pb & (base["sc_pre_npol"] > -1e8), base["sc_pre_npol"] - old_pb + new_pb, base["sc_pre_npol"])
    sc_l52 = np.where((sc_pre_l52 >= 95.0) & base["c6_mask"], -1e9, sc_pre_l52)
    sc_l52 = s4a._apply_npol_ge2(df, sc_l52, br)

    # Old theme layer components for S1_D 1-for-1 replacement
    fine = df["fine_sub_buw"].fillna(0.5).to_numpy(np.float64)
    b2 = df["b2_bad"].fillna(0).to_numpy(np.float64)
    adj_f = np.where((br != "POL") & (br != "ROT") & (br != "NONE"), 10.0 * (fine - 0.5) * 2.0, 0.0)
    w4a_adj = np.where(b2 == 1, np.minimum(adj_f, 0.0), adj_f)

    t4 = df["t2_dual_t4"].fillna(50.0).to_numpy(np.float64)
    t4_sg = np.round(np.interp(t4, [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0]), 2)
    t4_pb = np.round(np.interp(t4, [15.0, 40.0, 60.0, 80.0], [-10.0, 2.0, 10.0, 16.0]), 2)
    t4_sgpb = np.where(br == "SG", t4_sg, np.where(br == "PB", t4_pb, 0.0))

    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    orig_top1, *_ = ref._pick_and_sort_pool(
        df, sc_l52, base["hd"], None, None, -2.0, 4.5, 95.0,
        base["tr"], base["tie"], base["veto"], i1_cut,
    )

    return {
        **base,
        "sc_pre_l52": sc_pre_l52,
        "sc_l52": sc_l52,
        "w4a_adj": w4a_adj,
        "t4_sgpb": t4_sgpb,
        "orig_top1": orig_top1,
        "i1_cut": i1_cut,
    }


def _branch_mask(br: np.ndarray, target: str) -> np.ndarray:
    if target == "ALL":
        return (br != "ROT") & (br != "NONE")
    if target == "NONPOL":
        return (br != "POL") & (br != "ROT") & (br != "NONE")
    if target == "SGPB":
        return (br == "SG") | (br == "PB")
    return br == target


def apply_l52_variant(
    df: pd.DataFrame, base: dict[str, Any], delta: np.ndarray | None = None,
    veto_mask: np.ndarray | None = None, branch_target: str = "ALL", mode: str = "passed_unclamp",
) -> np.ndarray:
    """Apply Stage 1 experiment cleanly onto L5.2 preserving C6 veto and POL n>=2."""
    br = base["br"]
    m_br = _branch_mask(br, branch_target)
    d = np.zeros(len(br), dtype=np.float64) if delta is None else np.nan_to_num(np.asarray(delta, dtype=np.float64), nan=0.0)
    v = np.zeros(len(br), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)

    if mode == "rerank_only":
        sc0 = base["sc_l52"].copy()
        m_act = m_br & (sc0 >= 95.0)
        sc_new = np.where(m_act, np.maximum(sc0 + d, 95.01), sc0)
        return sc_new

    if mode == "passed_unclamp":
        sc0 = base["sc_l52"].copy()
        m_act = m_br & (sc0 >= 95.0)
        sc_new = np.where(m_act, np.where(v, -1e9, sc0 + d), sc0)
        return s4a._apply_npol_ge2(df, sc_new, br)

    if mode == "pre_unclamp":
        sc0 = base["sc_pre_l52"].copy()
        m_act = m_br & (sc0 > -1e8)
        sc_new = np.where(m_act, np.where(v, -1e9, sc0 + d), sc0)
        sc_new = np.where((sc_new >= 95.0) & base["c6_mask"], -1e9, sc_new)
        return s4a._apply_npol_ge2(df, sc_new, br)

    if mode == "replace_w4a":
        sc0 = base["sc_l52"].copy()
        m_np = (br != "POL") & (br != "ROT") & (br != "NONE") & (sc0 >= 95.0)
        sc_stripped = np.where(m_np, np.maximum(sc0 - base["w4a_adj"], 95.01), sc0)
        m_act = m_br & (sc_stripped >= 95.0)
        return np.where(m_act, np.maximum(sc_stripped + d, 95.01), sc_stripped)

    if mode == "replace_t4_sgpb":
        sc0 = base["sc_pre_l52"].copy()
        m_sgpb = ((br == "SG") | (br == "PB")) & (sc0 > -1e8)
        sc_stripped = np.where(m_sgpb, sc0 - base["t4_sgpb"], sc0)
        m_act = m_br & (sc_stripped > -1e8)
        sc_new = np.where(m_act, np.where(v, -1e9, sc_stripped + d), sc_stripped)
        sc_new = np.where((sc_new >= 95.0) & base["c6_mask"], -1e9, sc_new)
        return s4a._apply_npol_ge2(df, sc_new, br)

    if mode == "non_bumping":
        sc_new = base["sc_l52"].copy()
        ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
        bad_ets: list[int] = []
        for et, r0 in base["orig_top1"].items():
            if m_br[r0] and (v[r0] or (sc_new[r0] + d[r0] < 95.0)):
                bad_ets.append(et)
        if bad_ets:
            sc_new[np.isin(ent_ti, bad_ets)] = -1e9
        return sc_new

    raise ValueError(f"Unknown mode: {mode}")


def build_feature_vectors(mdf: pd.DataFrame) -> dict[str, np.ndarray]:
    """Extract clean numeric/categorical feature arrays from strictly-PIT aligned mdf."""
    tier = mdf["tier_clean"].astype(str).to_numpy()
    tot = pd.to_numeric(mdf["total_score"], errors="coerce").to_numpy(np.float64)
    tape = pd.to_numeric(mdf["tape_score"], errors="coerce").to_numpy(np.float64)
    chain = pd.to_numeric(mdf["chain_score"], errors="coerce").to_numpy(np.float64)
    pl1 = pd.to_numeric(mdf["pct_rank_in_l1"], errors="coerce").to_numpy(np.float64)
    pl2 = pd.to_numeric(mdf["pct_rank_in_l2"], errors="coerce").to_numpy(np.float64)
    debunk = pd.to_numeric(mdf["debunk_penalty"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    reg = mdf["wave_regime_tag"].fillna("无").astype(str).to_numpy()
    ex1m = pd.to_numeric(mdf["wave_ex_ret_1m"], errors="coerce").to_numpy(np.float64)
    exvsl1 = pd.to_numeric(mdf["wave_ex_ret_vs_l1_1m"], errors="coerce").to_numpy(np.float64)
    mkt_max = pd.to_numeric(mdf["mkt_max_wave_ex1m"], errors="coerce").to_numpy(np.float64)
    upf = pd.to_numeric(mdf["st3_top1_upf"], errors="coerce").to_numpy(np.float64)
    l2corr = pd.to_numeric(mdf["st3_l2_corr"], errors="coerce").to_numpy(np.float64)
    cl_sz = pd.to_numeric(mdf["cl_size"], errors="coerce").fillna(1.0).to_numpy(np.float64)
    cl_ex = pd.to_numeric(mdf["cl_peer_ex1m"], errors="coerce").to_numpy(np.float64)
    cl_corr = pd.to_numeric(mdf["cl_avg_corr"], errors="coerce").to_numpy(np.float64)
    mkt_amt = pd.to_numeric(mdf["mkt_amt_yi"], errors="coerce").fillna(10000.0).to_numpy(np.float64)
    stk_amt = pd.to_numeric(mdf["stock_amt_yi"], errors="coerce").fillna(10.0).to_numpy(np.float64)

    # Smooth unit curves in [-0.5, +1.0] or [-1.0, +1.0]
    u_tot = _pwl(tot, [10.0, 25.0, 45.0, 70.0], [-0.5, 0.0, 0.5, 1.0], fill=25.0)
    u_tape = _pwl(tape, [30.0, 50.0, 70.0, 85.0], [-0.5, 0.0, 0.5, 1.0], fill=50.0)
    u_pctl2 = _pwl(pl2, [0.20, 0.50, 0.80, 0.95], [-0.5, 0.0, 0.5, 1.0], fill=0.50)
    u_pctl1 = _pwl(pl1, [0.20, 0.50, 0.80, 0.95], [-0.5, 0.0, 0.5, 1.0], fill=0.50)
    u_tier = np.where(tier == "T1_双硬核核心", 1.0, np.where(tier == "T2_中军与新切活票", 0.5, np.where(tier == "T3_弱共振慢票", 0.0, np.where(tier == "T4_边缘观察", -0.5, -1.0))))
    u_combo = 0.4 * u_tot + 0.3 * u_tape + 0.3 * u_pctl2
    u_wave_tag = np.where(reg == "主升领涨", 1.0, np.where(reg == "强势轮动", 0.5, np.where(reg == "分化震荡", 0.0, np.where(reg == "退潮走弱", -1.0, 0.0))))
    u_ex1m = _pwl(ex1m, [-0.08, 0.0, 0.08, 0.16], [-0.5, 0.0, 0.5, 1.0], fill=0.0)
    u_exvsl1 = _pwl(exvsl1, [-0.05, 0.0, 0.05, 0.12], [-0.5, 0.0, 0.5, 1.0], fill=0.0)
    u_upf = _pwl(upf, [45.0, 65.0, 78.0, 90.0], [-0.5, 0.0, 0.5, 1.0], fill=65.0)
    u_l2corr = _pwl(l2corr, [0.10, 0.35, 0.55, 0.75], [-0.5, 0.0, 0.5, 1.0], fill=0.35)
    u_cl_ex = _pwl(cl_ex, [-0.05, 0.0, 0.05, 0.12], [-0.5, 0.0, 0.5, 1.0], fill=0.0)
    u_cl_corr = _pwl(cl_corr, [0.40, 0.55, 0.70, 0.85], [-0.5, 0.0, 0.5, 1.0], fill=0.55)

    return {
        "tier": tier, "tot": tot, "tape": tape, "chain": chain, "pl1": pl1, "pl2": pl2,
        "debunk": debunk, "reg": reg, "ex1m": ex1m, "exvsl1": exvsl1, "mkt_max": mkt_max,
        "upf": upf, "l2corr": l2corr, "cl_sz": cl_sz, "cl_ex": cl_ex, "cl_corr": cl_corr,
        "mkt_amt": mkt_amt, "stk_amt": stk_amt,
        "u_tot": u_tot, "u_tape": u_tape, "u_pctl2": u_pctl2, "u_pctl1": u_pctl1,
        "u_tier": u_tier, "u_combo": u_combo, "u_wave_tag": u_wave_tag, "u_ex1m": u_ex1m,
        "u_exvsl1": u_exvsl1, "u_upf": u_upf, "u_l2corr": u_l2corr, "u_cl_ex": u_cl_ex, "u_cl_corr": u_cl_corr,
    }


def _add_spec(
    out: list[dict[str, Any]], group: str, family: str, name: str,
    branch: str, mode: str, pval: float,
    delta_fn: Callable[[dict[str, np.ndarray], float, float], np.ndarray] | None = None,
    veto_fn: Callable[[dict[str, np.ndarray], float], np.ndarray] | None = None,
) -> None:
    out.append({
        "group": group, "family": family, "name": name, "branch": branch,
        "mode": mode, "pval": pval, "delta_fn": delta_fn, "veto_fn": veto_fn,
    })


def build_stage1_specs() -> list[dict[str, Any]]:
    """Define complete Stage 1 S1_A..S1_E experiment matrix (nominal + perturbable)."""
    specs: list[dict[str, Any]] = []
    br5 = ("ALL", "POL", "NONPOL", "SGPB", "US")

    # S1_A: Hard gates / filtering
    for br in br5:
        _add_spec(specs, "S1_A", "DROP_T4_NONE", f"S1A_DROP_T4_NONE_{br}", br, "passed_unclamp", 1.0,
                  veto_fn=lambda f, ts: np.isin(f["tier"], ["T4_边缘观察", "无主线归属"]))
        _add_spec(specs, "S1_A", "DROP_T34_NONE", f"S1A_DROP_T34_NONE_{br}", br, "passed_unclamp", 1.0,
                  veto_fn=lambda f, ts: ~np.isin(f["tier"], ["T1_双硬核核心", "T2_中军与新切活票"]))
    for br in ("ALL", "POL", "NONPOL"):
        _add_spec(specs, "S1_A", "ONLY_T1", f"S1A_ONLY_T1_{br}", br, "passed_unclamp", 1.0,
                  veto_fn=lambda f, ts: f["tier"] != "T1_双硬核核心")
    for thr in (15.0, 20.0, 25.0, 30.0, 35.0):
        for br in ("ALL", "POL", "NONPOL", "SGPB"):
            _add_spec(specs, "S1_A", "TOT_GATE", f"S1A_TOT_GE{int(thr)}_{br}", br, "passed_unclamp", thr,
                      veto_fn=lambda f, ts, t=thr: (~np.isfinite(f["tot"])) | (f["tot"] < t * ts))
    for thr in (35.0, 45.0, 55.0, 65.0):
        for br in ("ALL", "POL", "NONPOL", "SGPB"):
            _add_spec(specs, "S1_A", "TAPE_GATE", f"S1A_TAPE_GE{int(thr)}_{br}", br, "passed_unclamp", thr,
                      veto_fn=lambda f, ts, t=thr: (~np.isfinite(f["tape"])) | (f["tape"] < t * ts))
    for thr in (0.30, 0.50, 0.70):
        for br in ("ALL", "POL", "NONPOL", "SGPB"):
            _add_spec(specs, "S1_A", "PCTL2_GATE", f"S1A_PCTL2_GE{int(thr*100)}_{br}", br, "passed_unclamp", thr,
                      veto_fn=lambda f, ts, t=thr: (~np.isfinite(f["pl2"])) | (f["pl2"] < t * ts))
    for thr in (0.50, 0.70):
        for br in ("ALL", "POL", "NONPOL"):
            _add_spec(specs, "S1_A", "PCTL1_GATE", f"S1A_PCTL1_GE{int(thr*100)}_{br}", br, "passed_unclamp", thr,
                      veto_fn=lambda f, ts, t=thr: (~np.isfinite(f["pl1"])) | (f["pl1"] < t * ts))
    _add_spec(specs, "S1_A", "DEBUNK_VETO", "S1A_DEBUNK_VETO_ALL", "ALL", "passed_unclamp", 1.0,
              veto_fn=lambda f, ts: f["debunk"] > 0.0)

    # S1_B: Soft PWL reranking (no drop) + unclamped mild shift
    pwl_map = [
        ("TOT_PWL", "u_tot"), ("TAPE_PWL", "u_tape"), ("TIER_SC", "u_tier"),
        ("PCTL2_PWL", "u_pctl2"), ("PCTL1_PWL", "u_pctl1"), ("COMBO_CORE", "u_combo"),
    ]
    for fam, ukey in pwl_map:
        for w in (2.0, 4.0, 6.0, 8.0):
            for br in br5:
                _add_spec(specs, "S1_B", f"{fam}_RR", f"S1B_{fam}_RR_W{int(w)}_{br}", br, "rerank_only", w,
                          delta_fn=lambda f, ws, ts, uk=ukey, w0=w: f[uk] * (w0 * ws))
        for w in (3.0, 6.0):
            for br in ("ALL", "POL", "NONPOL", "SGPB"):
                _add_spec(specs, "S1_B", f"{fam}_PRE", f"S1B_{fam}_PRE_W{int(w)}_{br}", br, "pre_unclamp", w,
                          delta_fn=lambda f, ws, ts, uk=ukey, w0=w: f[uk] * (w0 * ws))
    return specs


def build_stage1_all_specs() -> list[dict[str, Any]]:
    """Combine S1_A, S1_B, S1_C, S1_D (and S1_E branch cuts) into full spec list."""
    specs = build_stage1_specs()
    br5 = ("ALL", "POL", "NONPOL", "SGPB", "US")

    # S1_C: Wave regime & 3D cross-correlation resonance
    for br in br5:
        _add_spec(specs, "S1_C", "WAVE_VETO_FADE", f"S1C_WAVE_VETO_FADE_{br}", br, "passed_unclamp", 1.0,
                  veto_fn=lambda f, ts: f["reg"] == "退潮走弱")
    for w in (3.0, 5.0, 7.0):
        for br in br5:
            _add_spec(specs, "S1_C", "WAVE_TAG_RR", f"S1C_WAVE_TAG_RR_W{int(w)}_{br}", br, "rerank_only", w,
                      delta_fn=lambda f, ws, ts, w0=w: f["u_wave_tag"] * (w0 * ws))
            _add_spec(specs, "S1_C", "WAVE_TAG_PASS", f"S1C_WAVE_TAG_PASS_W{int(w)}_{br}", br, "passed_unclamp", w,
                      delta_fn=lambda f, ws, ts, w0=w: f["u_wave_tag"] * (w0 * ws))
    for fam, uk, ws_list in [
        ("WAVE_EX1M_POS", "u_ex1m", (4.0, 6.0)),
        ("WAVE_EX1M_REV", "u_ex1m", (-4.0, -6.0)),
        ("WAVE_EXVSL1", "u_exvsl1", (4.0, 6.0, 8.0)),
        ("ST3_UPF_RR", "u_upf", (4.0, 6.0, 8.0)),
        ("ST3_L2CORR", "u_l2corr", (4.0, -4.0)),
        ("TT3_CLEX", "u_cl_ex", (4.0, -4.0)),
        ("TT3_CLCORR", "u_cl_corr", (4.0, -4.0)),
    ]:
        md = "rerank_only" if fam == "ST3_UPF_RR" else "passed_unclamp"
        for w in ws_list:
            for br in ("ALL", "POL", "NONPOL", "SGPB"):
                _add_spec(specs, "S1_C", fam, f"S1C_{fam}_W{int(w):+d}_{br}", br, md, w,
                          delta_fn=lambda f, ws, ts, k=uk, w0=w: f[k] * (w0 * ws))
    for br in ("ALL", "POL", "NONPOL", "SGPB"):
        _add_spec(specs, "S1_C", "ST3_UPF_PRE", f"S1C_ST3_UPF_PRE_W6_{br}", br, "pre_unclamp", 6.0,
                  delta_fn=lambda f, ws, ts: f["u_upf"] * (6.0 * ws))
        _add_spec(specs, "S1_C", "TT3_HOT_VETO", f"S1C_TT3_HOT_ONLY_{br}", br, "passed_unclamp", 0.0,
                  veto_fn=lambda f, ts: (f["cl_sz"] < 2) | (np.nan_to_num(f["cl_ex"], nan=-1.0) <= 0.0))

    # S1_D: 1-for-1 replacement of old L5.2 theme layers
    _add_spec(specs, "S1_D", "STRIP_W4A", "S1D_STRIP_W4A_NONPOL", "NONPOL", "replace_w4a", 0.0)
    for fam, uk in [("TOT", "u_tot"), ("TAPE", "u_tape"), ("PCTL2", "u_pctl2"), ("COMBO", "u_combo"), ("ST3UPF", "u_upf")]:
        for w in (6.0, 10.0):
            _add_spec(specs, "S1_D", f"REP_W4A_{fam}", f"S1D_REP_W4A_{fam}_W{int(w)}_NONPOL", "NONPOL", "replace_w4a", w,
                      delta_fn=lambda f, ws, ts, k=uk, w0=w: f[k] * (w0 * ws))
    _add_spec(specs, "S1_D", "STRIP_T4_SGPB", "S1D_STRIP_T4_SGPB", "SGPB", "replace_t4_sgpb", 0.0)
    for fam, uk in [("TOT", "u_tot"), ("TAPE", "u_tape"), ("COMBO", "u_combo")]:
        for w in (8.0, 12.0):
            _add_spec(specs, "S1_D", f"REP_T4_{fam}", f"S1D_REP_T4_{fam}_W{int(w)}_SGPB", "SGPB", "replace_t4_sgpb", w,
                      delta_fn=lambda f, ws, ts, k=uk, w0=w: f[k] * (w0 * ws))
    for nm, vfn in [
        ("S1D_POL_M1_T4", lambda f, ts: (f["mkt_max"] >= 0.08 * ts) & (f["tier"] == "T4_边缘观察")),
        ("S1D_POL_M1_TOT20", lambda f, ts: (f["mkt_max"] >= 0.08 * ts) & (np.nan_to_num(f["tot"], nan=0.0) < 20.0 * ts)),
        ("S1D_POL_M1_FADE", lambda f, ts: (f["mkt_max"] >= 0.08 * ts) & (f["reg"] == "退潮走弱")),
    ]:
        _add_spec(specs, "S1_D", "POL_M1_NEW", nm, "POL", "passed_unclamp", 1.0, veto_fn=vfn)

    # S1_F: Non-Bumping Top-1 Weak-Shell -> Cash (never bumps Rank#2 up), unconditional & mkt_amt gated
    nb_rules = [
        ("NB_T4_NONE", lambda f, ts: np.isin(f["tier"], ["T4_边缘观察", "无主线归属"])),
        ("NB_T34_NONE", lambda f, ts: ~np.isin(f["tier"], ["T1_双硬核核心", "T2_中军与新切活票"])),
        ("NB_TOT20", lambda f, ts: (~np.isfinite(f["tot"])) | (f["tot"] < 20.0 * ts)),
        ("NB_TOT25", lambda f, ts: (~np.isfinite(f["tot"])) | (f["tot"] < 25.0 * ts)),
        ("NB_TOT30", lambda f, ts: (~np.isfinite(f["tot"])) | (f["tot"] < 30.0 * ts)),
        ("NB_TAPE45", lambda f, ts: (~np.isfinite(f["tape"])) | (f["tape"] < 45.0 * ts)),
        ("NB_TAPE50", lambda f, ts: (~np.isfinite(f["tape"])) | (f["tape"] < 50.0 * ts)),
        ("NB_FADE", lambda f, ts: f["reg"] == "退潮走弱"),
        ("NB_LOWSTK10_WEAK", lambda f, ts: (f["stk_amt"] < 10.0 * ts) & (~np.isin(f["tier"], ["T1_双硬核核心", "T2_中军与新切活票"]))),
    ]
    for rnm, rfn in nb_rules:
        for br in ("ALL", "NONPOL", "POL"):
            _add_spec(specs, "S1_F", rnm, f"S1F_{rnm}_ALLMKT_{br}", br, "non_bumping", 0.0, veto_fn=rfn)
        for m_lbl, m_thr in [("GE13T", 13000.0), ("GE17T", 17000.0), ("GE20T", 20000.0)]:
            for br in ("ALL", "NONPOL"):
                _add_spec(specs, "S1_F", f"{rnm}_{m_lbl}", f"S1F_{rnm}_{m_lbl}_{br}", br, "non_bumping", m_thr,
                          veto_fn=lambda f, ts, fn=rfn, mt=m_thr: (f["mkt_amt"] >= mt * ts) & fn(f, ts))
    return specs


def build_l52_perturb_fn(
    spec: dict[str, Any] | None, fv: dict[str, np.ndarray], df: pd.DataFrame, base52: dict[str, Any],
) -> Callable[[np.ndarray, np.ndarray, np.random.Generator], np.ndarray]:
    """Build +-10% joint perturbation callable for L5.2 core + optional Stage 1 spec."""
    br = base52["br"]
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    is_pb = br == "PB"

    def _pfn(sc_pre_l51_p: np.ndarray, c6_p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        lo_pb = -0.03 * rng.uniform(0.9, 1.1)
        hi_pb = 0.08 * rng.uniform(0.9, 1.1)
        pts_pb = 15.0 * rng.uniform(0.9, 1.1)
        new_pb_p = np.where((dma20 >= lo_pb) & (dma20 <= hi_pb), pts_pb, 0.0)
        sc_pre_p = np.where(is_pb & (sc_pre_l51_p > -1e8), sc_pre_l51_p - old_pb + new_pb_p, sc_pre_l51_p)
        sc_l52_p = s4a._apply_npol_ge2(df, np.where((sc_pre_p >= 95.0) & c6_p, -1e9, sc_pre_p), br)
        if spec is None:
            return sc_l52_p

        ws, ts = float(rng.uniform(0.9, 1.1)), float(rng.uniform(0.9, 1.1))
        d_use = spec["delta_fn"](fv, ws, ts) if spec["delta_fn"] else np.zeros(len(br), dtype=np.float64)
        v_use = spec["veto_fn"](fv, ts) if spec["veto_fn"] else np.zeros(len(br), dtype=bool)
        tmp_base = {**base52, "sc_pre_l52": sc_pre_p, "sc_l52": sc_l52_p, "c6_mask": c6_p}
        if spec["mode"] == "non_bumping":
            tmp_base["orig_top1"] = ref._pick_and_sort_pool(
                df, sc_l52_p, base52["hd"], None, None, -2.0, 4.5, 95.0,
                base52["tr"], base52["tie"], base52["veto"], base52["i1_cut"],
            )[0]
        return apply_l52_variant(df, tmp_base, delta=d_use, veto_mask=v_use, branch_target=spec["branch"], mode=spec["mode"])

    return _pfn
