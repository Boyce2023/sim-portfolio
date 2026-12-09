"""Stage 2 merged L4.7 attention schemes (Uniform benchmarks vs Branch-customized + E)."""
from __future__ import annotations

import numpy as np


def _clamp95(sc: np.ndarray, mask: np.ndarray, delta: np.ndarray | float) -> None:
    m = mask & (sc >= 95.0)
    d = delta[m] if np.ndim(delta) > 0 else delta
    sc[m] = np.maximum(sc[m] + d, 95.01)


def apply_stage2_scheme(
    sid: str, sc0: np.ndarray, br0: np.ndarray, bun: dict[str, np.ndarray],
    p_sil: float = 5.0, p_hot: float = 3.0, p_brk: float = 3.0,
    cr_th: float = 350.0, cr_w: float = 3.5,
) -> np.ndarray:
    """Apply merged Stage 2 attention scheme on full L4.7 pool."""
    sc = sc0.astype(np.float64, copy=True)
    if sid == "S0_BASE":
        return sc

    zwin = bun["zsxq_win"]
    sil = zwin & ((bun["gap_any"] > 14) | (bun["cnt30_any"] < 3))
    hot = zwin & (bun["gap_any"] <= 7) & (bun["cnt30_any"] >= 5)
    lhb1 = bun["lhb_cnt60"] >= 1
    lhbi = bun["lhb_inst_cnt60"] >= 1
    ztsw = (bun["zt_cnt_60d"] >= 1) & (bun["zt_cnt_60d"] <= 5)
    b30 = bun["brok_gap"] <= 30
    bo2 = bun["brok_n_orgs_90d"] >= 2
    b0 = bun["brok_cnt90"] == 0

    is_pol = br0 == "POL"
    is_sg = br0 == "SG"
    is_pb = br0 == "PB"
    is_us = br0 == "US"
    is_off = is_sg | is_pb | is_us
    elig = sc >= 95.0
    all_e = sc > -1e8

    cr_pen = np.clip((bun["fc_full"] - cr_th) / 200.0, 0.0, 1.0) * (br0 != "PB") * (bun["pm_nh"] == 0)
    pm_bon = np.where(bun["pm_nh"] >= 2.0, 4.0, np.where(bun["pm_nh"] >= 1.0, 2.5, 0.0))

    if sid == "S1_A_SIL_YIELD":
        _clamp95(sc, sil, -p_sil)
    elif sid == "S1b_A_HOT_SIL_C":
        _clamp95(sc, hot, p_hot)
        _clamp95(sc, sil, -p_sil)
    elif sid == "S1c_A_SIL_PEN5_U":
        sc[all_e & sil] -= p_sil
    elif sid == "S2_BC_6Y_UNIFORM_C":
        _clamp95(sc, lhb1, 3.0)
        _clamp95(sc, ztsw, 3.0)
    elif sid == "S2b_BC_6Y_UNIFORM_U":
        sc[all_e & lhb1] += 3.0
        sc[all_e & ztsw] += 3.0
    elif sid == "S3_ABCD_UNIFORM_C":
        _clamp95(sc, hot, p_hot)
        _clamp95(sc, sil, -p_sil)
        _clamp95(sc, lhb1, 2.0)
        _clamp95(sc, ztsw, 2.0)
        _clamp95(sc, b30 | bo2, p_brk)
        _clamp95(sc, b0, -p_brk)
    elif sid == "S4_BRANCH_ABCD_C":
        # Strict Stage 1 Go rules per branch (clamped >=95.01, zero cash forcing)
        _clamp95(sc, sil, -p_sil)
        _clamp95(sc, (is_sg | is_us) & hot, p_hot)
        _clamp95(sc, is_pol & b0, -p_brk)
        _clamp95(sc, is_sg & (b30 | bo2), p_brk)
        _clamp95(sc, is_pb & lhbi, p_brk)
        _clamp95(sc, is_pb & (b30 | bo2), p_brk)
        _clamp95(sc, is_pb & b0, -p_brk)
        _clamp95(sc, is_us & (b30 | bo2), p_brk)
        _clamp95(sc, is_us & b0, -p_brk)
    elif sid == "S4b_BRANCH_ABCD_U":
        # Same branch-customized rules, allowing hot promotion on SG/US & brok0 drop on US/POL
        sc[all_e & is_pol & sil] -= p_sil
        _clamp95(sc, (~is_pol) & sil, -p_sil)
        sc[all_e & (is_sg | is_us) & hot] += p_hot
        sc[all_e & is_pol & b0] -= p_brk
        sc[all_e & is_sg & (b30 | bo2)] += p_brk
        _clamp95(sc, is_pb & lhbi, p_brk)
        _clamp95(sc, is_pb & (b30 | bo2), p_brk)
        _clamp95(sc, is_pb & b0, -p_brk)
        _clamp95(sc, is_us & (b30 | bo2), p_brk)
        sc[all_e & is_us & b0] -= p_brk
    elif sid == "S5_BRANCH_ABCDE_C":
        # S4_BRANCH_ABCD_C + E (B4_CROWD350 + Offense PM_NH)
        _clamp95(sc, sil, -p_sil)
        _clamp95(sc, (is_sg | is_us) & hot, p_hot)
        _clamp95(sc, is_pol & b0, -p_brk)
        _clamp95(sc, is_sg & (b30 | bo2), p_brk)
        _clamp95(sc, is_pb & lhbi, p_brk)
        _clamp95(sc, is_pb & (b30 | bo2), p_brk)
        _clamp95(sc, is_pb & b0, -p_brk)
        _clamp95(sc, is_us & (b30 | bo2), p_brk)
        _clamp95(sc, is_us & b0, -p_brk)
        _clamp95(sc, elig, -cr_w * cr_pen)
        _clamp95(sc, is_off, pm_bon)
    elif sid == "S5b_BRANCH_ABCDE_U":
        # S4b + E (CROWD350 + Offense PM_NH)
        sc[all_e & is_pol & sil] -= p_sil
        _clamp95(sc, (~is_pol) & sil, -p_sil)
        sc[all_e & (is_sg | is_us) & hot] += p_hot
        sc[all_e & is_pol & b0] -= p_brk
        sc[all_e & is_sg & (b30 | bo2)] += p_brk
        _clamp95(sc, is_pb & lhbi, p_brk)
        _clamp95(sc, is_pb & (b30 | bo2), p_brk)
        _clamp95(sc, is_pb & b0, -p_brk)
        _clamp95(sc, is_us & (b30 | bo2), p_brk)
        sc[all_e & is_us & b0] -= p_brk
        _clamp95(sc, elig, -cr_w * cr_pen)
        _clamp95(sc, is_off, pm_bon)
    elif sid == "S6_LEAN_CORE_E":
        # Ultra-lean: A_sil_yield + SG/US/PB brok_org2/30 + US brok0_pen + E (CROWD350 + PM_NH)
        _clamp95(sc, sil, -p_sil)
        _clamp95(sc, (is_sg | is_pb | is_us) & (b30 | bo2), p_brk)
        _clamp95(sc, is_pb & lhbi, p_brk)
        sc[all_e & is_us & b0] -= p_brk
        _clamp95(sc, elig, -cr_w * cr_pen)
        _clamp95(sc, is_off, pm_bon)
    elif sid == "S6c_LEAN_CLAMP_ALL":
        # Same as S6_LEAN_CORE_E, pure clamped (never forces cash on US b0)
        _clamp95(sc, sil, -p_sil)
        _clamp95(sc, (is_sg | is_pb | is_us) & (b30 | bo2), p_brk)
        _clamp95(sc, is_pb & lhbi, p_brk)
        _clamp95(sc, is_us & b0, -p_brk)
        _clamp95(sc, elig, -cr_w * cr_pen)
        _clamp95(sc, is_off, pm_bon)
    elif sid == "S6b_A_E_MINIMAL":
        _clamp95(sc, sil, -p_sil)
        _clamp95(sc, elig, -cr_w * cr_pen)
        _clamp95(sc, is_off, pm_bon)
    elif sid == "S7_E_ONLY_CONTROL":
        # Pure Fund E control (CROWD350 + Offense PM_NH, no A/B/C/D)
        _clamp95(sc, elig, -cr_w * cr_pen)
        _clamp95(sc, is_off, pm_bon)
    else:
        raise ValueError(sid)
    return sc
