#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1a_shigh_a4_and_loo.py — Audit 0 (s_high CB x A4) & Audit 1 (full synergy + LOO ablation)."""
from __future__ import annotations

import time
from typing import Any

import pandas as pd

import _jw_assembler as jwa  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def _eval_exec_cb(
    tag: str, base: dict[str, Any], mflags: set[str], loss_thr: float = -0.02,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Simulate real executed Wave 5B s_high 2-loss CB on top of NoCB pool until convergence."""
    v2, v3 = jwa.assemble_joint_dfs(base, main_flags=mflags, sh_cb_mode="NoCB")
    for _ in range(5):
        row, diffs, ctx_res = jwe.eval_joint_portfolio(tag, base, base["assets"], v2, v3, "arch_a", collect_diffs=True)
        ban2, ban3 = set(), set()
        for ep, res, bset in [("M2", ctx_res["r2"], ban2), ("M3", ctx_res["r3"], ban3)]:
            tdf = res["tdf"]
            if tdf.empty:
                continue
            sh = tdf[tdf["sid"] == "s_high"].sort_values("buy_date")
            cl, sk = 0, False
            for r in sh.itertuples(index=False):
                nr = float(r.net_ret)
                if sk:
                    bset.add((str(r.buy_date)[:10], str(r.code6).zfill(6)))
                    if nr > 0.0:
                        sk, cl = False, 0
                    continue
                if nr < loss_thr:
                    cl += 1
                    if cl >= 2:
                        sk = True
                elif nr > 0.0:
                    cl = 0
        if not ban2 and not ban3:
            return row, diffs
        v2 = v2[~((v2["sid"] == "s_high") & pd.Series(list(zip(v2["buy_date"].astype(str).str[:10], v2["code6"].astype(str).str.zfill(6))), index=v2.index).isin(ban2))].copy()
        v3 = v3[~((v3["sid"] == "s_high") & pd.Series(list(zip(v3["buy_date"].astype(str).str[:10], v3["code6"].astype(str).str.zfill(6))), index=v3.index).isin(ban3))].copy()
    return jwe.eval_joint_portfolio(tag, base, base["assets"], v2, v3, "arch_a", collect_diffs=True)


def run_audit0_shigh_a4(base: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, diffs = [], []
    for a4_lbl, mf in [("A4_15", set()), ("A4_18", {"G_A4_18"}), ("A4_20", {"G_A4_20"})]:
        for cb in ("pack_BASE", "NoCB", "CB_preW1", "CB_postW1", "CB_thresh5_preW1"):
            tg = f"{a4_lbl}__{cb}"
            v2, v3 = jwa.assemble_joint_dfs(base, main_flags=mf, sh_cb_mode=cb)
            r, d, _ = jwe.eval_joint_portfolio(tg, base, base["assets"], v2, v3, "arch_a", collect_diffs=True)
            rows.append({"group": "Audit0_SH_CB_x_A4", **r})
            diffs.extend(d)
        r_ex, d_ex = _eval_exec_cb(f"{a4_lbl}__CB_exec", base, mf)
        rows.append({"group": "Audit0_SH_CB_x_A4", **r_ex})
        diffs.extend(d_ex)
    return pd.DataFrame(rows), pd.DataFrame(diffs)


STRONG_CORE_CANDS = [
    "G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50",
    "S12_open_hi85", "S12_to_hi20", "S12_dd20_pen40", "S12_mon_lead15",
    "S12_mcap_lo30_yz120", "FG_dd60_m5", "L2_thr695",
]
WIDE_POOL_CANDS = [
    "L1_thr690", "L2_thr685", "L4_dist3_slope", "L4_sw2_eq4_pen4",
    "SH_thr86", "SH_op2_green75", "SH_op2_red_slope", "SH_lock_slope", "SH_pion25", "SH_csi5_m35",
    "SH_brk18", "SH_px_hi40", "SH_nzt_hi100",
    "FG_cy325", "FG_cool7",
    "S12_sp40", "S12_amt_15_20", "S12_tight36",
    "S34_prev_to_8_32", "S34_mkt_zt_30_90", "S34_px25",
    "S45_px_d4_25", "S23_sar30", "S23_open_hi35_pen8",
]


def _eval_main(base: dict[str, Any], grp: str, tag: str, mf: set[str], wf: set[str] | None = None, sh_cb: str = "pack_BASE") -> tuple[dict, list[dict]]:
    v2, v3 = jwa.assemble_joint_dfs(base, main_flags=mf, wide_flags=wf, sh_cb_mode=sh_cb)
    r, d, _ = jwe.eval_joint_portfolio(tag, base, base["assets"], v2, v3, "arch_a", collect_diffs=True)
    return {"group": grp, "main_n": len(mf), "wide_n": len(wf or ()), **r}, d


def run_audit1_loo(base: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, diffs = [], []
    # 0. BASE
    r0, d0 = _eval_main(base, "00_BASE", "00_Wave5B_BASE", set())
    rows.append(r0)

    # 1. Single-factor runs (as main modification) across ALL Track 1/2/3 candidates
    for item in STRONG_CORE_CANDS + ["G_A4_20"] + WIDE_POOL_CANDS:
        r, d = _eval_main(base, "01_Single_AsMain", f"SINGLE_{item}", {item})
        rows.append(r); diffs.extend(d)

    # 2. Core Merge tests: test WITH and WITHOUT S12_dd20_pen40, G_A4_18 vs G_A4_20, L2_thr695, FG_dd60_m5
    core10 = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50", "S12_open_hi85", "S12_to_hi20", "S12_dd20_pen40", "S12_mon_lead15", "S12_mcap_lo30_yz120"}
    core9_no_dd20 = core10 - {"S12_dd20_pen40"}
    core9_a4_20 = (core9_no_dd20 - {"G_A4_18"}) | {"G_A4_20"}
    core10_plus_fg_l295 = core9_no_dd20 | {"FG_dd60_m5", "L2_thr695"}
    for tg, s_set in [
        ("MERGE_Core10_w_dd20", core10),
        ("MERGE_Core9_no_dd20", core9_no_dd20),
        ("MERGE_Core9_A4_20", core9_a4_20),
        ("MERGE_Core11_plus_FGdd5_L295", core10_plus_fg_l295),
        ("MERGE_AllStrong_12", set(STRONG_CORE_CANDS)),
    ]:
        r, d = _eval_main(base, "02_Core_Merges", tg, s_set)
        rows.append(r); diffs.extend(d)

    # 3. Full LOO on MERGE_AllStrong_12 AND on MERGE_Core11_plus_FGdd5_L295
    all12 = set(STRONG_CORE_CANDS)
    for drop_it in STRONG_CORE_CANDS:
        r, d = _eval_main(base, "03_LOO_AllStrong12", f"LOO12_minus_{drop_it}", all12 - {drop_it})
        rows.append(r); diffs.extend(d)
    for drop_it in sorted(core10_plus_fg_l295):
        r, d = _eval_main(base, "04_LOO_Core11", f"LOO11_minus_{drop_it}", core10_plus_fg_l295 - {drop_it})
        rows.append(r); diffs.extend(d)

    # 4. Arch A Wide Pool Full Merge & LOO on top of Core9_no_dd20
    clean_wide = {
        "L1_thr690", "L2_thr685", "L4_dist3_slope", "L4_sw2_eq4_pen4",
        "SH_thr86", "SH_op2_green75", "SH_op2_red_slope", "SH_lock_slope", "SH_pion25", "SH_csi5_m35",
        "FG_dd60_m5", "FG_cy325", "FG_cool7",
        "S12_sp40", "S12_amt_15_20", "S12_tight36",
        "S34_prev_to_8_32", "S34_mkt_zt_30_90", "S45_px_d4_25", "S23_sar30",
    }
    r_cw, d_cw = _eval_main(base, "05_ArchC_FullWide", "ARCHC_Core9_Plus_AllCleanWide", core9_no_dd20, clean_wide)
    rows.append(r_cw); diffs.extend(d_cw)
    for w_it in sorted(clean_wide):
        r_w, d_w = _eval_main(base, "06_LOO_WidePool", f"LOO_Wide_minus_{w_it}", core9_no_dd20, clean_wide - {w_it})
        rows.append(r_w); diffs.extend(d_w)
    # Test adding toxic/questionable wide items onto ARCHC to prove LOO exclusion
    for bad_it in ("S34_px25", "S23_open_hi35_pen8", "SH_brk18", "SH_px_hi40", "SH_nzt_hi100", "L4_thr695"):
        r_b, d_b = _eval_main(base, "07_BadWide_Stress", f"ARCHC_plus_{bad_it}", core9_no_dd20, clean_wide | {bad_it})
        rows.append(r_b); diffs.extend(d_b)

    return pd.DataFrame(rows), pd.DataFrame(diffs)


def main() -> None:
    t0 = time.time()
    base = jwa.load_joint_base()
    sh_df, sh_diffs = run_audit0_shigh_a4(base)
    sh_df.to_csv(jwc.JW_DIR / "joint_shigh_a4_cb.csv", index=False)

    loo_df, loo_diffs = run_audit1_loo(base)
    loo_df.to_csv(jwc.JW_DIR / "joint_loo_ablation.csv", index=False)
    pd.concat([sh_diffs, loo_diffs], ignore_index=True).to_csv(jwc.JW_DIR / "joint_loo_diffs.csv", index=False)
    print(f"[Step1a DONE in {time.time()-t0:.1f}s] shigh_rows={len(sh_df)}, loo_rows={len(loo_df)}")


if __name__ == "__main__":
    main()
