#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_arch_and_kbudget.py — Arch A/B/C comparison, k=1/<=2/ALL & k-bucket trade audit."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

import _jw_assembler as jwa  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def _summarize_k_buckets(df_tr: pd.DataFrame, scenario: str, k_col: str) -> list[dict[str, Any]]:
    rows = []
    if df_tr.empty:
        return rows
    df_tr = df_tr.copy()
    df_tr["k_bkt"] = np.where(df_tr[k_col] <= 1, "k=1", np.where(df_tr[k_col] == 2, "k=2", "k>=3"))
    df_tr["grp"] = np.where(df_tr["sid"].str.startswith("s_20cm"), "20cm", df_tr["sid"])
    pds = [("21_24", "2021-11-16", "2024-12-31"), ("25", "2025-02-13", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-03"), ("ALL", "2021-11-16", "2026-12-03")]
    for grp_lbl, sub_g in [("ALL_STRAT", df_tr)] + [(g, df_tr[df_tr["grp"] == g]) for g in ("20cm", "s_1to2", "s_3to4", "s_high", "s_2to3", "s_fangong")]:
        if sub_g.empty:
            continue
        for kb in ("k=1", "k=2", "k>=3"):
            sub_k = sub_g[sub_g["k_bkt"] == kb]
            if sub_k.empty:
                continue
            rec: dict[str, Any] = {"scenario": scenario, "k_col": k_col, "strat_grp": grp_lbl, "k_bucket": kb}
            for plbl, lo, hi in pds:
                sp = sub_k[(sub_k["buy_date"] >= lo) & (sub_k["buy_date"] <= hi) & (~sub_k["is_untrig"].fillna(False))]
                rets = sp["net_ret"].to_numpy(float)
                rets = rets[np.isfinite(rets)]
                rec[f"{plbl}_n"] = int(len(rets))
                rec[f"{plbl}_wr%"] = round(float((rets > 0).mean() * 100.0), 1) if len(rets) else np.nan
                rec[f"{plbl}_avg%"] = round(float(rets.mean() * 100.0), 2) if len(rets) else np.nan
                rec[f"{plbl}_bl7%"] = round(float((rets < -0.07).mean() * 100.0), 1) if len(rets) else np.nan
            rows.append(rec)
    return rows


def _build_configs(core_main: set[str], clean_wide: set[str], full_raw_wide: set[str]) -> list[tuple[str, set[str], set[str], str, int | None, str, str, bool]]:
    clean_all_wide = (core_main - {"G_A4_18", "G_A4_20"}) | clean_wide
    return [
        ("00_Wave5B_BASE", set(), set(), "arch_a", None, "k_wide", "pack_BASE", True),
        ("ArchA_RawFullWide_kALL", set(), full_raw_wide, "arch_a", None, "k_wide", "pack_BASE", True),
        ("ArchA_RawFullWide_k_le2", set(), full_raw_wide, "arch_a", 2, "k_wide", "pack_BASE", True),
        ("ArchA_RawFullWide_k1", set(), full_raw_wide, "arch_a", 1, "k_wide", "pack_BASE", True),
        ("ArchA_RawFullWide_k1_strictNec", set(), full_raw_wide, "arch_a", 1, "k_nec", "pack_BASE", True),
        ("ArchB_RawFullWide_kALL", set(), full_raw_wide, "arch_b", None, "k_wide", "pack_BASE", True),
        ("ArchB_RawFullWide_k_le2", set(), full_raw_wide, "arch_b", 2, "k_wide", "pack_BASE", True),
        ("ArchB_RawFullWide_k1", set(), full_raw_wide, "arch_b", 1, "k_wide", "pack_BASE", True),
        ("ArchA_CleanAllWide_kALL", set(), clean_all_wide, "arch_a", None, "k_wide", "pack_BASE", True),
        ("ArchA_CleanAllWide_k_le2", set(), clean_all_wide, "arch_a", 2, "k_wide", "pack_BASE", True),
        ("ArchA_CleanAllWide_k1", set(), clean_all_wide, "arch_a", 1, "k_wide", "pack_BASE", True),
        ("ArchB_CleanAllWide_kALL", set(), clean_all_wide, "arch_b", None, "k_wide", "pack_BASE", True),
        ("ArchB_CleanAllWide_k_le2", set(), clean_all_wide, "arch_b", 2, "k_wide", "pack_BASE", True),
        ("ArchB_CleanAllWide_k1", set(), clean_all_wide, "arch_b", 1, "k_wide", "pack_BASE", True),
        ("ArchC_Core8_Only", core_main, set(), "arch_a", None, "k_wide", "pack_BASE", True),
        ("ArchC_Core8_CleanWide_kALL", core_main, clean_wide, "arch_a", None, "k_wide", "pack_BASE", True),
        ("ArchC_Core8_CleanWide_k_le2", core_main, clean_wide, "arch_a", 2, "k_wide", "pack_BASE", True),
        ("ArchC_Core8_CleanWide_k1", core_main, clean_wide, "arch_a", 1, "k_wide", "pack_BASE", True),
        ("ArchC_Core8_CleanWide_k1_strictNec", core_main, clean_wide, "arch_a", 1, "k_nec", "pack_BASE", True),
        ("ArchB_PostCore8_kALL", core_main, clean_wide, "arch_b", None, "k_wide", "pack_BASE", True),
        ("ArchB_PostCore8_k_le2", core_main, clean_wide, "arch_b", 2, "k_wide", "pack_BASE", True),
        ("ArchB_PostCore8_k1", core_main, clean_wide, "arch_b", 1, "k_wide", "pack_BASE", True),
        ("ArchC_k1__SH_NoCB", core_main, clean_wide, "arch_a", 1, "k_wide", "NoCB", True),
        ("ArchC_k1__SH_CB_preW1", core_main, clean_wide, "arch_a", 1, "k_wide", "CB_preW1", True),
        ("ArchC_k1__SH_CB_postW1", core_main, clean_wide, "arch_a", 1, "k_wide", "CB_postW1", True),
        ("ArchC_k1__SH_CB_thresh5_preW1", core_main, clean_wide, "arch_a", 1, "k_wide", "CB_thresh5_preW1", True),
        ("ArchC_k1__RebuiltFG", core_main, clean_wide, "arch_a", 1, "k_wide", "pack_BASE", False),
    ]


def _run_core8_and_cleanwide_loo(base: dict[str, Any], core_main: set[str], clean_wide: set[str]) -> None:
    loo_rows = []
    for grp, tg, mf, wf in (
        [("00_CORE8_Final", "CORE8_Final", core_main, set())]
        + [("01_LOO_Core8", f"LOO8_minus_{x}", core_main - {x}, set()) for x in sorted(core_main)]
        + [("02_Add_Core8", f"ADD8_plus_{x}", core_main | {x}, set()) for x in ("S12_mcap_lo30_yz120", "S12_mon_lead15", "FG_dd60_m5", "S12_dd20_pen40")]
        + [("03_LOO_CleanWide", "ArchC_Core8_CleanWide_kALL", core_main, clean_wide)]
        + [("03_LOO_CleanWide", f"LOO_CW_minus_{x}", core_main, clean_wide - {x}) for x in sorted(clean_wide)]
    ):
        v2, v3 = jwa.assemble_joint_dfs(base, mf, wf)
        r, _, _ = jwe.eval_joint_portfolio(tg, base, base["assets"], v2, v3, "arch_a", collect_diffs=False)
        loo_rows.append({"group": grp, **r})
    pd.DataFrame(loo_rows).to_csv(jwc.JW_DIR / "joint_core8_loo.csv", index=False)


def run_arch_and_kbudget(base: dict[str, Any], core_main: set[str], clean_wide: set[str], full_raw_wide: set[str]) -> None:
    t0 = time.time()
    _run_core8_and_cleanwide_loo(base, core_main, clean_wide)
    configs = _build_configs(core_main, clean_wide, full_raw_wide)
    arch_rows, diff_rows, taken_map, tdf_map = [], [], {}, {}
    pool_snapshots: dict[str, pd.DataFrame] = {}

    for tg, mf, wf, am, kc, kcol, sh_cb, use_pfg in configs:
        v2, v3 = jwa.assemble_joint_dfs(base, mf, wf, sh_cb_mode=sh_cb, use_pack_fg=use_pfg, k_cap=kc, k_col=kcol)
        r, d, ctx_res = jwe.eval_joint_portfolio(tg, base, base["assets"], v2, v3, am, collect_diffs=True)
        arch_rows.append(r)
        diff_rows.extend(d)
        t2, t3 = ctx_res["r2"]["tdf"], ctx_res["r3"]["tdf"]
        tdf_map[tg] = (t2, t3)
        taken_map[tg] = (
            {(str(x.buy_date)[:10], str(x.sid), str(x.code6).zfill(6)) for x in t2.itertuples(index=False)} if not t2.empty else set(),
            {(str(x.buy_date)[:10], str(x.sid), str(x.code6).zfill(6)) for x in t3.itertuples(index=False)} if not t3.empty else set(),
        )
        if tg in ("ArchA_RawFullWide_kALL", "ArchA_CleanAllWide_kALL", "ArchC_Core8_CleanWide_kALL"):
            w2 = v2[v2["is_wide"].fillna(False)].assign(epoch="M2_21_24")
            w3 = v3[v3["is_wide"].fillna(False)].assign(epoch="M3_25_26")
            pool_snapshots[tg] = pd.concat([w2, w3], ignore_index=True)

    pd.DataFrame(arch_rows).to_csv(jwc.JW_DIR / "joint_arch_kbudget_results.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(jwc.JW_DIR / "joint_wide_exact_diffs.csv", index=False)

    # Export exact narrow trades killed/replaced by Arch B vs Arch A / Core8_Only
    ab_rows = []
    for pair_lbl, base_tg, b_tg in [
        ("RawFullWide_ArchB_vs_ArchA", "ArchA_RawFullWide_kALL", "ArchB_RawFullWide_kALL"),
        ("CleanAllWide_ArchB_vs_ArchA", "ArchA_CleanAllWide_kALL", "ArchB_CleanAllWide_kALL"),
        ("PostCore8_ArchB_vs_ArchC", "ArchC_Core8_CleanWide_kALL", "ArchB_PostCore8_kALL"),
    ]:
        for ep_i, ep_nm in [(0, "M2"), (1, "M3")]:
            ta, tb = tdf_map[base_tg][ep_i], tdf_map[b_tg][ep_i]
            ka = {(str(x.buy_date)[:10], str(x.sid), str(x.code6).zfill(6)): x for x in ta.itertuples(index=False)} if not ta.empty else {}
            kb = {(str(x.buy_date)[:10], str(x.sid), str(x.code6).zfill(6)): x for x in tb.itertuples(index=False)} if not tb.empty else {}
            for k in sorted(set(ka) - set(kb)):
                x = ka[k]
                ab_rows.append({"pair": pair_lbl, "epoch": ep_nm, "side": "KILLED_IN_ARCH_B", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": x.name, "ret80%": round(float(x.net_ret) * 100, 2), "is_wide": bool(getattr(x, "is_wide", False)), "wide_tags": getattr(x, "wide_tags", "")})
            for k in sorted(set(kb) - set(ka)):
                x = kb[k]
                ab_rows.append({"pair": pair_lbl, "epoch": ep_nm, "side": "ADDED_IN_ARCH_B", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": x.name, "ret80%": round(float(x.net_ret) * 100, 2), "is_wide": bool(getattr(x, "is_wide", False)), "wide_tags": getattr(x, "wide_tags", "")})
    pd.DataFrame(ab_rows).to_csv(jwc.JW_DIR / "arch_b_killed_narrow_trades.csv", index=False)

    # Build wide-unlocked k-bucket trade table & bucket summary across RawFullWide, CleanAllWide & ArchC_WidePool
    k_trade_dfs, k_sum_rows = [], []
    for scen_lbl, snap_tg, tk_a, tk_b, tk_c in [
        ("Raw_FullWide", "ArchA_RawFullWide_kALL", "ArchA_RawFullWide_kALL", "ArchB_RawFullWide_kALL", "ArchC_Core8_CleanWide_kALL"),
        ("Clean_AllWide", "ArchA_CleanAllWide_kALL", "ArchA_CleanAllWide_kALL", "ArchB_CleanAllWide_kALL", "ArchC_Core8_CleanWide_kALL"),
        ("ArchC_WidePool", "ArchC_Core8_CleanWide_kALL", "ArchC_Core8_CleanWide_kALL", "ArchB_PostCore8_kALL", "ArchC_Core8_CleanWide_kALL"),
    ]:
        snap = pool_snapshots[snap_tg].copy()
        if not snap.empty:
            snap["scenario"] = scen_lbl
            snap["ret80%"] = (snap["net_ret"].astype(float) * 100.0).round(2)
            snap["taken_ArchA"] = [((r.buy_date[:10], r.sid, str(r.code6).zfill(6)) in taken_map[tk_a][0 if r.epoch == "M2_21_24" else 1]) for r in snap.itertuples(index=False)]
            snap["taken_ArchB"] = [((r.buy_date[:10], r.sid, str(r.code6).zfill(6)) in taken_map[tk_b][0 if r.epoch == "M2_21_24" else 1]) for r in snap.itertuples(index=False)]
            snap["taken_ArchC"] = [((r.buy_date[:10], r.sid, str(r.code6).zfill(6)) in taken_map[tk_c][0 if r.epoch == "M2_21_24" else 1]) for r in snap.itertuples(index=False)]
            keep_cols = ["scenario", "epoch", "buy_date", "buy_hhmm", "exit_date", "sid", "tier", "code6", "name", "score", "ret80%", "net_ret", "is_untrig", "k_wide", "k_nec", "wide_tags", "taken_ArchA", "taken_ArchB", "taken_ArchC"]
            k_trade_dfs.append(snap[[c for c in keep_cols if c in snap.columns]])
            for kc_name in ("k_wide", "k_nec"):
                k_sum_rows.extend(_summarize_k_buckets(snap, f"{scen_lbl}_CandPool", kc_name))
                k_sum_rows.extend(_summarize_k_buckets(snap[snap["taken_ArchA"]], f"{scen_lbl}_TakenA", kc_name))

    k_tr_all = pd.concat(k_trade_dfs, ignore_index=True) if k_trade_dfs else pd.DataFrame()
    k_tr_all.sort_values(["scenario", "k_wide", "buy_date", "sid"], ascending=[True, False, True, True], inplace=True)
    k_tr_all.to_csv(jwc.JW_DIR / "joint_k_buckets_trades.csv", index=False)
    pd.DataFrame(k_sum_rows).to_csv(jwc.JW_DIR / "joint_k_buckets_summary.csv", index=False)
    print(f"[Step1b DONE in {time.time()-t0:.1f}s] arch_rows={len(arch_rows)}, wide_trades={len(k_tr_all)}, ab_diffs={len(ab_rows)}")


def main() -> None:
    sp = json.loads((jwc.JW_DIR / "core_wide_split.json").read_text(encoding="utf-8"))
    base = jwa.load_joint_base()
    run_arch_and_kbudget(base, set(sp["core_main"]), set(sp["clean_wide_pool"]), set(sp["full_raw_wide"]))


if __name__ == "__main__":
    main()
