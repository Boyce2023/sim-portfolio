#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part3_a3_a4_global_gates.py — Global A3 (10d100) & A4 (30d200) boundary & soft-slope audit in Wave 5B."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

T2_DIR = Path(__file__).resolve().parent
if str(T2_DIR) not in sys.path:
    sys.path.insert(0, str(T2_DIR))

import _t2_common as t2  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import run_wave5b_audit as w5b  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step3_q32_l2_abear_and_b2_agri as q32  # noqa: E402


def apply_custom_a34(
    df: pd.DataFrame, a3_thr: float, a4_thr: float,
    scope: str = "OFF10", soft_mode: str | None = None,
) -> pd.DataFrame:
    """Apply parametric A3/A4 hard veto or soft slope / demotion / S-tier exemption."""
    d = df.copy()
    is_off = d["sid"].isin(h7.OFFENSIVE_10)
    if scope == "10cm_only":
        tgt = is_off & (~d["sid"].str.startswith("s_20cm"))
    elif scope == "20cm_only":
        tgt = is_off & d["sid"].str.startswith("s_20cm")
    else:
        tgt = is_off

    sp10 = d["space_10d100_t1"].fillna(100.0)
    sp30 = d["space_30d200_t1"].fillna(200.0)

    if soft_mode is None:
        drop = tgt & ((sp10 <= a3_thr) | (sp30 <= a4_thr))
        return d[~drop].copy()

    if soft_mode == "A4_10to15_demoteP12.5":
        drop = tgt & ((sp10 <= 0.0) | (sp30 <= 10.0))
        m_dem = tgt & (sp30 > 10.0) & (sp30 <= 15.0)
        d.loc[m_dem, "sid"] = d.loc[m_dem, "sid"] + "_soft"
        return d[~drop].copy()
    if soft_mode == "A4_10to15_StierOnly":
        s_ok = d["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"]) | (d["sid"].str.startswith("s_20cm") & (d["score"] >= 82.0))
        drop = tgt & ((sp10 <= 0.0) | (sp30 <= 10.0) | ((sp30 <= 15.0) & (~s_ok)))
        return d[~drop].copy()
    if soft_mode == "A4_slope_score_pen":
        pen = np.where(tgt & (sp30 < 18.0), (18.0 - sp30) * 1.5, 0.0)
        d["score"] = d["score"].astype(float) - pen
        drop = tgt & ((sp10 <= 0.0) | (sp30 <= 10.0) | (d["sid"].str.startswith("s_20cm") & (d["score"] < 70.0)))
        return d[~drop].copy()
    if soft_mode == "A3_m2to0_StierOnly":
        s_ok = d["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"]) | (d["sid"].str.startswith("s_20cm") & (d["score"] >= 82.0))
        drop = tgt & ((sp30 <= 15.0) | (sp10 <= -2.0) | ((sp10 <= 0.0) & (~s_ok)))
        return d[~drop].copy()
    if soft_mode == "A4_score_boost_above15":
        drop = tgt & ((sp10 <= 0.0) | (sp30 <= 15.0))
        m_b = tgt & (sp30 > 15.0) & (sp30 <= 20.0)
        d.loc[m_b, "score"] -= (20.0 - sp30[m_b]) * 1.0
        return d[~drop].copy()
    raise ValueError(soft_mode)


def prepare_base_components(ctx: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Build pre-A3/A4 non20 + pre-dedup 20cm raw pools so multi-stock 20cm fallback is 100% exact."""
    comp = ctx["comp"]
    cfg_m2 = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
    cfg_m3 = wb.cfg_full(s6_u5_abn12_p14=False)
    orig_w1 = list(wb.W1_RULES)
    try:
        wb.W1_RULES = ["A1_zdjk", "A2_letter_all"]
        d30_2, _, _ = w5b._build_2124_df(comp, cfg_m2, "030", "2021-11-16")
        d80_2, _, _ = w5b._build_2124_df(comp, cfg_m2, "080", "2021-11-16")
        d30_3, _, _ = wb.build_step_dfs(comp, cfg_m3, "TrackB_Tier0_SZ", "030")
        d80_3, _, _ = wb.build_step_dfs(comp, cfg_m3, "TrackB_Tier0_SZ", "080")
    finally:
        wb.W1_RULES = orig_w1

    # Also build raw 25-26 20cm (pre-A34, pre-dedup, with A1/A2/VetoL4/sw2/L2-no-abear applied)
    d20_30_raw = q32._adj_l2_abear(comp["w3a"]["modes"]["kpl_zsxq_fixed"]["d30"], 0.0, 0.0, comp["pre_c2_lu"])
    d20_80_raw = q32._adj_l2_abear(comp["w3a"]["modes"]["kpl_zsxq_fixed"]["d80"], 0.0, 0.0, comp["pre_c2_lu"])

    def _pre_20(d20_raw: pd.DataFrame) -> pd.DataFrame:
        d = d20_raw[d20_raw["score"].astype(float) >= 70.0].copy()
        is_l14 = d["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l4_v11"]).to_numpy(bool)
        d = d[~(is_l14 & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0))].copy()
        d = d[~h7.build_filter_mask(d, ["A1_zdjk", "A2_letter_all"], True)].copy()
        return d

    return {
        "d30_2": d30_2, "d80_2": d80_2,
        "non20_30_3": d30_3[~d30_3["sid"].isin(wb.RANGLU_SIDS)].copy(),
        "non20_80_3": d80_3[~d80_3["sid"].isin(wb.RANGLU_SIDS)].copy(),
        "raw20_30_3": _pre_20(d20_30_raw), "raw20_80_3": _pre_20(d20_80_raw),
        "d80_3_full": d80_3,
    }


def _dedup_20cm(sub: pd.DataFrame) -> pd.DataFrame:
    if sub.empty:
        return sub
    m_c2y = (sub["sid"] == "s_20cm_l2_inst") & sub["l2_c2_yield_elig"].eq(True) & (sub["c2_yield_pen"] == 0.0)
    if m_c2y.any():
        sub.loc[m_c2y, "score"] = np.maximum(70.01, sub.loc[m_c2y, "score"] - 5.0)
    sub["_ls"] = sub["score"] + np.where(sub["sid"] == "s_20cm_l2_inst", sub["l2_tiebreak_bonus"].fillna(0.0), 0.0)
    return (
        sub.sort_values(["buy_date", "sid", "_ls", "tie_amt_bps"], ascending=[True, True, False, False], kind="mergesort")
        .drop_duplicates(["buy_date", "sid"], keep="first")
        .drop(columns=["_ls"])
        .reset_index(drop=True)
    )


def run_abn_decay_audit(ctx: dict[str, Any], pools: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Fine-grained space_10d100_t1 & space_30d200_t1 probability decay curves across OFFENSIVE_10."""
    d2 = pools["d80_2"]
    d2 = d2[(d2["buy_date"] >= "2021-11-16") & (d2["buy_date"] <= "2024-12-31") & (~d2["is_untrig"].fillna(False))].copy()
    d3 = pd.concat([pools["non20_80_3"], _dedup_20cm(pools["raw20_80_3"].copy())], ignore_index=True)
    d3 = d3[(d3["buy_date"] >= "2025-02-13") & (d3["buy_date"] <= "2026-12-03") & (~d3["is_untrig"].fillna(False))].copy()
    zd_mask = [ctx["zdjk_fn"](str(r.sig_date)[:10], str(r.buy_date)[:10], str(r.code6)) for r in d3.itertuples(index=False)]
    amt_mask = [(str(r.sid) == "s_5ban" and ctx["raw_pit"]["mkt_amt_t"].get(str(r.sig_date)[:10], 0.0) >= 2.2) for r in d3.itertuples(index=False)]
    d3 = d3[(~np.array(zd_mask, bool)) & (~np.array(amt_mask, bool))].copy()

    off = pd.concat([d2, d3], ignore_index=True)
    off = off[off["sid"].isin(h7.OFFENSIVE_10)].copy()
    off["grp"] = np.where(off["sid"].str.startswith("s_20cm"), "20cm", np.where(off["sid"].isin(["s_5ban", "s_duli_20cm"]), "Tier0", "10cm"))

    pds = [("21_24", "2021-11-16", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-03"), ("ALL", "2021-11-16", "2026-12-03")]
    rows: list[dict[str, Any]] = []
    for scope_nm, sub in [("OFFENSIVE_10_ALL", off), ("10cm_Ladder_High", off[off["grp"] == "10cm"]), ("20cm_Ranglu", off[off["grp"] == "20cm"]), ("Tier0", off[off["grp"] == "Tier0"])]:
        sp10 = sub["space_10d100_t1"].fillna(100.0)
        rows.extend(t2.eval_decay_buckets(sub, f"{scope_nm}__sp10", [
            ("<=-5%", sp10 <= -5.0), ("(-5%,0%]", (sp10 > -5.0) & (sp10 <= 0.0)),
            ("(0%,2%]", (sp10 > 0.0) & (sp10 <= 2.0)), ("(2%,5%]", (sp10 > 2.0) & (sp10 <= 5.0)),
            ("(5%,10%]", (sp10 > 5.0) & (sp10 <= 10.0)), ("(10%,20%]", (sp10 > 10.0) & (sp10 <= 20.0)),
            ("(20%,40%]", (sp10 > 20.0) & (sp10 <= 40.0)), (">40%", sp10 > 40.0),
        ], "net_ret", "buy_date", pds))
        sp30 = sub["space_30d200_t1"].fillna(200.0)
        rows.extend(t2.eval_decay_buckets(sub, f"{scope_nm}__sp30", [
            ("<=0%", sp30 <= 0.0), ("(0%,5%]", (sp30 > 0.0) & (sp30 <= 5.0)),
            ("(5%,10%]", (sp30 > 5.0) & (sp30 <= 10.0)), ("(10%,12%]", (sp30 > 10.0) & (sp30 <= 12.0)),
            ("(12%,15%]", (sp30 > 12.0) & (sp30 <= 15.0)), ("(15%,18%]", (sp30 > 15.0) & (sp30 <= 18.0)),
            ("(18%,25%]", (sp30 > 18.0) & (sp30 <= 25.0)), ("(25%,50%]", (sp30 > 25.0) & (sp30 <= 50.0)),
            (">50%", sp30 > 50.0),
        ], "net_ret", "buy_date", pds))
    return pd.DataFrame(rows)


def build_variant_dfs(pools: dict[str, pd.DataFrame], a3: float, a4: float, sc: str, sm: str | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def _filt(df_in: pd.DataFrame) -> pd.DataFrame:
        if sc == "20cm_only":
            d_tmp = apply_custom_a34(df_in, 0.0, 15.0, "10cm_only", None)
            return apply_custom_a34(d_tmp, a3, a4, "20cm_only", None)
        return apply_custom_a34(df_in, a3, a4, sc, sm)

    d30_2, d80_2 = _filt(pools["d30_2"]), _filt(pools["d80_2"])
    n30_3, n80_3 = _filt(pools["non20_30_3"]), _filt(pools["non20_80_3"])
    r30_3 = _dedup_20cm(_filt(pools["raw20_30_3"]))
    r80_3 = _dedup_20cm(_filt(pools["raw20_80_3"]))
    return d30_2, d80_2, pd.concat([n30_3, r30_3], ignore_index=True), pd.concat([n80_3, r80_3], ignore_index=True)


def main() -> None:
    t0 = time.time()
    ctx = t2.load_w5b_context()
    pools = prepare_base_components(ctx)

    _, chk2, _, chk3 = build_variant_dfs(pools, 0.0, 15.0, "OFF10", None)
    assert len(chk2) == len(ctx["d80_m2"]) and len(chk3) == len(ctx["d80_m3"]), f"Parity mismatch: {len(chk2)} vs {len(ctx['d80_m2'])}, {len(chk3)} vs {len(ctx['d80_m3'])}"

    dec_df = run_abn_decay_audit(ctx, pools)
    dec_df.to_csv(t2.T2_DIR / "part3_a3_a4_decay_curves.csv", index=False)

    specs: list[tuple[str, float, float, str, str | None]] = [("00_BASE_A3_0_A4_15", 0.0, 15.0, "OFF10", None)]
    for a3 in (-999.0, -5.0, -3.0, -1.0, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0):
        specs.append((f"A3_{a3:+.0f}_A4_15", a3, 15.0, "OFF10", None))
    for a4 in (-999.0, 0.0, 5.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 25.0):
        specs.append((f"A3_0_A4_{a4:+.0f}", 0.0, a4, "OFF10", None))
    for a3, a4 in [(-999.0, -999.0), (-1.0, 12.0), (2.0, 12.0), (2.0, 18.0), (5.0, 18.0), (5.0, 20.0)]:
        specs.append((f"JOINT_A3_{a3:.0f}_A4_{a4:.0f}", a3, a4, "OFF10", None))
    for a4 in (0.0, 10.0, 20.0):
        specs.append((f"20cm_A4_{a4:.0f}_10cm_15", 0.0, a4, "20cm_only", None))
    for sm in ("A4_10to15_demoteP12.5", "A4_10to15_StierOnly", "A4_slope_score_pen", "A3_m2to0_StierOnly", "A4_score_boost_above15"):
        specs.append((f"SOFT_{sm}", 0.0, 15.0, "OFF10", sm))

    rows = []
    for nm, a3, a4, sc, sm in specs:
        p2, p3 = dict(ctx["pm2"]), dict(ctx["pm3"])
        if sm == "A4_10to15_demoteP12.5":
            for sid_k in h7.OFFENSIVE_10:
                p2[f"{sid_k}_soft"] = 14.0
                p3[f"{sid_k}_soft"] = 14.0
        d30_2, d80_2, d30_3, d80_3 = build_variant_dfs(pools, a3, a4, sc, sm)
        r = t2.eval_w5b_variant(ctx, nm, d30_2, d80_2, d30_3, d80_3, pm2=p2, pm3=p3, do_strip=True)
        rows.append(r)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(t2.T2_DIR / "part3_a3_a4_w5b_sweeps.csv", index=False)
    print(f"[part3 DONE in {time.time()-t0:.1f}s] decay_rows={len(dec_df)}, sweep_rows={len(res_df)}")


if __name__ == "__main__":
    main()
