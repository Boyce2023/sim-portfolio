#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_joint_prune_and_kline_audit.py — Joint prune combos (Base & OH3) + raw K-line verification."""
from __future__ import annotations

import json, time
import numpy as np
import pandas as pd

from _w8_common import CACHE_DIR, OUT_DIR, SD_L1, SD_L2, SD_L4, THR_L1, WINDOWS_4, apply_l4_s5_e02
import _w8_metrics as wm
import _w8_s61_helper as sh
from _w8_kline_audit import run_kline_spotcheck
from step3_s61_portfolio_loo_ablation import eval_s61_variant, inject_20cm_pools


def _build_joint_subs(df4: pd.DataFrame, df2: pd.DataFrame, df1: pd.DataFrame) -> list[tuple[str, dict[str, pd.DataFrame]]]:
    def _l4(drop_f01: bool = False, drop_f03: bool = False, drop_f08: bool = False, drop_b2: bool = False) -> pd.DataFrame:
        d = df4.copy()
        km = d["gates_active"].to_numpy(bool)
        if drop_b2:
            km = d["gate_a1_a4"].to_numpy(bool) & d["margin_elig"].to_numpy(bool) & (d["sw2_max_stk"] < 4) & (d["mkt_ice_3d_max"] < 3) & (~d["is_ov_veto"])
        cv = (d["f_op"] if drop_f01 else 0.0) + (d["f_dist3"] if drop_f03 else 0.0) + (d["f_yz20_s45"] if drop_f08 else 0.0)
        d["score"] = d["score"] - np.asarray(cv, float) / SD_L4 * 10.0
        return apply_l4_s5_e02(d[km].copy(), apply_e02=True)

    def _l2(drop_air: bool = False) -> pd.DataFrame:
        d = df2.copy()
        cv = (d["sc_c_micro"] + d["sc_d_zsxq"] + (d["sc_b_air"] if drop_air else 0.0)) / SD_L2 * 10.0
        sp = d["score_pre_c2"] - cv
        c2 = d["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
        d["score"] = np.where((sp >= 70.0) & c2, np.maximum(70.01, sp - 5.0), sp)
        return d[d["gates_active"].to_numpy(bool) & (sp >= 70.0)].copy()

    def _l1(drop_dp2: bool = False) -> pd.DataFrame:
        d = df1.copy()
        sc_a = np.where(d["elig_a"].to_numpy(bool), d["a_op"] + d["a_sr"] + d["a_zt60"] + d["a_yz20"], -12.0)
        dp2 = 0.0 if drop_dp2 else d["d_p2_siph"]
        d["score"] = np.round(70.0 + (sc_a + d["k_mon_pts"] - THR_L1) / SD_L1 * 10.0 + d["d_p1"] + dp2, 4)
        return d[d["gates_active"].to_numpy(bool) & (d["score"] >= 70.0)].copy()

    return [
        ("00_REBUILT_BASE", {"s_20cm_l4_v11": _l4(), "s_20cm_l2_inst": _l2(), "s_20cm_l1_lowopen": _l1()}),
        ("J1_ZOMBIE_ZERO", {"s_20cm_l4_v11": _l4(), "s_20cm_l2_inst": _l2(), "s_20cm_l1_lowopen": _l1()}),
        ("J1b_ZOMBIE_PLUS_B2", {"s_20cm_l4_v11": _l4(drop_b2=True), "s_20cm_l2_inst": _l2(), "s_20cm_l1_lowopen": _l1()}),
        ("J2_ZOMBIE_L2AIR", {"s_20cm_l4_v11": _l4(), "s_20cm_l2_inst": _l2(drop_air=True), "s_20cm_l1_lowopen": _l1()}),
        ("J3_ZOMBIE_L4F03", {"s_20cm_l4_v11": _l4(drop_f03=True), "s_20cm_l2_inst": _l2(), "s_20cm_l1_lowopen": _l1()}),
        ("J4_ZOMBIE_L4F01_F03", {"s_20cm_l4_v11": _l4(drop_f01=True, drop_f03=True), "s_20cm_l2_inst": _l2(), "s_20cm_l1_lowopen": _l1()}),
        ("J5_ZOMBIE_ALL_GREY", {"s_20cm_l4_v11": _l4(drop_f03=True, drop_f08=True), "s_20cm_l2_inst": _l2(drop_air=True), "s_20cm_l1_lowopen": _l1(drop_dp2=True)}),
    ]


def main() -> None:
    t0 = time.time()
    df4, df2, df1 = [pd.read_parquet(CACHE_DIR / f"{k}_5y_pool.parquet") for k in ("l4", "l2", "l1")]
    df1_base = df1[df1["gates_active"] & (df1["score"] >= 70.0)].copy()
    combos = _build_joint_subs(df4, df2, df1)
    combos[0] = ("00_REBUILT_BASE", {**combos[0][1], "s_20cm_l1_lowopen": df1_base})

    import fast_20cm_ranglu_today as f20
    c3_s = pd.Series({str(k)[:10]: float(v) for k, v in (json.loads(f20.IDX_CACHE.read_text()).get("sh000300") or {}).items() if str(k)[:10] <= "2026-12-14"}).sort_index()
    c3_ret, cal = c3_s.pct_change().fillna(0.0).to_dict(), [d for d in sorted(c3_s.index) if "2021-01-04" <= d <= "2026-12-14"]
    sl_rows = []
    for tag, smap in combos:
        for sid, is_l2 in [("s_20cm_l4_v11", False), ("s_20cm_l2_inst", True), ("s_20cm_l1_lowopen", False)]:
            for wn, lo, hi in WINDOWS_4:
                m = wm.eval_single_slot_window(smap[sid], cal, c3_ret, lo, hi, is_l2=is_l2)
                m.pop("picked_keys", None); sl_rows.append({"combo": tag, "leg": sid, "window": wn, **m})
    pd.DataFrame(sl_rows).to_csv(OUT_DIR / "w8_joint_single_leg.csv", index=False)

    extra_c = set(df4["code6"]) | set(df2["code6"]) | set(df1["code6"])
    s61_rows = []
    for base_tag, use_oh3 in [("S61_Base", False), ("S61_OH3", True)]:
        ctx = sh.load_s61_context(use_oh3=use_oh3, extra_codes=extra_c)
        if use_oh3:
            for nm in ("v2_b", "v3_b", "v3_e"):
                ctx[nm] = ctx[nm].copy()
        ref_pack = None
        for tag, smap in combos:
            v2f, v3f, vef = inject_20cm_pools(ctx, smap)
            if use_oh3:
                for d_x in (v2f, v3f, vef):
                    m1 = d_x["sid"] == "s_20cm_l1_lowopen"
                    if m1.any():
                        for idx_r in d_x[m1].index:
                            c6, bd = str(d_x.at[idx_r, "code6"]), str(d_x.at[idx_r, "buy_date"])[:10]
                            dsp = ctx["fmap"].get(("s_20cm_l1_lowopen", bd, c6), {}).get("days_since_peak_60d")
                            if dsp is None and c6 in ctx["stk_map"]:
                                sd = ctx["stk_map"][c6]; pos = int(np.searchsorted(sd["dates"], bd, side="left"))
                                if pos > 0:
                                    w = sd["high"][max(0, pos - 60) : pos] * sd["qfq"][max(0, pos - 60) : pos]; dsp = float(len(w) - 1 - int(np.argmax(w)))
                            if dsp is not None and dsp > 20:
                                d_x.at[idx_r, "score"] = float(d_x.at[idx_r, "score"]) - 4.0
                        d_x.drop(d_x[(d_x["sid"] == "s_20cm_l1_lowopen") & (d_x["score"] < 70.0)].index, inplace=True)
            rw, _, pack = eval_s61_variant(ctx, tag, v2f, v3f, vef, ref_pack)
            if ref_pack is None:
                ref_pack = pack
            for r in rw:
                s61_rows.append({"base": base_tag, **r})
            m2r, m3r = next(r for r in rw if r["window"] == "M2_IS"), next(r for r in rw if r["window"] == "M3_OOS")
            print(f"[{base_tag}|{tag:20s}] M2={m2r['nav_120x']:8.1f}x(casc={m2r['casc_120x']:8.1f}x) | M3={m3r['nav_120x']:8.1f}x(casc={m3r['casc_120x']:8.1f}x)", flush=True)
    pd.DataFrame(s61_rows).to_csv(OUT_DIR / "w8_joint_prune_combos.csv", index=False)

    kdf = run_kline_spotcheck(df4, df2, df1)
    kdf.to_csv(OUT_DIR / "w8_kline_spotcheck.csv", index=False)
    print(f"[Kline spotcheck n={len(kdf)} max_err={kdf['max_err'].max():.2e}]")
    assert float(kdf["max_err"].max()) < 1e-6
    print(f"[Step4 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
