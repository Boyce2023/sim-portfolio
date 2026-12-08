#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_10cm_audit.py — Independent 2-split DEV->OOS blind audit of Factor A & B on S4.2 four 10cm strategies."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
S42_LAD_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
LADDER_AUDIT_DIR = SIM / "backtests_astock/rd_s41_astock2_absorption_audit_20261204"
V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
P3_V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
V25_RED_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
V25_SORT_DIR = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
ATLAS_DIR = SIM / "backtests_astock/rd_zsxq_deep_wave1_strategy_atlas_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"

for _p in (OUT_DIR, S42_LAD_DIR, LADDER_AUDIT_DIR, V22_DIR, W2_DIR, P3_V22_DIR, V25_RED_DIR, V25_SORT_DIR, TEN_DIR, DEEP_DIR, ATLAS_DIR, YF_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _seesaw_lead_pit as slp  # noqa: E402
import _v22_engine as v22  # noqa: E402
import _variants_lib as vl  # noqa: E402
import step2_run_ladder_legs_audit as s2_lad  # noqa: E402

LADDER_SPECS = [
    ("1to2", "s_1to2"),
    ("2to3", "s_2to3"),
    ("3to4", "s_3to4"),
    ("4to5", "s_4to5"),
]

EPOCHS_6 = [
    ("hist_2124", "2021-11-16", "2024-12-31"),
    ("dev_2025", "2025-01-01", "2025-12-31"),
    ("dev_2125", "2021-11-16", "2025-12-31"),
    ("oos_2026", "2026-01-01", "2026-12-03"),
    ("oos_2526", "2025-01-01", "2026-12-03"),
    ("full_5y", "2021-11-16", "2026-12-03"),
]


def build_10cm_pool(
    pools: dict[str, Any],
    strat: str,
    expr: str,
    pert_pts: tuple[float, ...] | None = None,
    q_mult: float = 1.0,
    ex4_thr: float = -0.02,
    use_ret_yang: bool = False,
) -> tuple[pd.DataFrame, int]:
    if strat == "1to2":
        p5y = pools["1to2"]["df_5y"]
        ptf = pools["1to2"]["df_tf"]
        cal_v22 = pools["1to2"]["cal_5y_v22"]
        d5, t5 = vl.compute_delta(p5y, expr, pert_pts=pert_pts, q_mult=q_mult, ex4_thr=ex4_thr, use_ret_yang=use_ret_yang)
        sc5 = p5y["orig_score"].to_numpy(float) + d5
        pdf5, _ = v22.eng.cm.sim_strategy("1to2", p5y, sc5, mask=None, wf_only=False)
        rows = []
        if not pdf5.empty:
            pdf5["sc_adj_clean"] = pdf5["_sc_adj"]
            pdf5["sv_clean"] = pdf5["_sv"]
            for r in pdf5.itertuples(index=False):
                segs = getattr(r, "mtm_5y_030", [])
                pairs30 = [[cal_v22[int(ti)], float(m)] for ti, m in segs if 0 <= int(ti) < len(cal_v22)]
                rows.append({
                    "dt": r.dt, "exit_dt": str(r.exit_date)[:10], "buy_hhmm": int(r.buy_hhmm),
                    "exit_hhmm": int(getattr(r, "exit_hhmm", 1500)), "c6": r.c6,
                    "name": str(getattr(r, "name", r.c6)), "score": float(r.sc_adj_clean),
                    "_sc_use": float(r.sc_adj_clean), "thr_eff": float(r.thr_vec),
                    "net_ret_030": float(r.net_ret_030), "net_ret_080": float(r.net_ret_080),
                    "mtm_pairs_030": pairs30, "sort_key_extra": (float(r.sv_clean - r.sc_adj_clean), 0.0),
                    "open_pct": float(getattr(r, "open_pct", 0.0) or 0.0),
                    "exit_at_open": bool(getattr(r, "exit_at_open", False)), "b_open_h": False,
                    "is_cb_loss": False, "is_untrig": False,
                })
        dtf, ttf = vl.compute_delta(ptf, expr, pert_pts=pert_pts, q_mult=q_mult, ex4_thr=ex4_thr, use_ret_yang=use_ret_yang)
        sctf = ptf["score"].to_numpy(float) + dtf
        keep_tf = (sctf >= ptf["thr_eff"].to_numpy(float)) & (~ptf["is_untrig"].to_numpy(bool))
        sub_tf = ptf[keep_tf].copy()
        sub_tf["_sc_use"] = sctf[keep_tf]
        sub_tf["score"] = sctf[keep_tf]
        out = pd.concat([pd.DataFrame(rows), sub_tf], ignore_index=True) if rows or not sub_tf.empty else pd.DataFrame()
        if not out.empty:
            out = out.sort_values(["dt", "_sc_use", "c6"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
        return out, int(t5 + ttf)

    df = pools[strat]["df_all"]
    d_sc, trig = vl.compute_delta(df, expr, pert_pts=pert_pts, q_mult=q_mult, ex4_thr=ex4_thr, use_ret_yang=use_ret_yang)
    sc_new = df["score"].to_numpy(float) + d_sc
    keep = df["base_mask"].fillna(True).to_numpy(bool) & (sc_new >= df["thr_eff"].to_numpy(float)) & (~df["is_untrig"].to_numpy(bool))
    sub = df[keep].copy()
    sub["_sc_use"] = sc_new[keep]
    sub["score"] = sc_new[keep]
    return sub.sort_values(["dt", "_sc_use", "c6"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True), int(trig)


def eval_6epochs(sub: pd.DataFrame, strat: str, cal: list[str], c300: np.ndarray, c1k: np.ndarray) -> dict[str, Any]:
    ev_orig = s2_lad._simulate_ladder_single_slot(sub, strat, cal, c300, c1k)
    tdf = ev_orig["_picked"]
    T, d2i = len(cal), {d: i for i, d in enumerate(cal)}
    cal_arr = np.array(cal, dtype="<U10")
    m30, m80 = np.ones(T, dtype=np.float64), np.ones(T, dtype=np.float64)
    if not tdf.empty:
        for r in tdf.itertuples(index=False):
            r30, r80 = float(r.net_ret_030), float(r.net_ret_080)
            ratio = (1.0 + r80) / max(1e-8, 1.0 + r30)
            vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in r.mtm_pairs_030 if str(ds)[:10] in d2i]
            for k_i, (ti, mv) in enumerate(vp):
                m30[ti] *= mv
                m80[ti] *= (mv * ratio if k_i == len(vp) - 1 else mv)
    dr30, dr80 = m30 - 1.0, m80 - 1.0

    def _mdd(dr: np.ndarray) -> float:
        if len(dr) == 0:
            return 0.0
        cv = np.cumprod(1.0 + dr)
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        return round(float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0), 2)

    out: dict[str, Any] = {"_picked": tdf}
    for ep, lo, hi in EPOCHS_6:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s30, s80, c3 = dr30[m], dr80[m], c300[m]
        nav30 = round(float(np.prod(1.0 + s30)) if len(s30) else 1.0, 4)
        nav80 = round(float(np.prod(1.0 + s80)) if len(s80) else 1.0, 4)
        c3_nav = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        mdd30, mdd80 = _mdd(s30), _mdd(s80)
        sub_t = tdf[(tdf["dt"] >= lo) & (tdf["dt"] <= hi)] if not tdf.empty else tdf
        r30_v = sub_t["net_ret_030"].to_numpy(float) if not sub_t.empty else np.array([])
        r80_v = sub_t["net_ret_080"].to_numpy(float) if not sub_t.empty else np.array([])
        sr30, sr80 = np.sort(r30_v), np.sort(r80_v)
        ex3_30 = float(np.mean(sr30[:-3]) * 100.0) if len(sr30) > 3 else (float(np.mean(sr30) * 100.0) if len(sr30) else 0.0)
        ex3_80 = float(np.mean(sr80[:-3]) * 100.0) if len(sr80) > 3 else (float(np.mean(sr80) * 100.0) if len(sr80) else 0.0)
        out[ep] = {
            "n": int(len(r30_v)),
            "wr_pct": round(float(np.mean(r30_v > 0) * 100.0), 2) if len(r30_v) else 0.0,
            "avg_30bps_pct": round(float(np.mean(r30_v) * 100.0), 3) if len(r30_v) else 0.0,
            "avg_80bps_pct": round(float(np.mean(r80_v) * 100.0), 3) if len(r80_v) else 0.0,
            "ex3_pct": round(ex3_30, 3), "ex3_80bps_pct": round(ex3_80, 3),
            "nav": nav30, "nav_80bps": nav80,
            "mdd_pct": mdd30, "mdd_80bps_pct": mdd80,
            "csi300_excess_pp": round((nav30 - c3_nav) * 100.0, 2),
        }
    return out


def _qual_s1(base_ev: dict[str, Any], var_ev: dict[str, Any]) -> bool:
    b_d, v_d = base_ev["dev_2125"], var_ev["dev_2125"]
    b_h, v_h = base_ev["hist_2124"], var_ev["hist_2124"]
    b_25, v_25 = base_ev["dev_2025"], var_ev["dev_2025"]
    changed = (v_d["n"] != b_d["n"]) or (v_d["nav"] != b_d["nav"]) or (v_d["nav_80bps"] != b_d["nav_80bps"])
    return bool(
        changed
        and (v_d["nav"] >= b_d["nav"] * 1.001) and (v_d["nav_80bps"] >= b_d["nav_80bps"] * 1.001)
        and (v_d["ex3_pct"] >= b_d["ex3_pct"] - 0.10) and (v_d["mdd_pct"] <= b_d["mdd_pct"] + 3.0)
        and (v_h["nav"] >= b_h["nav"] * 0.90) and (v_25["nav"] >= b_25["nav"] * 0.90)
    )


def _qual_s2(base_ev: dict[str, Any], var_ev: dict[str, Any]) -> bool:
    b_h, v_h = base_ev["hist_2124"], var_ev["hist_2124"]
    changed = (v_h["n"] != b_h["n"]) or (v_h["nav"] != b_h["nav"]) or (v_h["nav_80bps"] != b_h["nav_80bps"])
    return bool(
        changed
        and (v_h["nav"] >= b_h["nav"] * 1.001) and (v_h["nav_80bps"] >= b_h["nav_80bps"] * 1.001)
        and (v_h["ex3_pct"] >= b_h["ex3_pct"] - 0.10) and (v_h["mdd_pct"] <= b_h["mdd_pct"] + 3.0)
    )


def _strip(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if k != "_picked"}


def main() -> None:
    t0 = time.time()
    bundle = pickle.load(open(S42_LAD_DIR / "_cache/s42_pools_bundle.pkl", "rb"))
    pit_fac = slp.build_or_load_pit_factors(force=False)
    pools, cal, c300, c1k = bundle["pools"], bundle["cal"], bundle["c300"], bundle["c1k"]

    # Attach strict T-1 Factor A & B columns to each full pool
    for k in ("df_5y", "df_tf"):
        f = slp.attach_factors(pools["1to2"][k], pit_fac, dt_col="dt", c6_col="c6")
        pools["1to2"][k] = pd.concat([pools["1to2"][k].reset_index(drop=True), f.reset_index(drop=True)], axis=1)
    for st in ("2to3", "3to4", "4to5"):
        f = slp.attach_factors(pools[st]["df_all"], pit_fac, dt_col="dt", c6_col="c6")
        pools[st]["df_all"] = pd.concat([pools[st]["df_all"].reset_index(drop=True), f.reset_index(drop=True)], axis=1)

    cal_s1_dev = [x for x in cal if "2021-11-16" <= x <= "2025-12-31"]
    cal_s1_oos = [x for x in cal if "2026-01-01" <= x <= "2026-12-03"]
    cal_s2_dev = [x for x in cal if "2021-11-16" <= x <= "2024-12-31"]
    cal_s2_oos = [x for x in cal if "2025-01-01" <= x <= "2026-12-03"]

    all_rows, out_json = [], {}
    for strat, sid in LADDER_SPECS:
        ev_map: dict[str, dict[str, Any]] = {}
        trig_map: dict[str, int] = {}
        for vn in vl.VARIANTS_10CM:
            sub, trig = build_10cm_pool(pools, strat, vn)
            ev_map[vn] = eval_6epochs(sub, strat, cal, c300, c1k)
            trig_map[vn] = trig

        base_ev = ev_map["BASE"]
        cand_exprs = list(vl.VARIANTS_10CM)
        for qual_fn, ep_rank in [(_qual_s1, "dev_2125"), (_qual_s2, "hist_2124")]:
            pa = [v for v in vl.VARIANTS_10CM if v.startswith("A_") and qual_fn(base_ev, ev_map[v])]
            pb = [v for v in vl.VARIANTS_10CM if v.startswith("B_") and qual_fn(base_ev, ev_map[v])]
            if pa and pb:
                ba = max(pa, key=lambda k: ev_map[k][ep_rank]["nav_80bps"])
                bb = max(pb, key=lambda k: ev_map[k][ep_rank]["nav_80bps"])
                cmb = f"{ba}+{bb}"
                if cmb not in ev_map:
                    sub_c, trig_c = build_10cm_pool(pools, strat, cmb)
                    ev_map[cmb] = eval_6epochs(sub_c, strat, cal, c300, c1k)
                    trig_map[cmb] = trig_c
                    cand_exprs.append(cmb)

        s1_q = [v for v in cand_exprs[1:] if _qual_s1(base_ev, ev_map[v])]
        s2_q = [v for v in cand_exprs[1:] if _qual_s2(base_ev, ev_map[v])]
        s1_froz = max(s1_q, key=lambda k: ev_map[k]["dev_2125"]["nav_80bps"]) if s1_q else "BASE"
        s2_froz = max(s2_q, key=lambda k: ev_map[k]["hist_2124"]["nav_80bps"]) if s2_q else "BASE"

        chg_s1 = [v for v in cand_exprs[1:] if ev_map[v]["dev_2125"]["n"] != base_ev["dev_2125"]["n"] or ev_map[v]["dev_2125"]["nav"] != base_ev["dev_2125"]["nav"]]
        s1_diag = s1_froz if s1_froz != "BASE" else (max(chg_s1, key=lambda k: ev_map[k]["dev_2125"]["nav_80bps"]) if chg_s1 else "BASE")
        chg_s2 = [v for v in cand_exprs[1:] if ev_map[v]["hist_2124"]["n"] != base_ev["hist_2124"]["n"] or ev_map[v]["hist_2124"]["nav"] != base_ev["hist_2124"]["nav"]]
        s2_diag = s2_froz if s2_froz != "BASE" else (max(chg_s2, key=lambda k: ev_map[k]["hist_2124"]["nav_80bps"]) if chg_s2 else "BASE")

        for vn in cand_exprs:
            e = ev_map[vn]
            row = {"sid": sid, "strat": strat, "variant": vn, "s1_froz": (vn == s1_froz), "s2_froz": (vn == s2_froz), "s1_qual": (vn in s1_q), "s2_qual": (vn in s2_q), "trig_raw": trig_map[vn]}
            for ep in ("hist_2124", "dev_2025", "dev_2125", "oos_2026", "oos_2526", "full_5y"):
                m = e[ep]
                row.update({
                    f"{ep}_n": m["n"], f"{ep}_wr": m["wr_pct"], f"{ep}_30": m["avg_30bps_pct"],
                    f"{ep}_80": m["avg_80bps_pct"], f"{ep}_ex3": m["ex3_pct"],
                    f"{ep}_nav": m["nav"], f"{ep}_nav80": m["nav_80bps"], f"{ep}_mdd": m["mdd_pct"], f"{ep}_mdd80": m["mdd_80bps_pct"],
                })
            all_rows.append(row)

        def _audit_target(tgt: str) -> dict[str, Any]:
            nb, pert = [], None
            if tgt != "BASE":
                for lbl, pts in vl.neighborhood_variants(tgt):
                    sn, _ = build_10cm_pool(pools, strat, tgt, pert_pts=pts)
                    en = eval_6epochs(sn, strat, cal, c300, c1k)
                    nb.append({"label": lbl, **_strip(en)})
                rng = np.random.default_rng(20261208)
                b_pts = [float(t.split("_")[2][1:]) for t in tgt.split("+")]
                bd1, bo1 = base_ev["dev_2125"]["nav_80bps"], base_ev["oos_2026"]["nav_80bps"]
                bd2, bo2 = base_ev["hist_2124"]["nav_80bps"], base_ev["oos_2526"]["nav_80bps"]
                c_d1 = c_o1 = c_b1 = c_d2 = c_o2 = c_b2 = 0
                o26_vals, o2526_vals = [], []
                for _ in range(50):
                    pp = tuple(max(0.5, w + float(rng.uniform(-2.0, 2.0))) for w in b_pts)
                    sp, _ = build_10cm_pool(pools, strat, tgt, pert_pts=pp, q_mult=float(rng.uniform(0.92, 1.08)), ex4_thr=float(rng.uniform(-0.025, -0.015)))
                    ep = eval_6epochs(sp, strat, cal, c300, c1k)
                    o26_vals.append(ep["oos_2026"]["nav_80bps"]); o2526_vals.append(ep["oos_2526"]["nav_80bps"])
                    if ep["dev_2125"]["nav_80bps"] > bd1: c_d1 += 1
                    if ep["oos_2026"]["nav_80bps"] > bo1: c_o1 += 1
                    if ep["dev_2125"]["nav_80bps"] > bd1 and ep["oos_2026"]["nav_80bps"] > bo1: c_b1 += 1
                    if ep["hist_2124"]["nav_80bps"] > bd2: c_d2 += 1
                    if ep["oos_2526"]["nav_80bps"] > bo2: c_o2 += 1
                    if ep["hist_2124"]["nav_80bps"] > bd2 and ep["oos_2526"]["nav_80bps"] > bo2: c_b2 += 1
                pert = {
                    "s1_dev80": c_d1, "s1_oos80": c_o1, "s1_both80": c_b1, "s1_oos80_med": round(float(np.median(o26_vals)), 4),
                    "s2_dev80": c_d2, "s2_oos80": c_o2, "s2_both80": c_b2, "s2_oos80_med": round(float(np.median(o2526_vals)), 4),
                }
            return {
                "target": tgt, "metrics": _strip(ev_map[tgt]),
                "diff_s1_dev": vl.compute_trade_diff(base_ev["_picked"], ev_map[tgt]["_picked"], cal_s1_dev, "2021-11-16", "2025-12-31", True),
                "diff_s1_oos": vl.compute_trade_diff(base_ev["_picked"], ev_map[tgt]["_picked"], cal_s1_oos, "2026-01-01", "2026-12-03", True),
                "diff_s2_dev": vl.compute_trade_diff(base_ev["_picked"], ev_map[tgt]["_picked"], cal_s2_dev, "2021-11-16", "2024-12-31", True),
                "diff_s2_oos": vl.compute_trade_diff(base_ev["_picked"], ev_map[tgt]["_picked"], cal_s2_oos, "2025-01-01", "2026-12-03", True),
                "neighborhood": nb, "pert_50x": pert,
            }

        s1_aud = _audit_target(s1_diag)
        s2_aud = s1_aud if s2_diag == s1_diag else _audit_target(s2_diag)
        out_json[sid] = {
            "strat": strat, "s1_frozen": s1_froz, "s2_frozen": s2_froz,
            "s1_diag": s1_diag, "s2_diag": s2_diag,
            "base": _strip(base_ev), "s1_audit": s1_aud, "s2_audit": s2_aud,
        }
        print(f"\n[{sid}] S1_froz={s1_froz} (diag={s1_diag}) | S2_froz={s2_froz} (diag={s2_diag})", flush=True)
        for ep in ("hist_2124", "dev_2025", "dev_2125", "oos_2026", "oos_2526"):
            bm, dm = base_ev[ep], ev_map[s1_diag][ep]
            print(f"  {ep:10s} BASE={bm['n']:2d}/{bm['wr_pct']:4.1f}%/{bm['nav']:6.2f}x(80b {bm['nav_80bps']:6.2f}x) -> S1_DIAG={dm['n']:2d}/{dm['wr_pct']:4.1f}%/{dm['nav']:6.2f}x(80b {dm['nav_80bps']:6.2f}x)", flush=True)
        if s1_aud["pert_50x"]:
            p = s1_aud["pert_50x"]
            print(f"  PERT 50x: S1(dev={p['s1_dev80']}, oos={p['s1_oos80']}, both={p['s1_both80']}) | S2(dev={p['s2_dev80']}, oos={p['s2_oos80']}, both={p['s2_both80']})", flush=True)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "10cm_all_variants.csv", index=False)
    (OUT_DIR / "10cm_audit_results.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Step 2 DONE in {time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
