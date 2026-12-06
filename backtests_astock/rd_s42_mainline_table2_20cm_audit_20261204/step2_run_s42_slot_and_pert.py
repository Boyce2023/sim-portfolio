#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_s42_slot_and_pert.py — S4.2 single-slot portfolio impact + 50x paired +-15~20% perturbation + deliverables."""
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

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _s42_table2_lib as t2l  # noqa: E402
import _audit_lib as alib  # noqa: E402
import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
sel = ydl.sel

S42_PRIO = {
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
    "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
}

_EXIT_CACHE: dict[tuple[str, str, str, str], dict[str, Any]] = {}


def _get_exit_cached(
    assets: dict[str, Any], bd: str, c6: str, leg: str, fm: str, fee: float,
) -> dict[str, Any] | None:
    key = (bd, c6, leg, fm)
    if key in _EXIT_CACHE:
        return _EXIT_CACHE[key]
    dc = assets["d20"].get(c6)
    if dc is None or bd not in dc["d2i"]:
        _EXIT_CACHE[key] = None  # type: ignore[assignment]
        return None
    b0 = dc["d2i"][bd]
    if leg == "L4_V11_DeepOpen":
        ex = ydl.sim_v11_4branch_exact(dc, bd, assets["mkt_risk_full"], assets["stk_inst_full"], c6, fee=fee)
        br, is_b2 = ex["branch"], ex["is_b2"]
    elif leg == "L1_LowOpen":
        prev_c = float(dc["close"][b0 - 1]) if b0 > 0 else float(dc["open"][b0])
        op_r = float(dc["open"][b0]) / prev_c - 1.0 if prev_c > 0 else 0.0
        if -0.10 <= op_r <= -0.03:
            ex = ydl.sim_v11_4branch_exact(dc, bd, assets["mkt_risk_full"], assets["stk_inst_full"], c6, fee=fee)
            br, is_b2 = ex["branch"], ex["is_b2"]
        else:
            ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
            br, is_b2 = "Simple2", False
    else:
        ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
        br, is_b2 = "Simple2", False
    if not np.isfinite(ex["net_ret"]):
        _EXIT_CACHE[key] = None  # type: ignore[assignment]
        return None
    res = {
        "exit_date": str(ex["exit_date"])[:10], "exit_hhmm": int(ex["exit_hhmm"]),
        "net_ret": float(ex["net_ret"]), "mtm_pairs_json": json.dumps(ex["mtm"]),
        "v11_branch": br, "is_b2_multiday": bool(is_b2), "d1_is_zt": bool(dc["is_zt"][b0]),
    }
    _EXIT_CACHE[key] = res
    return res


def _fast_recompute_score(feat_df: pd.DataFrame, leg: str, ns: dict[str, tuple[float, float]], p_mult: np.ndarray) -> pd.DataFrame:
    """Recompute score_uni with perturbed p_mult directly on cached feat_df (exact match to build_s42_leg_df)."""
    df = feat_df.copy()
    c = sc.DEFAULT_CFG
    if leg == "L2_Inst":
        thr, sd = ns["L2"]
        base_s = 70.0 + (df["score_l2"].to_numpy(float) - thr) / sd * 10.0 + c["l2_shift"]
        df["score_uni"] = base_s + sc._compute_pillar_deltas(df, "L2", c, alib.FINAL_4_ACT, p_mult)
    elif leg == "L4_V11_DeepOpen":
        thr, sd = ns["L4"]
        base_s = 70.0 + c["w_l4_v11"] * p_mult[7] * (df["v11_score"].to_numpy(float) - thr) / sd * 10.0
        sc_u = base_s + 0.5 * sc._compute_pillar_deltas(df, "L4", c, alib.FINAL_4_ACT - {"P2_cross"}, p_mult)
        df["score_uni"] = sc_u - np.minimum(8.0, 4.0 * df["b1_250"].fillna(0.0).to_numpy(float))
    elif leg == "L1_LowOpen":
        thr, sd = ns["L1"]
        base_s = 70.0 + (df["score_l1"].to_numpy(float) - thr) / sd * 10.0
        df["score_uni"] = base_s + sc._compute_pillar_deltas(df, "L1", c, alib.FINAL_4_ACT, p_mult)
    return df


def _build_20cm_slot_df(
    mod_map: dict[str, str],
    leg_feat_dfs: dict[str, pd.DataFrame],
    ns: dict[str, tuple[float, float]],
    assets: dict[str, Any],
    dev_q: dict[str, float],
    p_mult: np.ndarray | None = None,
    thr_uni: float = 70.0,
    vp_by_leg: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build exact deduplicated 3-leg 20cm records (030 & 080) for S4.2 single-slot sim."""
    frames = []
    for lg in ("L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"):
        vn = mod_map.get(lg, "BASE")
        vp = (vp_by_leg or {}).get(lg)
        df_l = leg_feat_dfs[lg] if p_mult is None else _fast_recompute_score(leg_feat_dfs[lg], lg, ns, p_mult)
        cands, _, _ = t2l.apply_table2_variant(df_l, lg, vn, dev_q, thr_uni=thr_uni, vp=vp)
        frames.append(cands)

    uni = pd.concat(frames, ignore_index=True)
    uni = uni.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    uni = uni.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)

    out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        recs = []
        for r in uni.itertuples(index=False):
            bd, c6, leg = str(r.dt)[:10], str(r.c6).zfill(6), str(r.leg)
            ex = _get_exit_cached(assets, bd, c6, leg, fm, fee)
            if ex is None:
                continue
            sid = t2l.LEG_TO_SID[leg]
            recs.append({
                "buy_date": bd, "buy_hhmm": 925, "exit_date": ex["exit_date"],
                "exit_hhmm": ex["exit_hhmm"], "code6": c6, "name": str(r.name),
                "strategy": sid.replace("s_", ""), "sid": sid, "tier": leg, "leg": leg,
                "score": float(r.score), "net_ret": ex["net_ret"], "is_untrig": False,
                "mtm_pairs_json": ex["mtm_pairs_json"], "tie_amt_bps": float(r.tie_bps),
                "v11_branch": ex["v11_branch"], "is_b2_multiday": ex["is_b2_multiday"], "d1_is_zt": ex["d1_is_zt"],
            })
        out[fm] = recs
    return pd.DataFrame(out["030"]), pd.DataFrame(out["080"])


def _slot_empty_and_shift(base_sim: dict[str, Any], var_sim: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    cal = [str(x) for x in base_sim["cal"]]
    ep_cal = [x for x in cal if lo <= x <= hi]
    bt, vt = base_sim["tdf"], var_sim["tdf"]
    bt_ep = bt[(bt["buy_date"] >= lo) & (bt["buy_date"] <= hi)] if not bt.empty else bt
    vt_ep = vt[(vt["buy_date"] >= lo) & (vt["buy_date"] <= hi)] if not vt.empty else vt

    def _hold_cnt(df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        d2i = {d: i for i, d in enumerate(ep_cal)}
        held: set[str] = set()
        for r in df.itertuples(index=False):
            i0, i1 = d2i.get(str(r.buy_date)[:10]), d2i.get(str(r.exit_date)[:10])
            if i0 is not None and i1 is not None:
                for k in range(i0, i1 + 1):
                    held.add(ep_cal[k])
        return len(held)

    b_emp = len(ep_cal) - _hold_cnt(bt_ep)
    v_emp = len(ep_cal) - _hold_cnt(vt_ep)
    bk = set(zip(bt_ep["buy_date"], bt_ep["code6"], bt_ep["sid"])) if not bt_ep.empty else set()
    vk = set(zip(vt_ep["buy_date"], vt_ep["code6"], vt_ep["sid"])) if not vt_ep.empty else set()
    return {
        "empty_days_base": int(b_emp), "empty_days_var": int(v_emp),
        "empty_days_delta": int(v_emp - b_emp),
        "dropped_trades": int(len(bk - vk)), "added_trades": int(len(vk - bk)),
    }


def main() -> None:
    t0 = time.time()
    cache = pickle.load(open(OUT_DIR / "_cache/leg_audit_cache.pkl", "rb"))
    leg_feat_dfs = cache["leg_feat_dfs"]
    dev_q = cache["dev_q"]

    d, ns, adjc, all_dts, _ = alib.load_and_verify_pit_data()
    assets = ydl.load_all_assets()
    b = pickle.load(open(t2l.COL_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    ranglu_sids = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
    leg30_6 = b["df30_9"][~b["df30_9"]["sid"].isin(ranglu_sids)].copy()
    leg80_6 = b["df80_9"][~b["df80_9"]["sid"].isin(ranglu_sids)].copy()
    rk = s2b.make_custom_rank_key(S42_PRIO, "s4_default", None)

    def _run_s42(mod_map: dict[str, str], p_mult: np.ndarray | None = None, thr_uni: float = 70.0, vp_by_leg: dict[str, dict[str, float]] | None = None):
        m30, m80 = _build_20cm_slot_df(mod_map, leg_feat_dfs, ns, assets, dev_q, p_mult=p_mult, thr_uni=thr_uni, vp_by_leg=vp_by_leg)
        d30 = pd.concat([leg30_6, m30], ignore_index=True)
        d80 = pd.concat([leg80_6, m80], ignore_index=True)
        return s2b.run_9strat_slot_sim(assets, d30, d80, rk)

    b30, b80 = _run_s42({})
    ev_base = yml.eval_sim_dual_epochs("S42_BASE", b30, b80)
    b_dev_nav = float(ev_base["DEV_2025"]["slot"]["nav"])
    b_oos_80 = float(ev_base["OOS_2026"]["slot"]["nav_80bps"])
    print(f"[S42_BASE] DEV: n={ev_base['DEV_2025']['slot']['n']} nav={b_dev_nav:.2f}x(80b {ev_base['DEV_2025']['slot']['nav_80bps']:.2f}x) mdd={ev_base['DEV_2025']['slot']['mdd_pct']:.2f}% ex3={ev_base['DEV_2025']['slot']['ex3_pct']:.2f}% | "
          f"OOS: n={ev_base['OOS_2026']['slot']['n']} nav={ev_base['OOS_2026']['slot']['nav']:.2f}x(80b {b_oos_80:.2f}x) mdd={ev_base['OOS_2026']['slot']['mdd_pct']:.2f}% ex3={ev_base['OOS_2026']['slot']['ex3_pct']:.2f}%", flush=True)

    specs: list[tuple[str, dict[str, str]]] = [
        ("S42_BASE", {}),
        ("S42_L4_A1_Hard50", {"L4_V11_DeepOpen": "A1_Hard50"}),
        ("S42_L1_A1_Hard50", {"L1_LowOpen": "A1_Hard50"}),
        ("S42_L1_A2_Hard40", {"L1_LowOpen": "A2_Hard40"}),
        ("S42_L1_A4_Tilt6", {"L1_LowOpen": "A4_LinearTilt6"}),
        ("S42_L1_A4_Tilt10", {"L1_LowOpen": "A4_LinearTilt10"}),
        ("S42_L1_B1_q80_8", {"L1_LowOpen": "B1_SiphonPen_q80_8"}),
        ("S42_L1_C1_Combo", {"L1_LowOpen": "A4_LinearTilt10+B1_SiphonPen_q80_8"}),
        ("S42_L4_A1+L1_A1", {"L4_V11_DeepOpen": "A1_Hard50", "L1_LowOpen": "A1_Hard50"}),
        ("S42_L4_A1+L1_A2", {"L4_V11_DeepOpen": "A1_Hard50", "L1_LowOpen": "A2_Hard40"}),
        ("S42_L4_A1+L1_Tilt6", {"L4_V11_DeepOpen": "A1_Hard50", "L1_LowOpen": "A4_LinearTilt6"}),
        ("S42_L4_A1+L1_Tilt10", {"L4_V11_DeepOpen": "A1_Hard50", "L1_LowOpen": "A4_LinearTilt10"}),
        ("S42_L4_A1+L1_C1", {"L4_V11_DeepOpen": "A1_Hard50", "L1_LowOpen": "A4_LinearTilt10+B1_SiphonPen_q80_8"}),
    ]

    # Precompute 50 paired base perturbations (p_mult +-15%, thr_uni +-3%) once for strict paired comparison
    rng_base = np.random.default_rng(20261204)
    pert_draws = [(rng_base.uniform(0.85, 1.15, size=8), 70.0 * float(rng_base.uniform(0.97, 1.03)),
                   {
                       "t4_cut50": 0.50 * float(rng_base.uniform(0.85, 1.15)),
                       "t4_cut40": 0.40 * float(rng_base.uniform(0.85, 1.15)),
                       "w_tilt_mult": float(rng_base.uniform(0.80, 1.20)),
                       "pen_b1": 8.0 * float(rng_base.uniform(0.80, 1.20)),
                       "q_mult": float(rng_base.uniform(0.85, 1.15)),
                   }) for _ in range(50)]
    base_pert_slot = []
    for pm, tv, _ in pert_draws:
        bp30, bp80 = _run_s42({}, p_mult=pm, thr_uni=tv)
        bep = yml.eval_sim_dual_epochs("bp", bp30, bp80)
        base_pert_slot.append((float(bep["DEV_2025"]["slot"]["nav"]), float(bep["OOS_2026"]["slot"]["nav_80bps"])))

    slot_results: dict[str, Any] = {}
    for nm, mmap in specs:
        s30, s80, ev = (b30, b80, ev_base) if nm == "S42_BASE" else (*_run_s42(mmap), None)
        if ev is None:
            ev = yml.eval_sim_dual_epochs(nm, s30, s80)
        diff_dev = _slot_empty_and_shift(b30, s30, pdl.DEV_LO, pdl.DEV_HI)
        diff_oos = _slot_empty_and_shift(b30, s30, pdl.OOS_LO, pdl.OOS_HI)

        pert_info = None
        if nm != "S42_BASE":
            beat_dev30 = beat_oos80 = beat_both_fixed = beat_both_paired = 0
            dev_n30s, oos_n30s, oos_n80s = [], [], []
            for idx_p, (pm, tv, vp_raw) in enumerate(pert_draws):
                vp_l = {
                    lg: {
                        "t4_cut50": vp_raw["t4_cut50"], "t4_cut40": vp_raw["t4_cut40"],
                        "w_tilt": (6.0 if "Tilt6" in vn else 10.0) * vp_raw["w_tilt_mult"],
                        "pen_b1": vp_raw["pen_b1"], "q_mult": vp_raw["q_mult"],
                    }
                    for lg, vn in mmap.items()
                }
                p30, p80 = _run_s42(mmap, p_mult=pm, thr_uni=tv, vp_by_leg=vp_l)
                ep = yml.eval_sim_dual_epochs("p", p30, p80)
                dn30 = float(ep["DEV_2025"]["slot"]["nav"])
                on30 = float(ep["OOS_2026"]["slot"]["nav"])
                on80 = float(ep["OOS_2026"]["slot"]["nav_80bps"])
                dev_n30s.append(dn30); oos_n30s.append(on30); oos_n80s.append(on80)
                if dn30 > b_dev_nav: beat_dev30 += 1
                if on80 > b_oos_80: beat_oos80 += 1
                if (dn30 > b_dev_nav) and (on80 > b_oos_80): beat_both_fixed += 1
                bd_p, bo_p = base_pert_slot[idx_p]
                if (dn30 > bd_p) and (on80 > bo_p): beat_both_paired += 1
            pert_info = {
                "beat_dev30_vs_fixed": f"{beat_dev30}/50 ({beat_dev30*2}%)",
                "beat_oos80_vs_fixed": f"{beat_oos80}/50 ({beat_oos80*2}%)",
                "beat_both_vs_fixed": f"{beat_both_fixed}/50 ({beat_both_fixed*2}%)",
                "beat_both_paired": f"{beat_both_paired}/50 ({beat_both_paired*2}%)",
                "beat_both_rate": round(beat_both_paired / 50.0, 2),
                "dev_nav30_med": round(float(np.median(dev_n30s)), 2),
                "oos_nav30_med": round(float(np.median(oos_n30s)), 2),
                "oos_nav80_med": round(float(np.median(oos_n80s)), 2),
                "oos_nav80_p10": round(float(np.percentile(oos_n80s, 10)), 2),
            }
        ds, os_ = ev["DEV_2025"]["slot"], ev["OOS_2026"]["slot"]
        slot_results[nm] = {"mod_map": mmap, "DEV_2025": ds, "OOS_2026": os_, "diff_dev": diff_dev, "diff_oos": diff_oos, "pert_50x": pert_info}
        p_s = f"fix={pert_info['beat_both_vs_fixed']},pair={pert_info['beat_both_paired']}" if pert_info else "BASE"
        print(
            f"  {nm:22s} | DEV: {ds['nav']:6.2f}x(80b {ds['nav_80bps']:6.2f}x) mdd={ds['mdd_pct']:5.2f}% ex3={ds['ex3_pct']:5.2f}% empΔ={diff_dev['empty_days_delta']:+3d}(-{diff_dev['dropped_trades']}/+{diff_dev['added_trades']}) | "
            f"OOS: {os_['nav']:6.2f}x(80b {os_['nav_80bps']:6.2f}x) mdd={os_['mdd_pct']:5.2f}% ex3={os_['ex3_pct']:5.2f}% empΔ={diff_oos['empty_days_delta']:+3d}(-{diff_oos['dropped_trades']}/+{diff_oos['added_trades']}) | 50x={p_s}",
            flush=True,
        )

    st_pert: dict[str, Any] = {}
    for lg, vn in [
        ("L4_V11_DeepOpen", "A1_Hard50"),
        ("L1_LowOpen", "A1_Hard50"), ("L1_LowOpen", "A2_Hard40"),
        ("L1_LowOpen", "A4_LinearTilt6"), ("L1_LowOpen", "A4_LinearTilt10"),
        ("L1_LowOpen", "B1_SiphonPen_q80_8"), ("L1_LowOpen", "A4_LinearTilt10+B1_SiphonPen_q80_8"),
    ]:
        bc, _, _ = t2l.apply_table2_variant(leg_feat_dfs[lg], lg, "BASE", dev_q)
        bev = alib.eval_standalone_d15(bc, d, adjc, all_dts, n_slots=1, sim_mode="fifo")
        b_d30, b_o80 = float(bev["dev_2025"]["nav"]), float(bev["oos_2026"]["nav_80bps"])
        rng = np.random.default_rng(20261204)
        bd_fix = bo_fix = bb_fix = bb_pair = 0
        for pm, tv, vp_raw in pert_draws:
            vp = {
                "t4_cut50": vp_raw["t4_cut50"], "t4_cut40": vp_raw["t4_cut40"],
                "w_tilt": (6.0 if "Tilt6" in vn else 10.0) * vp_raw["w_tilt_mult"],
                "pen_b1": vp_raw["pen_b1"], "q_mult": vp_raw["q_mult"],
            }
            df_p = _fast_recompute_score(leg_feat_dfs[lg], lg, ns, pm)
            cb_p, _, _ = t2l.apply_table2_variant(df_p, lg, "BASE", dev_q, thr_uni=tv)
            evb_p = alib.eval_standalone_d15(cb_p, d, adjc, all_dts, n_slots=1, sim_mode="fifo")
            cp, _, _ = t2l.apply_table2_variant(df_p, lg, vn, dev_q, thr_uni=tv, vp=vp)
            evp = alib.eval_standalone_d15(cp, d, adjc, all_dts, n_slots=1, sim_mode="fifo")
            ok_d = float(evp["dev_2025"]["nav"]) > b_d30
            ok_o = float(evp["oos_2026"]["nav_80bps"]) > b_o80
            if ok_d: bd_fix += 1
            if ok_o: bo_fix += 1
            if ok_d and ok_o: bb_fix += 1
            if (float(evp["dev_2025"]["nav"]) > float(evb_p["dev_2025"]["nav"])) and (float(evp["oos_2026"]["nav_80bps"]) > float(evb_p["oos_2026"]["nav_80bps"])):
                bb_pair += 1
        st_pert[f"{lg}::{vn}"] = {
            "beat_dev30_vs_fixed": f"{bd_fix}/50 ({bd_fix*2}%)",
            "beat_oos80_vs_fixed": f"{bo_fix}/50 ({bo_fix*2}%)",
            "beat_both_vs_fixed": f"{bb_fix}/50 ({bb_fix*2}%)",
            "beat_both_paired": f"{bb_pair}/50 ({bb_pair*2}%)",
            "beat_both_rate": round(bb_pair / 50.0, 2),
        }
        print(f"  [Standalone 50x] {lg:16s} {vn:36s} -> fixed={bb_fix}/50 ({bb_fix*2}%), paired={bb_pair}/50 ({bb_pair*2}%)", flush=True)

    b30["tdf"].to_csv(OUT_DIR / "trades_best.csv", index=False)
    (OUT_DIR / "s42_slot_and_pert.json").write_text(json.dumps({"s42_slot": slot_results, "standalone_pert_50x": st_pert}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Step 2 DONE in {time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
