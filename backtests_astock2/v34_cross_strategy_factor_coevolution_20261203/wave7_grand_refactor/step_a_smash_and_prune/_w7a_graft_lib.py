#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_graft_lib.py — Continuous 0.1-pt PWL atomic graft library, Policy Super-Amplifier & W7A exit hook."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from _w7a_common import CACHE_DIR, W2B_DIR, W5_DIR, W6B_DIR, gcol, pwl

for _p in (str(W5_DIR), str(W6B_DIR), str(W2B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w5_sim_engine as sim_e  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w6_audit_and_report as war  # noqa: E402


def patch_w7a_exit(ext_zt_w6b: bool = True) -> None:
    if getattr(sim_e, "_w7a_patched", False):
        sim_e._w7a_ext_zt = ext_zt_w6b
        return
    orig_fn = sim_e._w6b_orig_exit if getattr(sim_e, "_w6b_patched", False) else sim_e.eval_w5_t2_exit

    def _wrapped(pos: dict[str, Any], t: int, hub: dict[str, Any], siphon: Any, slim_ctx: Any, exit_cfg: dict[str, Any]) -> tuple[bool, str]:
        ov_map = exit_cfg.get("per_sig_hold") or {}
        key = (pos.get("strat"), int(pos.get("sig_t", -1)), int(pos.get("m", -1)))
        hb = int(ov_map.get(key, pos["H_base"]))
        if pos.get("strat") == "W6B":
            m = int(pos["m"])
            age = t - int(pos["ent_t"]) + 1
            is_zt = bool(hub["is_zt"][t, m])
            if getattr(sim_e, "_w7a_ext_zt", True):
                trig = (age >= hb) and ((not is_zt) or (age >= hb + 5))
            else:
                trig = age >= hb
            return trig, (f"FIXED_H{hb}" if trig else "")
        if hb != int(pos["H_base"]) and str(exit_cfg.get("mode", "FIXED")) == "FIXED":
            age = t - int(pos["ent_t"]) + 1
            return (age >= hb), (f"TIME_EXIT_{hb}D" if age >= hb else "")
        return orig_fn(pos, t, hub, siphon, slim_ctx, exit_cfg)

    sim_e.eval_w5_t2_exit = _wrapped
    sim_e._w7a_ext_zt = ext_zt_w6b
    sim_e._w7a_patched = True


def compute_base_scores(dfs: dict[str, pd.DataFrame], hub: dict[str, Any]) -> dict[str, np.ndarray]:
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["s1"] = w2be.recompute_s1_buyable_post_1127(dfs["s1"], hub)
    return {
        "s1": gcol(dfs["s1"], "sc_C_sector_leader"),
        "s2": harn.score_from_terms(dfs["s2"], "sc_orig", s2_t, 1.0),
        "s3": gcol(dfs["s3"], "score"),
        "s4": harn.score_from_terms(dfs["s4"], "orig_sc", s4_t, 1.0),
        "w6b": gcol(dfs["w6b"], "sc_w6b_base"),
    }


def load_w7a_tags(hub: dict[str, Any], dfs: dict[str, pd.DataFrame]) -> dict[tuple[int, int], bool]:
    tp = pd.read_parquet(CACHE_DIR / "v33_ref_tag_pairs.parquet")
    v3_map = {f.upper(): dfs[f] for f in ("s1", "s2", "s3", "s4")}
    return war.build_tags_from_pairs(list(zip(tp["date"].astype(str), tp["ticker"].astype(str))), hub, v3_map)


def build_w6b_queue(df_w6b: pd.DataFrame, hub: dict[str, Any], sc_arr: np.ndarray, min_thr: float = 54.0) -> dict[int, list[dict[str, Any]]]:
    d2i, t2m, T = hub["d2i"], hub["t2m"], int(hub["T"])
    ok = df_w6b["w6b_ok"].to_numpy(bool) & (np.asarray(sc_arr, float) >= min_thr)
    rows = []
    for idx in np.flatnonzero(ok):
        sd = str(df_w6b["sig_date"].iloc[idx])
        ed = str(df_w6b["t2_date"].iloc[idx])
        sig_t, ent_t = d2i.get(sd, -1), d2i.get(ed, -1)
        tk = str(df_w6b["ticker"].iloc[idx])
        m = t2m.get(tk, -1)
        if sig_t < 0 or ent_t < 0 or ent_t >= T - 1 or m < 0:
            continue
        rows.append({
            "ent_t": ent_t, "sig_t": sig_t, "m": m, "code": str(df_w6b["code6"].iloc[idx]).zfill(6),
            "ticker": tk, "score": float(sc_arr[idx]), "tie": float(sc_arr[idx]),
            "buy_mode": "OPEN", "p_in": float(df_w6b["w6b_p_in"].iloc[idx]),
            "name": str(df_w6b["name"].iloc[idx]), "sw2": str(df_w6b["best_sub_id"].iloc[idx]),
            "gap_pct": round(float(df_w6b["t2_op_ret"].iloc[idx]) * 100.0, 2) if pd.notna(df_w6b["t2_op_ret"].iloc[idx]) else 0.0,
            "d1_amt_yi": float(df_w6b["amt_yi"].iloc[idx]), "is_20": bool(int(df_w6b["is_20cm"].iloc[idx]) == 1),
        })
    if not rows:
        return {}
    sub = pd.DataFrame(rows).sort_values(["ent_t", "score", "code"], ascending=[True, False, True], kind="mergesort")
    q: dict[int, list[dict[str, Any]]] = {}
    for et, grp in sub.groupby("ent_t", sort=False):
        q[int(et)] = [{**r._asdict(), "rank": rk} for rk, r in enumerate(grp.itertuples(index=False), 1)]
    return q


def build_pol_amp_delta_and_holds(
    df: pd.DataFrame, hub: dict[str, Any], fam: str, scale: float = 1.0,
    date_col: str = "date", base_h: int = 10, amp_h: int = 15,
) -> tuple[np.ndarray, dict[tuple[str, int, int], int]]:
    s1_15 = gcol(df, "pol_amp_s1_win15", 0.0)
    mac5 = gcol(df, "pol_amp_macro_5d", 0.0)
    tm = gcol(df, "pol_amp_tech_match", 0.0)
    crk5 = gcol(df, "pol_amp_crack_5d", 0.0)
    sup = gcol(df, "pol_amp_super_score", 0.0)
    delta = scale * (
        pwl(s1_15, [0.0, 1.0, 2.0], [0.0, 1.4, 2.0])
        + pwl(mac5, [0.0, 1.5, 4.0, 8.0], [0.0, 0.8, 1.8, 2.4])
        + pwl(tm, [0.0, 1.5, 4.0], [0.0, 0.8, 1.5])
        - pwl(crk5, [0.0, 1.0, 2.5], [0.0, 0.8, 1.8])
    )
    amp_mask = (sup >= 2.0) | (s1_15 >= 1.0) | (mac5 >= 2.0)
    hold_map: dict[tuple[str, int, int], int] = {}
    d2i, t2m = hub["d2i"], hub["t2m"]
    for idx in np.flatnonzero(amp_mask):
        st = d2i.get(str(df[date_col].iloc[idx])[:10], -1)
        m = t2m.get(str(df["ticker"].iloc[idx]), -1)
        if st >= 0 and m >= 0:
            hold_map[(fam, st, m)] = int(amp_h)
    return np.round(delta, 1), hold_map


def graft_delta(df: pd.DataFrame, kind: str, scale: float = 1.0) -> np.ndarray:
    if kind == "erbo_atom":
        b20 = gcol(df, "d1_bias_ma20", gcol(df, "dist_ma20", 0.05))
        vc = gcol(df, "d1_vol_compress", gcol(df, "vol_contraction_3v20", 1.0))
        q1s = gcol(df, "t2_bsub_q1_streak", 0.0)
        q1d = gcol(df, "t2_bsub_trans_q1_q34", 0.0)
        d = (pwl(b20, [-0.08, 0.02, 0.08, 0.16, 0.28], [0.8, 1.2, 0.8, -0.5, -1.6])
             + pwl(vc, [0.4, 0.7, 1.0, 1.5], [0.8, 0.4, 0.0, -0.6])
             + pwl(q1s, [0.0, 1.0, 3.0, 6.0], [0.0, 0.9, 1.0, -0.3])
             - np.where(q1d > 0.5, 1.5, 0.0))
    elif kind == "cm20_atom":
        el20 = gcol(df, "t2_bsub_el20_2d", 0.0)
        bcn = gcol(df, "t2_bcn_rel_net_mkt_bps_max", gcol(df, "t2_bsub_bcn08", 0.0) + 0.5 * gcol(df, "t2_sw2_bcn05", 0.0))
        t4c = gcol(df, "t2_bsub_t4_chg3", 0.0)
        is20 = gcol(df, "is_20cm", gcol(df, "d2_is_20cm", 0.0))
        d = (pwl(el20, [0.0, 1.0, 3.0, 6.0], [-0.2, 0.4, 1.1, 1.5])
             + pwl(bcn, [0.0, 0.4, 1.5, 3.0], [0.0, 0.5, 1.0, 1.3])
             + pwl(t4c, [-6.0, 0.0, 6.0, 15.0], [-0.5, 0.1, 0.8, 1.2])
             + pwl(is20, [0.0, 1.0], [0.0, 0.4]))
    elif kind == "w6a_base":
        sc_t4 = gcol(df, "t2_scis_t4", gcol(df, "mr_scis_t4", 0.0))
        sc_as = gcol(df, "t2_scis_amt_surge", gcol(df, "mr_scis_amtsrg", 0.0))
        sc_wv = gcol(df, "t2_scis_waves10", 0.0)
        d_sp2 = gcol(df, "t2_dual_sp2", gcol(df, "mr_dual_F_up_dn_spread_ratio_2d", 0.0))
        ex10 = gcol(df, "t2_bsub_ex10_prior", gcol(df, "mr_bsub_ex_10d_prior", 0.0))
        d = (pwl(sc_t4, [-10.0, 0.0, 12.0, 25.0], [-0.4, 0.0, 0.8, 1.2])
             + pwl(sc_as, [-0.5, 0.0, 0.4, 1.0], [-0.3, 0.0, 0.5, 0.9])
             + pwl(sc_wv, [-1.0, 0.0, 1.5, 3.0], [-0.3, 0.0, 0.6, 1.0])
             + pwl(d_sp2, [-0.3, 0.0, 0.35, 0.7], [-0.5, 0.0, 0.7, 1.1])
             + pwl(ex10, [-0.03, 0.05, 0.14], [0.5, -0.2, -1.0]))
    elif kind == "s3_lead":
        zt20 = gcol(df, "d2_zt_cnt_20d", 0.0)
        hr30 = gcol(df, "d2_hr30_t", 1.6)
        rk = gcol(df, "d4_c_sec_rank", 10.0)
        d = (pwl(zt20, [0.0, 1.0, 3.0, 6.0], [-0.2, 0.4, 1.0, 0.8])
             + pwl(hr30, [1.3, 1.65, 1.85], [-0.6, 0.1, 0.7])
             + pwl(rk, [1.0, 3.0, 8.0, 20.0], [0.8, 0.4, 0.0, -0.5]))
    elif kind == "s4_us":
        usc = gcol(df, "d6_us_scissor_20d", 0.0)
        usd = gcol(df, "t2_bsub_us_dec", gcol(df, "mr_bsub_F_us_decouple_signal", 0.0))
        usr = gcol(df, "t2_bsub_us_ret1", 0.0)
        d = (pwl(usc, [-0.08, 0.0, 0.06, 0.15], [-0.5, 0.0, 0.9, 1.4])
             + pwl(usd, [-0.5, 0.0, 0.8, 2.0], [0.0, 0.1, 0.7, 1.2])
             + pwl(usr, [-0.02, 0.0, 0.025], [-0.3, 0.0, 0.5]))
    elif kind == "w6b_coiled":
        p60 = gcol(df, "d1_pos60", 0.5)
        r5 = gcol(df, "d1_ret5", 0.02)
        clv = gcol(df, "d1_clv", 0.5)
        lasa = gcol(df, "d3_lhasa_max_10d", 0.0)
        ex10 = gcol(df, "t2_bsub_ex10_prior", 0.0)
        d = (pwl(p60, [0.15, 0.45, 0.75, 0.95], [0.8, 0.5, -0.2, -1.0])
             + pwl(r5, [-0.08, -0.01, 0.06, 0.16], [0.6, 0.3, -0.3, -1.2])
             + pwl(clv, [0.2, 0.6, 0.95], [0.4, 0.0, -0.9])
             + pwl(lasa, [0.04, 0.14, 0.28], [0.2, -0.3, -1.1])
             + pwl(ex10, [-0.02, 0.06, 0.14], [0.4, -0.2, -1.0]))
    else:
        raise ValueError(f"Unknown graft kind: {kind}")
    return np.round(scale * d, 1)
