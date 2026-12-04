#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_t2_kpl_helper.py — Pure PIT Table 2 Matrix Engine, Cold-Start Novelty & KPL Replay (<1100 MB RSS)."""
from __future__ import annotations

import gc
import json
import sys
from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from w8_common import FORBIDDEN_FWD_COLS, KPL_JSONL, MAINLINE_PQ, RES_CACHE

assert "yfinance" not in sys.modules, "D12 VIOLATION"

T2_COLS = [
    "n_const", "amt_share", "amt_surge_20d", "F_amt_share_1d_chg", "F_amt_share_2d_chg",
    "F_up_dn_spread_ratio", "F_up_dn_spread_ratio_2d", "F_up_dn_spread_2d_bps",
    "F_rel_spread_ratio", "F_rel_spread_ratio_2d", "F_big_core_up", "F_big_core_up5",
    "F_big_core_net", "F_big_core_up_2d", "F_zt_1d", "F_zt_breadth_2d",
    "F_20cm_elastic_cnt_2d", "F_early_seal_cnt_2d", "F_early_seal_ratio_2d", "F_consec_zt_2d",
    "F_lhb_inst_cnt_2d", "F_beacon_20cm_08_cnt_2d", "F_beacon_20cm_05_cnt_2d",
    "F_rel_strength_1d", "F_rel_strength_2d", "ex_5d_prior", "ex_10d_prior",
    "theme_r1", "theme_rel_5d", "theme_rel_10d", "other_top1_r1", "other_top1_yizi_amt_share",
    "ext_zt_amt_share", "ext_yizi_amt_share", "ext_yizi_cnt",
    "flash_avail_flag", "F_flash_1d_z60", "F_news_delta_5d", "F_news_delta_7d",
    "F_ir_z60", "F_broker_z60", "us_ret_1d", "F_us_decouple_signal",
    "F_rotation_velocity", "F_catalyst_waves_10d", "F_news_to_flow_spiral",
    "F_spiral_break_alert", "F_diffusion_new_5d", "F_diffusion_relay_5d",
    "rk_amt_sh_2d_chg", "rk_spread_2d", "rk_rel_2d", "rk_rot_vel",
    "score_track2_money", "score_track4_reflex",
]


def _add_causal_t2_transitions_and_cold(mats: dict[str, np.ndarray], T: int, K: int) -> None:
    def g(k: str, d: float = 0.0) -> np.ndarray:
        return np.nan_to_num(mats[k], nan=d).astype(np.float32)

    # Layer A (15:00 causal without LHB/beacon/evening reg)
    fl_av = g("flash_avail_flag", 0.0) > 0.5
    sc_m_la = np.clip(
        (g("rk_amt_sh_2d_chg", 0.5) * 12.0 + np.clip((g("amt_surge_20d", 1.0) - 1.0) / 0.8, 0.0, 1.0) * 6.0
         + np.clip(g("F_rel_spread_ratio_2d", 0.0), 0.0, 1.0) * 10.0 + g("rk_spread_2d", 0.5) * 6.0
         + np.clip(g("F_big_core_up_2d", 0.0) / 8.0, 0.0, 1.0) * 8.0
         + np.clip(g("F_zt_breadth_2d", 0.0) / 10.0, 0.0, 1.0) * 8.0 + np.clip(g("F_20cm_elastic_cnt_2d", 0.0) / 5.0, 0.0, 1.0) * 6.0
         + np.clip(g("F_early_seal_ratio_2d", 0.0) / 0.5, 0.0, 1.0) * 6.0 + np.clip(g("F_consec_zt_2d", 0.0) / 4.0, 0.0, 1.0) * 6.0
         + g("rk_rel_2d", 0.5) * 4.0) / 72.0 * 100.0, 0.0, 100.0
    ).astype(np.float32)
    rsp2, sp2, zt2, bc_up2 = g("F_rel_spread_ratio_2d"), g("F_up_dn_spread_ratio_2d"), g("F_zt_breadth_2d"), g("F_big_core_up_2d")
    nd7, f1z, ir_z = g("F_news_delta_7d"), g("F_flash_1d_z60"), g("F_ir_z60")
    m_strong = (sc_m_la >= 46.0) & ((g("F_amt_share_2d_chg") > 0.0) | (rsp2 >= 0.20)) & ((zt2 >= 2.0) | (bc_up2 >= 2.0))
    info_inc = fl_av & ((nd7 >= 0.30) | (f1z >= 0.65) | (ir_z >= 1.0))
    info_hot = fl_av & ((nd7 >= 0.70) | (f1z >= 1.20))
    bleed = ((g("F_up_dn_spread_ratio") <= -0.10) | (g("F_big_core_net") <= -3.0)) & ((g("F_amt_share_1d_chg") < 0.0) | (g("F_rel_spread_ratio") < 0.0))
    la_qc = np.where(bleed, 4.0, 0.0)
    la_qc = np.where(info_hot & (~m_strong) & (sp2 <= 0.05) & (rsp2 <= 0.08), 3.0, la_qc)
    la_qc = np.where(m_strong & (~info_inc), 2.0, la_qc)
    la_qc = np.where(m_strong & info_inc, 1.0, la_qc).astype(np.float32)
    mats["la_q_code"] = la_qc
    mats["la_score_t4"] = np.clip(sc_m_la * 0.55 + np.where(la_qc == 1, 13, np.where(la_qc == 2, 7, np.where(la_qc == 3, -18, np.where(la_qc == 4, -14, 0)))) + np.clip(g("F_news_to_flow_spiral") / 3.0, 0, 1) * 11.0 - (g("F_spiral_break_alert") > 0.5) * 14.0, 0.0, 100.0).astype(np.float32)

    for pfx, qk, t4k in [("", "q_code", "score_track4_reflex"), ("la_", "la_q_code", "la_score_t4")]:
        qc = g(qk, 0.0)
        qp1 = np.zeros((T, K), dtype=np.float32); qp1[1:] = qc[:-1]
        hq2 = np.zeros((T, K), dtype=bool); hq1 = np.zeros((T, K), dtype=bool); h12 = np.zeros((T, K), dtype=bool)
        for lag in (1, 2, 3):
            sp = np.zeros((T, K), dtype=np.float32); sp[lag:] = qc[:-lag]
            hq2 |= (sp == 2.0); hq1 |= (sp == 1.0); h12 |= ((sp == 1.0) | (sp == 2.0))
        q1s = np.zeros((T, K), dtype=np.float32); q12s = np.zeros((T, K), dtype=np.float32)
        for t in range(T):
            i1 = qc[t] == 1.0; i12 = (qc[t] == 1.0) | (qc[t] == 2.0)
            q1s[t] = np.where(i1, (q1s[t - 1] + 1.0) if t > 0 else 1.0, 0.0)
            q12s[t] = np.where(i12, (q12s[t - 1] + 1.0) if t > 0 else 1.0, 0.0)
        mats[f"{pfx}q1_streak"] = q1s
        mats[f"{pfx}q1q2_streak"] = q12s
        mats[f"{pfx}trans_q2_to_q1"] = ((qc == 1.0) & hq2).astype(np.float32)
        mats[f"{pfx}trans_q0_to_q1"] = ((qc == 1.0) & (qp1 == 0.0)).astype(np.float32)
        mats[f"{pfx}trans_q1_to_q3q4"] = (((qc == 3.0) | (qc == 4.0)) & hq1).astype(np.float32)
        mats[f"{pfx}trans_q1q2_to_brk"] = ((g("F_spiral_break_alert") > 0.5) & h12).astype(np.float32)
        t4 = g(t4k, 50.0)
        t4p3 = np.full((T, K), 50.0, dtype=np.float32)
        if T > 3:
            t4p3[3:] = t4[:-3]
        mats[f"{pfx}t4_chg3"] = (t4 - t4p3).astype(np.float32)

    # 20-60d Cold-Start Novelty & Jump
    zt1 = g("F_zt_1d", 0.0)
    t4 = g("score_track4_reflex", 50.0)
    ash = g("amt_share", 0.0)
    zt1_p5, zt1_p20, zt1_p60 = np.zeros((T, K), dtype=np.float32), np.zeros((T, K), dtype=np.float32), np.zeros((T, K), dtype=np.float32)
    dormant = np.zeros((T, K), dtype=np.float32)
    t4_j1, t4_j3 = np.zeros((T, K), dtype=np.float32), np.zeros((T, K), dtype=np.float32)
    cs_zt = np.vstack([np.zeros((1, K), dtype=np.float64), np.cumsum(zt1, axis=0, dtype=np.float64)])
    for t in range(1, T):
        zt1_p5[t] = (cs_zt[t] - cs_zt[max(0, t - 5)]).astype(np.float32)
        zt1_p20[t] = (cs_zt[t] - cs_zt[max(0, t - 20)]).astype(np.float32)
        zt1_p60[t] = (cs_zt[t] - cs_zt[max(0, t - 60)]).astype(np.float32)
        t4_j1[t] = t4[t] - t4[t - 1]
        t4_j3[t] = t4[t] - t4[max(0, t - 3)]
    cur_d = np.full(K, 60.0, dtype=np.float32)
    for t in range(T):
        dormant[t] = cur_d
        cur_d = np.where(zt1[t] >= 1.5, 0.0, np.minimum(cur_d + 1.0, 60.0))
    mats["zt1_prev5"] = zt1_p5
    mats["zt1_prev20"] = zt1_p20
    mats["zt1_prev60"] = zt1_p60
    mats["dormant_days"] = dormant
    mats["t4_jump1d"] = t4_j1
    mats["t4_jump3d"] = t4_j3
    mats["cold_ign"] = (np.minimum(zt1, 6.0) * np.log1p(dormant) / (1.0 + zt1_p20 / 3.0)).astype(np.float32)


def load_t2_ctx_w8(cutoff: str) -> dict[str, Any]:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    all_cols = pq.ParquetFile(MAINLINE_PQ).schema.names
    assert FORBIDDEN_FWD_COLS.isdisjoint(T2_COLS)
    use_cols = ["trade_date", "theme_layer", "theme_id", "quadrant"] + [c for c in T2_COLS if c in all_cols]
    df = pd.read_parquet(MAINLINE_PQ, columns=use_cols)
    df = df[df["trade_date"].astype(str) <= cutoff].copy()
    q_map = {"Q0_Neutral": 0.0, "Q1_Resonance": 1.0, "Q2_StealthFlow": 2.0, "Q3_EmptyNoise": 3.0, "Q4_BleedSource": 4.0}
    df["q_code"] = df["quadrant"].map(q_map).fillna(0.0).astype(np.float32)

    npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    cal = [str(d) for d in npz["cal"] if str(d) <= cutoff]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    codes = np.array([str(c).zfill(6) for c in npz["codes"]], dtype="<U6")
    c2j = {str(c): j for j, c in enumerate(codes)}
    sw2_list = [str(x) for x in npz["sw2_list"]]
    sub_ids = [str(x) for x in npz["sub_ids"]]
    stock_sw2 = npz["stock_sw2"][:T].astype(np.int16)
    sub_mask = npz["sub_mask"][:T].astype(np.uint64)
    del npz

    def _to_mats(layer: str, id_list: list[str]) -> dict[str, np.ndarray]:
        id_map = {s: i for i, s in enumerate(id_list)}
        K = len(id_list)
        sub_df = df[df["theme_layer"] == layer]
        ti = sub_df["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        ki = sub_df["theme_id"].astype(str).map(id_map).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (ki >= 0)
        ti, ki = ti[ok], ki[ok]
        mats: dict[str, np.ndarray] = {}
        for col in T2_COLS + ["q_code"]:
            if col not in sub_df.columns:
                continue
            arr = np.full((T, K), np.nan, dtype=np.float32)
            arr[ti, ki] = pd.to_numeric(sub_df[col], errors="coerce").to_numpy(np.float32)[ok]
            mats[col] = arr
        _add_causal_t2_transitions_and_cold(mats, T, K)
        return mats

    sw2_mats = _to_mats("SW2", sw2_list)
    sub_mats = _to_mats("SUB_THEME", sub_ids)
    del df
    gc.collect()

    act_sub = np.nan_to_num(sub_mats["n_const"], nan=0.0) >= 5.0
    sub_qc = np.nan_to_num(sub_mats["q_code"], nan=0.0)
    sub_la_qc = np.nan_to_num(sub_mats["la_q_code"], nan=0.0)
    sub_t4 = np.where(act_sub, np.nan_to_num(sub_mats["score_track4_reflex"], nan=0.0), -1.0)
    sub_t4_s = np.sort(sub_t4, axis=1)[:, ::-1]
    mkt_ctx = {
        "t2_mkt_q1_cnt": ((sub_qc == 1.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_la_mkt_q2_cnt": ((sub_la_qc == 2.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_mkt_q3_cnt": ((sub_qc == 3.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_mkt_q4_cnt": ((sub_qc == 4.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_mkt_brk_cnt": ((np.nan_to_num(sub_mats["F_spiral_break_alert"], nan=0.0) > 0.5) & act_sub).sum(axis=1).astype(np.float32),
        "t2_mkt_top1_vs_5_gap": (sub_t4_s[:, 0] - sub_t4_s[:, 4]).astype(np.float32),
    }
    return {
        "cal": cal, "T": T, "d2i": d2i, "codes": codes, "c2j": c2j,
        "sw2_list": sw2_list, "sub_ids": sub_ids,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "sw2_mats": sw2_mats, "sub_mats": sub_mats, "mkt_ctx": mkt_ctx,
    }


def replay_kpl_pit(cand_dates: np.ndarray, cand_c6: np.ndarray, zt_lk: dict[tuple[str, str], tuple], cal: list[str], cutoff: str) -> dict[str, np.ndarray]:
    """Chronological KPL replay (2018-04-03..cutoff) + intra-KPL earliest-seal leader ranking."""
    kpl_by_d: dict[str, list[tuple[str, list[str]]]] = {}
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            ds = str(obj["date"])[:10]
            if ds > cutoff:
                continue
            plist = []
            for p in obj.get("plates", []):
                pn = str(p.get("plate", "")).strip()
                c6s = [str(s[0]).zfill(6) for s in p.get("stocks", []) if s]
                if pn and c6s:
                    plist.append((pn, c6s))
            if plist:
                kpl_by_d[ds] = plist

    plate_hist: dict[str, deque[int]] = defaultdict(deque)
    plate_last_ti: dict[str, int] = {}
    stk_hist: dict[str, deque[int]] = defaultdict(deque)
    pre_dates = sorted(d for d in kpl_by_d if d < cal[0])
    for pi, ds in enumerate(pre_dates):
        tn = pi - len(pre_dates)
        seen = set()
        for pn, c6s in kpl_by_d[ds]:
            plate_last_ti[pn] = tn
            plate_hist[pn].append(tn)
            while plate_hist[pn] and plate_hist[pn][0] <= tn - 60:
                plate_hist[pn].popleft()
            seen.update(c6s)
        for c6 in seen:
            stk_hist[c6].append(tn)
            while stk_hist[c6] and stk_hist[c6][0] <= tn - 20:
                stk_hist[c6].popleft()

    cand_keys = set(zip(cand_dates.tolist(), cand_c6.tolist()))
    kpl_rec: dict[tuple[str, str], dict[str, Any]] = {}
    for ti, ds in enumerate(cal):
        plist = kpl_by_d.get(ds, [])
        seen_today = set()
        stk_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for pn, c6s in plist:
            lt = plate_last_ti.get(pn, -999)
            dorm = min(120, ti - lt) if lt > -900 else 120
            dq = plate_hist[pn]
            while dq and dq[0] <= ti - 60:
                dq.popleft()
            f5 = sum(1 for x in dq if x >= ti - 5)
            f20 = sum(1 for x in dq if x >= ti - 20)
            plate_last_ti[pn] = ti
            dq.append(ti)

            mem = []
            for ord_i, c6 in enumerate(c6s, 1):
                seen_today.add(c6)
                zv = zt_lk.get((ds, c6))
                if zv is not None:
                    mem.append((c6, ord_i, *zv))
            zt_c = len(mem)
            if zt_c == 0:
                continue
            fb_c = sum(1 for x in mem if x[3] == 1)
            max_bd = max(x[3] for x in mem)
            n20 = sum(1 for x in mem if x[5] == 1)
            nyz = sum(1 for x in mem if x[4] == 1)
            early_r = sum(1 for x in mem if x[2] <= 1800.0) / zt_c
            tot_bps = sum(x[7] for x in mem)
            cold_ign = float(min(zt_c, 6) * np.log1p(dorm) / (1.0 + f20 / 2.0))
            s_by_t = sorted(mem, key=lambda x: (x[2], -x[6], -x[7], x[0]))
            fmv_rk = {x[0]: r for r, x in enumerate(sorted(mem, key=lambda x: (-x[6], x[0])), 1)}
            fb_rk = {x[0]: r for r, x in enumerate([x for x in s_by_t if x[3] == 1], 1)}
            for pt, mr in enumerate(s_by_t, 1):
                c6 = mr[0]
                if (ds, c6) not in cand_keys:
                    continue
                yz_ah = sum(1 for x in s_by_t if x[0] != c6 and x[4] == 1)
                stk_p[c6].append({
                    "pn": pn, "zt_cnt": zt_c, "fb_cnt": fb_c, "max_bd": max_bd, "dormant": dorm,
                    "f5": f5, "f20": f20, "early_r": early_r, "n20": n20, "nyz": nyz, "tot_bps": tot_bps,
                    "cold_ign": cold_ign, "t_rk": pt, "fb_rk": fb_rk.get(c6, 99), "yz_ah": yz_ah,
                    "fmv_rk": fmv_rk[c6], "sole20": 1 if (mr[5] == 1 and n20 == 1) else 0,
                })
        for c6, pinfos in stk_p.items():
            bp = max(pinfos, key=lambda d: (d["zt_cnt"], d["cold_ign"], -d["t_rk"]))
            bc = max(pinfos, key=lambda d: (d["cold_ign"], d["zt_cnt"]))
            dq_s = stk_hist[c6]
            while dq_s and dq_s[0] <= ti - 20:
                dq_s.popleft()
            kpl_rec[(ds, c6)] = {
                "hit": 1, "n_pl": len(pinfos), "pn": bp["pn"], "zt_cnt": bp["zt_cnt"], "fb_cnt": bp["fb_cnt"],
                "max_bd": bp["max_bd"], "dorm": bp["dormant"], "f5": bp["f5"], "f20": bp["f20"],
                "early_r": bp["early_r"], "n20": bp["n20"], "tot_bps": bp["tot_bps"],
                "cold_ign": bc["cold_ign"], "t_rk": min(d["t_rk"] for d in pinfos),
                "fb_rk": min(d["fb_rk"] for d in pinfos), "yz_ah": bp["yz_ah"],
                "fmv_rk": min(d["fmv_rk"] for d in pinfos), "sole20": max(d["sole20"] for d in pinfos),
                "sh5": sum(1 for x in dq_s if x >= ti - 5), "sh20": len(dq_s),
            }
        for c6 in seen_today:
            dq_s = stk_hist[c6]
            while dq_s and dq_s[0] <= ti - 20:
                dq_s.popleft()
            dq_s.append(ti)

    M = len(cand_dates)
    out = {
        "kpl_hit_today": np.zeros(M, dtype=np.int8), "kpl_n_plates": np.zeros(M, dtype=np.int16),
        "kpl_best_plate": np.empty(M, dtype=object),
        "kpl_best_zt_cnt": np.zeros(M, dtype=np.int16), "kpl_best_fb_cnt": np.zeros(M, dtype=np.int16),
        "kpl_best_max_board": np.zeros(M, dtype=np.int16), "kpl_best_dormant": np.full(M, 120, dtype=np.int16),
        "kpl_best_freq_5d": np.zeros(M, dtype=np.int16), "kpl_best_freq_20d": np.zeros(M, dtype=np.int16),
        "kpl_best_early_ratio": np.zeros(M, dtype=np.float32), "kpl_best_20cm_cnt": np.zeros(M, dtype=np.int16),
        "kpl_best_amt_mkt_bps": np.zeros(M, dtype=np.float32), "kpl_best_cold_ign": np.zeros(M, dtype=np.float32),
        "intra_kpl_time_rk": np.full(M, 99, dtype=np.int16), "intra_kpl_fb_time_rk": np.full(M, 99, dtype=np.int16),
        "intra_kpl_n_yizi_ahead": np.zeros(M, dtype=np.int16), "intra_kpl_seal_fmv_rk": np.full(M, 99, dtype=np.int16),
        "intra_kpl_is_sole_20cm": np.zeros(M, dtype=np.int8),
        "kpl_stk_hit_5d": np.zeros(M, dtype=np.int16), "kpl_stk_hit_20d": np.zeros(M, dtype=np.int16),
    }
    out["kpl_best_plate"][:] = ""
    for ri, (ds, c6) in enumerate(zip(cand_dates, cand_c6)):
        r = kpl_rec.get((str(ds), str(c6)))
        if not r:
            continue
        out["kpl_hit_today"][ri] = 1
        out["kpl_n_plates"][ri] = r["n_pl"]
        out["kpl_best_plate"][ri] = r["pn"]
        out["kpl_best_zt_cnt"][ri] = r["zt_cnt"]
        out["kpl_best_fb_cnt"][ri] = r["fb_cnt"]
        out["kpl_best_max_board"][ri] = r["max_bd"]
        out["kpl_best_dormant"][ri] = r["dorm"]
        out["kpl_best_freq_5d"][ri] = r["f5"]
        out["kpl_best_freq_20d"][ri] = r["f20"]
        out["kpl_best_early_ratio"][ri] = r["early_r"]
        out["kpl_best_20cm_cnt"][ri] = r["n20"]
        out["kpl_best_amt_mkt_bps"][ri] = r["tot_bps"]
        out["kpl_best_cold_ign"][ri] = r["cold_ign"]
        out["intra_kpl_time_rk"][ri] = r["t_rk"]
        out["intra_kpl_fb_time_rk"][ri] = r["fb_rk"]
        out["intra_kpl_n_yizi_ahead"][ri] = r["yz_ah"]
        out["intra_kpl_seal_fmv_rk"][ri] = r["fmv_rk"]
        out["intra_kpl_is_sole_20cm"][ri] = r["sole20"]
        out["kpl_stk_hit_5d"][ri] = r["sh5"]
        out["kpl_stk_hit_20d"][ri] = r["sh20"]
    return out
