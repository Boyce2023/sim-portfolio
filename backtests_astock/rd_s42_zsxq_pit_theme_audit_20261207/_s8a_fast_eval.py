#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s8a_fast_eval.py — Exact cached evaluator, tracker snapshots, and in-memory step7a for 2to3 final audit."""
from __future__ import annotations

import bisect
import datetime
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

DIR = Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

from _s7b_common import (  # noqa: E402
    AUDIT_DIR, CUTOFF, EPOCHS, KPL_NEW, KPL_OLD, REBUILD_PKL, S42_BUNDLE_PKL,
    SIM, TRIB_PKL, load_daily_ashare, load_kpl_days, sim_single_slot_s42,
)
from _s7b_kpl_trackers import EVENT_BASKET_23, MA_PAT, NON_THEME, split_terms  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import fast_2to3_today as f23  # noqa: E402
import fast_shadow_4piece_today as sh21  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import part2_true_future_pnl as p2pnl  # noqa: E402
import replay_helpers as rh  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
from step7a_build_upgraded_plate_jsonl import FAM_TO_CANON_CN  # noqa: E402
from _three_way_theme_lib import EV_PQ, SUB_TO_FAM  # noqa: E402

ALL_TERMS = ("p1_1", "p2_1", "p2_2", "p2_4", "u1", "u2", "u3")


def build_zsxq_lookup_df(ev_df: pd.DataFrame) -> dict[str, dict[str, tuple[list[str], list[int]]]]:
    """Build strict-PIT ZSXQ (c6 -> fam -> (dts, cum_cnts)) from a DataFrame (supports physical truncation)."""
    ev = ev_df.copy()
    ev["code6"] = ev["code6"].astype(str).str.zfill(6)
    ev["dt"] = ev["activation_date"].astype(str).str[:10]
    ev["fam"] = ev["sub_id"].map(SUB_TO_FAM).fillna(ev["sub_id"])
    ev = ev.sort_values(["code6", "sub_id", "dt"])
    ev["prev_cnt"] = ev.groupby(["code6", "sub_id"])["cum_cnt"].shift(1).fillna(0).astype(int)
    ev["delta"] = (ev["cum_cnt"].astype(int) - ev["prev_cnt"]).clip(lower=0)
    fam_daily = ev.groupby(["code6", "fam", "dt"], as_index=False)["delta"].sum()
    fam_daily = fam_daily.sort_values(["code6", "fam", "dt"])
    fam_daily["fam_cum"] = fam_daily.groupby(["code6", "fam"])["delta"].cumsum()
    out: dict[str, dict[str, tuple[list[str], list[int]]]] = defaultdict(dict)
    for (c6, fam), g in fam_daily.groupby(["code6", "fam"], sort=False):
        out[c6][fam] = (g["dt"].tolist(), g["fam_cum"].astype(int).tolist())
    return out


def zsxq_fam_cnts(zsxq_by_c6: dict, c6: str, asof_dt: str) -> dict[str, int]:
    fmap = zsxq_by_c6.get(c6)
    if not fmap:
        return {}
    out: dict[str, int] = {}
    for fam, (dts, cnts) in fmap.items():
        idx = bisect.bisect_right(dts, asof_dt) - 1
        if idx >= 0 and cnts[idx] > 0:
            out[fam] = cnts[idx]
    return out


def prepare_post_kpl_cache(
    kpl_lines: list[str],
    zsxq_by_c6: dict,
    burst_range: tuple[int, int] = (10, 30),
) -> dict[str, Any]:
    """Precompute exact step7a inputs for post-cutoff days across burst lookback windows."""
    dates_all = [str(json.loads(ln).get("date", ""))[:10] for ln in kpl_lines]
    pre_days: dict[str, list[dict[str, Any]]] = {}
    post_items: list[dict[str, Any]] = []
    b_lo, b_hi = burst_range
    for i, ln in enumerate(kpl_lines):
        d = json.loads(ln)
        dt = str(d.get("date", ""))[:10]
        pls = d.get("plates", [])
        if dt < CUTOFF:
            if dt and pls:
                pre_days[dt] = pls
            continue
        stk_orig_plate: dict[str, tuple[str, list]] = {}
        for p in pls:
            pn = str(p.get("plate", "") or "").strip()
            for s in p.get("stocks", []):
                if not s:
                    continue
                c6 = str(s[0]).strip()[:6].zfill(6)
                if c6 not in stk_orig_plate:
                    stk_orig_plate[c6] = (pn, list(s))
        entries = []
        for c6, (orig_pn, s_rec) in stk_orig_plate.items():
            if orig_pn in ("ST板块", "ST摘帽", "次新股", "新股与次新股"):
                entries.append((c6, orig_pn, s_rec, None, None))
                continue
            fc = zsxq_fam_cnts(zsxq_by_c6, c6, dt)
            fc_bs = {b: zsxq_fam_cnts(zsxq_by_c6, c6, dates_all[max(0, i - b)]) for b in range(b_lo, b_hi + 1)}
            entries.append((c6, orig_pn, s_rec, fc, fc_bs))
        post_items.append({"dt": dt, "entries": entries})
    return {"pre_days": pre_days, "post_items": post_items}


def gen_upgraded_kpl_days(
    post_cache: dict[str, Any],
    w1_min: float = 0.45,
    tot_cnt_min: int = 3,
    burst_days: int = 20,
    include_pre: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Generate exact step7a upgraded plates dict (strictly matching step7a_build_upgraded_plate_jsonl.py)."""
    out: dict[str, list[dict[str, Any]]] = dict(post_cache["pre_days"]) if include_pre else {}
    for day in post_cache["post_items"]:
        dt = day["dt"]
        grouped: dict[str, list] = defaultdict(list)
        for c6, orig_pn, s_rec, fc, fc_bs in day["entries"]:
            if fc is None:
                grouped[orig_pn].append(s_rec)
                continue
            tot = sum(fc.values())
            chosen_pn = orig_pn
            if tot >= tot_cnt_min:
                ranked = sorted(fc.items(), key=lambda x: -x[1])
                top1_f, top1_c = ranked[0]
                w1 = top1_c / tot
                fc_b = fc_bs[burst_days]
                d_b = {f: fc[f] - fc_b.get(f, 0) for f in fc if fc[f] - fc_b.get(f, 0) > 0}
                d_b_tot = sum(d_b.values())
                burst_f = ""
                if d_b_tot >= 2:
                    bf, bc = max(d_b.items(), key=lambda x: x[1])
                    if bc >= 2 and (bc / d_b_tot) >= w1_min:
                        burst_f = bf
                if burst_f and burst_f != top1_f and burst_f in FAM_TO_CANON_CN:
                    chosen_pn = FAM_TO_CANON_CN[burst_f]
                elif w1 >= w1_min and top1_f in FAM_TO_CANON_CN:
                    chosen_pn = FAM_TO_CANON_CN[top1_f]
            s_out = list(s_rec)
            if len(s_out) >= 3:
                s_out[2] = chosen_pn
            grouped[chosen_pn].append(s_out)
        pls_new = [{"plate": k, "stocks": v} for k, v in sorted(grouped.items(), key=lambda kv: -len(kv[1]))]
        if pls_new:
            out[dt] = pls_new
    return out


def _step_tracker_day(st: dict[str, Any], idx: int, dt: str, plates: list[dict[str, Any]], stat_map: dict, day_nonst_zt: dict) -> None:
    elo, sub_elo = st["elo"], st["sub_elo"]
    plate_last_idx, sub_last_idx = st["plate_last_idx"], st["sub_last_idx"]
    prev_p, prev_sub = st["prev_p"], st["prev_sub"]
    plate_recent_zts = st["plate_recent_zts"]
    hist_hhi, term_seen, term_first = st["hist_hhi"], st["term_seen"], st["term_first"]
    cut15 = (datetime.date.fromisoformat(dt) - datetime.timedelta(days=15)).isoformat()

    for pn, c6l in prev_p.items():
        t = s = 0
        rs = []
        for c6 in c6l:
            sv = stat_map.get((dt, c6))
            if sv is not None:
                rs.append(sv[0]); s += int(sv[1]); t += int(sv[2])
        if t >= 2 and (s / t) < 0.50:
            elo[pn] -= 12.0 * ((t - s) / t)
        elif rs and float(np.mean(rs)) < -0.025:
            elo[pn] -= 10.0
        elif s >= 2 and (s / max(t, 1)) >= 0.70:
            elo[pn] += min(10.0, 5.0 + s * 1.2)
        elif rs and float(np.mean(rs)) > 0.025:
            elo[pn] += 6.0
    for sn, c6l in prev_sub.items():
        t = s = 0
        rs = []
        for c6 in c6l:
            sv = stat_map.get((dt, c6))
            if sv is not None:
                rs.append(sv[0]); s += int(sv[1]); t += int(sv[2])
        if t >= 2 and (s / t) < 0.50:
            sub_elo[sn] -= 10.0 * ((t - s) / t)
        elif rs and float(np.mean(rs)) < -0.025:
            sub_elo[sn] -= 8.0
        elif s >= 1 and (s / max(t, 1)) >= 0.70:
            sub_elo[sn] += min(9.0, 4.0 + s * 1.5)
        elif rs and float(np.mean(rs)) > 0.025:
            sub_elo[sn] += 5.0
    for pk in list(elo):
        if idx - plate_last_idx.get(pk, idx) > 3:
            elo[pk] = 100.0 + (elo[pk] - 100.0) * 0.85
    for sk in list(sub_elo):
        if idx - sub_last_idx.get(sk, idx) > 3:
            sub_elo[sk] = 100.0 + (sub_elo[sk] - 100.0) * 0.85

    np_p, np_s = {}, defaultdict(list)
    sz_all, noev_list, stk_pls, day_terms = [], [], defaultdict(list), set()
    stk_ma, plate_3b_cnt = {}, {}
    rec_p_elo, rec_s_elo, rec_own, rec_dying = st["rec_p_elo"], st["rec_s_elo"], st["rec_own"], st["rec_dying"]
    for p in plates:
        pn = str(p.get("plate", "") or "")
        stks = p.get("stocks", [])
        if not stks or pn in NON_THEME:
            continue
        sz = len(stks)
        sz_all.append(sz)
        if pn not in EVENT_BASKET_23:
            noev_list.append((pn, sz))
        plate_last_idx[pn] = idx
        c6l, n2, n3_sd = [], 0, 0
        for s in stks:
            c6 = str(s[0]).strip()[:6].zfill(6)
            c6l.append(c6)
            sv = stat_map.get((dt, c6))
            if sv is not None:
                if sv[3]: n2 += 1
                if sv[4] >= 3: n3_sd += 1
            r_sh = str(s[2]).strip() if len(s) > 2 else ""
            r_lg = str(s[3]).strip() if len(s) > 3 else ""
            if r_sh and r_sh not in NON_THEME and r_sh != "无":
                np_s[r_sh].append(c6)
                sub_last_idx[r_sh] = idx
            for t_w in (split_terms(pn) | split_terms(r_sh)):
                day_terms.add(t_w)
            if dt >= "2021-01-01":
                stk_pls[c6].append((pn, sz))
                stk_ma[(c6, pn)] = bool(MA_PAT.search(f"{pn} {r_sh} {r_lg}"))
                se = float(sub_elo[r_sh]) if (r_sh and r_sh not in NON_THEME and r_sh != "无") else float(elo[pn])
                if (dt, c6) not in rec_p_elo or sz > rec_p_elo[(dt, c6)][0]:
                    rec_p_elo[(dt, c6)] = (sz, float(elo[pn]))
                    rec_s_elo[(dt, c6)] = se
                if (dt, c6) not in rec_own:
                    rec_own[(dt, c6)] = any((term_seen[t_w] == 0 or term_first.get(t_w, dt) >= cut15) for t_w in split_terms(r_sh + "+" + r_lg))
        dyp = bool(any(z >= 5 for pi, z in plate_recent_zts[pn] if (idx - 8 <= pi <= idx - 3)) and n2 == 0)
        plate_recent_zts[pn].append((idx, sz))
        plate_3b_cnt[pn] = n3_sd
        if dt >= "2021-01-01":
            for c6_d in c6l:
                if (dt, c6_d) not in rec_dying:
                    rec_dying[(dt, c6_d)] = dyp
        np_p[pn] = c6l

    noev_list.sort(key=lambda x: x[1], reverse=True)
    rk_noev = {pn: i + 1 for i, (pn, _) in enumerate(noev_list)}
    top1_sz = noev_list[0][1] if noev_list else 0
    tot_s = sum(sz_all)
    hhi = sum((x / tot_s) ** 2 for x in sz_all) if tot_s > 0 else 1.0
    if dt >= "2019-12-01":
        win = hist_hhi[-250:]
        hp = float(np.mean([1.0 if x <= hhi else 0.0 for x in win])) if len(win) >= 20 else 0.5
        hist_hhi.append(hhi)
        if dt >= "2021-01-01":
            st["rec_hhi"][dt] = int(hp <= 0.25)
            mkt_zt = max(1, int(day_nonst_zt.get(dt, 1)))
            st["rec_top1_sh"][dt] = float(top1_sz / mkt_zt)
    if dt >= "2021-01-01":
        for c6, pls_c in stk_pls.items():
            best_pn, best_sz = sorted(pls_c, key=lambda x: (-x[1], rk_noev.get(x[0], 99)))[0]
            st["rec_stk_plate"][(dt, c6)] = best_pn
            st["rec_plate_sz"][(dt, c6)] = int(best_sz)
            st["rec_plate_rk_noev"][(dt, c6)] = int(rk_noev.get(best_pn, 99))
            st["rec_plate_3b_sd"][(dt, c6)] = int(plate_3b_cnt.get(best_pn, 0))
            st["rec_stk_ma"][(dt, c6)] = bool(stk_ma.get((c6, best_pn), False))
    for t_w in day_terms:
        term_seen[t_w] += 1
        if t_w not in term_first:
            term_first[t_w] = dt
    st["prev_p"], st["prev_sub"] = np_p, np_s


def prepare_tracker_pre_snap(kpl_days_pre: dict[str, list], df_daily: pd.DataFrame, all_kpl_dts: set[str]) -> dict[str, Any]:
    """Run tracker up to 2025-02-13 and snapshot exact state + precomputed stat_map."""
    sub = df_daily[df_daily["dt_str"].isin(all_kpl_dts)][["dt_str", "c6", "pct", "is_zt", "touch_zt", "is_2b_plus", "streak"]]
    stat_map = {(r.dt_str, r.c6): (float(r.pct), bool(r.is_zt), bool(r.touch_zt), bool(r.is_2b_plus), int(r.streak)) for r in sub.itertuples(index=False) if pd.notna(r.pct)}
    day_nonst_zt = df_daily[df_daily["dt_str"].isin(all_kpl_dts) & df_daily["is_zt"]].groupby("dt_str").size().to_dict()

    st = {
        "elo": defaultdict(lambda: 100.0), "sub_elo": defaultdict(lambda: 100.0),
        "plate_last_idx": {}, "sub_last_idx": {}, "prev_p": {}, "prev_sub": {},
        "plate_recent_zts": defaultdict(list), "hist_hhi": [], "term_seen": Counter(), "term_first": {},
        "rec_hhi": {}, "rec_top1_sh": {}, "rec_p_elo": {}, "rec_s_elo": {}, "rec_dying": {},
        "rec_own": {}, "rec_stk_plate": {}, "rec_plate_sz": {}, "rec_plate_rk_noev": {},
        "rec_plate_3b_sd": {}, "rec_stk_ma": {},
    }
    pre_dts = sorted(d for d in kpl_days_pre if d < CUTOFF)
    for idx, dt in enumerate(pre_dts):
        _step_tracker_day(st, idx, dt, kpl_days_pre[dt], stat_map, day_nonst_zt)
    return {"st": st, "n_pre": len(pre_dts), "stat_map": stat_map, "day_nonst_zt": day_nonst_zt}


def resume_tracker_post(snap: dict[str, Any], kpl_days_post: dict[str, list], max_dt: str = "2026-12-03") -> dict[str, Any]:
    """Deep-copy pre-cutoff snapshot and advance over dt >= CUTOFF."""
    s0 = snap["st"]
    st = {
        "elo": defaultdict(lambda: 100.0, s0["elo"]),
        "sub_elo": defaultdict(lambda: 100.0, s0["sub_elo"]),
        "plate_last_idx": dict(s0["plate_last_idx"]),
        "sub_last_idx": dict(s0["sub_last_idx"]),
        "prev_p": {k: list(v) for k, v in s0["prev_p"].items()},
        "prev_sub": {k: list(v) for k, v in s0["prev_sub"].items()},
        "plate_recent_zts": defaultdict(list, {k: list(v) for k, v in s0["plate_recent_zts"].items()}),
        "hist_hhi": list(s0["hist_hhi"]),
        "term_seen": Counter(s0["term_seen"]),
        "term_first": dict(s0["term_first"]),
        "rec_hhi": dict(s0["rec_hhi"]), "rec_top1_sh": dict(s0["rec_top1_sh"]),
        "rec_p_elo": dict(s0["rec_p_elo"]), "rec_s_elo": dict(s0["rec_s_elo"]),
        "rec_dying": dict(s0["rec_dying"]), "rec_own": dict(s0["rec_own"]),
        "rec_stk_plate": dict(s0["rec_stk_plate"]), "rec_plate_sz": dict(s0["rec_plate_sz"]),
        "rec_plate_rk_noev": dict(s0["rec_plate_rk_noev"]),
        "rec_plate_3b_sd": dict(s0["rec_plate_3b_sd"]), "rec_stk_ma": dict(s0["rec_stk_ma"]),
    }
    post_dts = sorted(d for d in kpl_days_post if CUTOFF <= d <= max_dt)
    for off, dt in enumerate(post_dts):
        _step_tracker_day(st, snap["n_pre"] + off, dt, kpl_days_post[dt], snap["stat_map"], snap["day_nonst_zt"])
    return {k: st[k] for k in (
        "rec_hhi", "rec_top1_sh", "rec_p_elo", "rec_s_elo", "rec_dying", "rec_own",
        "rec_stk_plate", "rec_plate_sz", "rec_plate_rk_noev", "rec_plate_3b_sd", "rec_stk_ma",
    )}


def _compute_plate_terms_hist(df: pd.DataFrame, tr23: dict[str, Any]) -> dict[str, np.ndarray]:
    b01_m, t1_m = tr23["rec_hhi"], tr23["rec_top1_sh"]
    pe_m, se_m = tr23["rec_p_elo"], tr23["rec_s_elo"]
    dy_m, ow_m = tr23["rec_dying"], tr23["rec_own"]
    pl_m, sz_m, rk_m, p3_m, ma_m = (
        tr23["rec_stk_plate"], tr23["rec_plate_sz"], tr23["rec_plate_rk_noev"],
        tr23["rec_plate_3b_sd"], tr23["rec_stk_ma"],
    )
    n = len(df)
    pl_arr = np.empty(n, dtype=object)
    psz_arr = np.zeros(n, dtype=int)
    p1_1 = np.zeros(n, dtype=float)
    p2_1 = np.zeros(n, dtype=float)
    p2_2 = np.zeros(n, dtype=float)
    p2_4 = np.zeros(n, dtype=float)
    u1_a = np.zeros(n, dtype=float)
    u2_a = np.zeros(n, dtype=float)
    u3_a = np.zeros(n, dtype=float)
    orig_psz = df["plate_sz"].to_numpy(int)
    for idx, r in enumerate(df.itertuples(index=False)):
        sd, d1, c6 = str(r.sig_date)[:10], str(r.d1_date)[:10], str(r.code).zfill(6)
        pl = str(pl_m.get((sd, c6), "其他"))
        psz = int(orig_psz[idx]) if pl == "其他" else int(sz_m.get((sd, c6), 0))
        rk_nv = int(rk_m.get((sd, c6), 99))
        b01 = int(b01_m.get(sd, 0))
        t1_sh = float(t1_m.get(sd, 0.0))
        p_elo = float(pe_m.get((sd, c6), (0, 100.0))[1])
        s_elo = float(se_m.get((sd, c6), 100.0))
        p3b = int(p3_m.get((sd, c6), 0))
        is_ma = bool(ma_m.get((sd, c6), False))
        nh = bool(getattr(r, "notice_hard", False))
        cs3 = str(getattr(r, "csrc_sec", "") or "UNK")[:3]
        u1 = bool(e23.HARD_TECH_23_RE.search(pl) and (cs3 in e23.CSRC_PURE_OUTSIDER) and not (nh or is_ma))
        u2 = bool(ow_m.get((sd, c6), False))
        u3 = bool(dy_m.get((d1, c6), False))

        pl_arr[idx] = pl
        psz_arr[idx] = psz
        p1_1[idx] = 6.0 if b01 == 1 else (-10.0 if t1_sh >= 0.30 else 0.0)
        hot = ((rk_nv <= 2) and (psz >= 7)) or (psz >= 12)
        warm = (3 <= rk_nv <= 7) or (2 <= psz <= 6)
        p2_1[idx] = -10.0 if hot else (5.0 if warm else 0.0)
        p2_2[idx] = 8.0 if ((p_elo < 95.0) or (s_elo <= 95.0)) else 0.0
        p2_4[idx] = -8.0 if p3b >= 1 else 0.0
        u1_a[idx] = 4.0 if u1 else 0.0
        u2_a[idx] = 4.0 if u2 else 0.0
        u3_a[idx] = -8.0 if u3 else 0.0
    ppts = p1_1 + p2_1 + p2_2 + p2_4 + u1_a + u2_a + u3_a
    return {"plate": pl_arr, "psz": psz_arr, "p1_1": p1_1, "p2_1": p2_1, "p2_2": p2_2, "p2_4": p2_4, "u1": u1_a, "u2": u2_a, "u3": u3_a, "ppts": ppts}


def _compute_plate_terms_tf(tf_cands: list[dict[str, Any]], tr23: dict[str, Any]) -> dict[str, np.ndarray]:
    n = len(tf_cands)
    pl_arr = np.empty(n, dtype=object)
    psz_arr = np.zeros(n, dtype=int)
    p1_1 = np.zeros(n, dtype=float)
    p2_1 = np.zeros(n, dtype=float)
    p2_2 = np.zeros(n, dtype=float)
    p2_4 = np.zeros(n, dtype=float)
    u1_a = np.zeros(n, dtype=float)
    u2_a = np.zeros(n, dtype=float)
    u3_a = np.zeros(n, dtype=float)
    for idx, item in enumerate(tf_cands):
        rc = item["rc"]
        sd, d1, c6 = str(rc["sig_date"])[:10], str(rc["d1_date"])[:10], item["c6"]
        pl = str(tr23["rec_stk_plate"].get((sd, c6), "其他"))
        psz = int(tr23["rec_plate_sz"].get((sd, c6), 0))
        rk_nv = int(tr23["rec_plate_rk_noev"].get((sd, c6), 99))
        b01 = int(tr23["rec_hhi"].get(sd, rc.get("b01_hhi_low_q25", 0)))
        t1_sh = float(tr23["rec_top1_sh"].get(sd, rc.get("raw_top1_share", 0.0)))
        p_elo = float(tr23["rec_p_elo"].get((sd, c6), (0, 100.0))[1])
        s_elo = float(tr23["rec_s_elo"].get((sd, c6), 100.0))
        p3b = int(tr23["rec_plate_3b_sd"].get((sd, c6), 0))
        is_ma = bool(tr23["rec_stk_ma"].get((sd, c6), False))
        nh = bool(rc.get("notice_hard", False))
        cs3 = str(rc.get("csrc_ind", "") or "UNK")[:3]
        u1 = bool(e23.HARD_TECH_23_RE.search(pl) and (cs3 in e23.CSRC_PURE_OUTSIDER) and not (nh or is_ma))
        u2 = bool(tr23["rec_own"].get((sd, c6), False))
        u3 = bool(tr23["rec_dying"].get((d1, c6), False))
        pl_arr[idx] = pl; psz_arr[idx] = psz
        p1_1[idx] = 6.0 if b01 == 1 else (-10.0 if t1_sh >= 0.30 else 0.0)
        hot = ((rk_nv <= 2) and (psz >= 7)) or (psz >= 12)
        warm = (3 <= rk_nv <= 7) or (2 <= psz <= 6)
        p2_1[idx] = -10.0 if hot else (5.0 if warm else 0.0)
        p2_2[idx] = 8.0 if ((p_elo < 95.0) or (s_elo <= 95.0)) else 0.0
        p2_4[idx] = -8.0 if p3b >= 1 else 0.0
        u1_a[idx] = 4.0 if u1 else 0.0
        u2_a[idx] = 4.0 if u2 else 0.0
        u3_a[idx] = -8.0 if u3 else 0.0
    ppts = p1_1 + p2_1 + p2_2 + p2_4 + u1_a + u2_a + u3_a
    return {"plate": pl_arr, "psz": psz_arr, "p1_1": p1_1, "p2_1": p2_1, "p2_2": p2_2, "p2_4": p2_4, "u1": u1_a, "u2": u2_a, "u3": u3_a, "ppts": ppts}


def build_2to3_context() -> dict[str, Any]:
    """Load shared S42/V25/TF assets once, precompute non-plate hist+TF bases and ML cold-market deltas."""
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_030 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_080 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")

    pref = e23.load_2to3_prefilter_hist(df_d18, "2026-11-11")
    p23_raw = ra_full["c_v22"]["pools_ext"]["2to3"].copy().reset_index(drop=True)
    vc23 = ra_full["c_v22"]["other5_variants"]["2to3"]["m2_pair_cold45_d15"]
    p23_raw["base_sc"] = np.asarray(vc23["score"], dtype=float)
    p23_raw["base_mask"] = np.asarray(vc23["mask"], dtype=bool) if vc23["mask"] is not None else True
    p23_raw["dt"] = p23_raw["buy_date"].astype(str).str[:10]
    p23_raw["c6"] = p23_raw["code"].astype(str).str.zfill(6)
    p23_raw = p23_raw[p23_raw["dt"] <= "2026-11-11"].reset_index(drop=True)

    s42_p23 = s42["pools"]["2to3"]["df_all"]
    s42_hist = s42_p23[s42_p23["dt"] <= "2026-11-11"].copy().reset_index(drop=True)
    hist_lu = {(str(r.dt), str(r.c6).zfill(6)): r for r in s42_hist.itertuples(index=False)}
    orig_lu = {(str(r.dt), str(r.c6).zfill(6)): (float(r.orig_score), float(r.base_sc) - float(r.orig_score), bool(r.base_mask), float(r.plate_sz)) for r in p23_raw.itertuples(index=False)}

    in_orig = np.array([(r.buy_date, r.code) in orig_lu for r in pref.itertuples(index=False)], dtype=bool)
    pref["in_orig"] = in_orig
    pref["ml_d"] = [orig_lu.get((r.buy_date, r.code), (0.0, 0.0, True, 0.0))[1] for r in pref.itertuples(index=False)]
    pref["bmask"] = [orig_lu.get((r.buy_date, r.code), (0.0, 0.0, True, 0.0))[2] for r in pref.itertuples(index=False)]

    # Compute exact non-plate score + ML cold-market delta ONCE for ALL (~in_orig) & mkt_zt_prev < 45
    extra_cold = (~in_orig) & (pref["mkt_zt_prev"] < 45)
    if extra_cold.any():
        pref.loc[extra_cold, "ml_d"] = e23._compute_d23_ml_for_extra(pref[extra_cold])

    # TF precomputation
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    sh21.CAUSAL_CACHE_PKL = str(tmp / "causal_20261111.pkl")
    causal = sh21.build_or_load_causal_cache(force_refresh=False, cutoff_dt="2026-11-11")
    c23_card = causal["models"]["2to3"]
    tf30_23 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("2to3", [])}
    tf80_23 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("2to3", [])}

    tf_cands: list[dict[str, Any]] = []
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        dd = tmp / f"day_{sdt}"
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        c23 = json.loads((dd / "2to3_premarket_cache.json").read_text(encoding="utf-8"))
        t1 = json.loads((dd / "t1_cache.json").read_text(encoding="utf-8"))
        mkt_f, stocks_f = t1["mkt"], t1["stocks"]
        yest_zt = int(round(float(mkt_f.get("mkt10_zt_est_t1", 50))))
        c_list = c23.get("candidates", [])
        f23_rows = sh21.attach_dyn_pairs_by_name([sh21.enrich_live_and_ix_features(mkt_f, stocks_f.get(rc["code"], {}), None, None) for rc in c_list], c23_card)
        d23 = sh21.score_card_by_name(f23_rows, c23_card) if (yest_zt < 45 and c_list) else np.zeros(len(c_list), dtype=int)
        for idx, rc in enumerate(c_list):
            c6 = str(rc["code"]).zfill(6)
            rq = q.get(c6, {})
            opn = float(rq.get("open", 0.0) or 0.0)
            op = float(rq.get("opct", 0.0)) if opn > 0 else 0.0
            pre_c = float(rc.get("prev_close", 0.0)) or float(rq.get("pre", 0.0))
            zt = float(np.floor(pre_c * 1.10 * 100.0 + 0.5) / 100.0) if pre_c > 0 else 999.0
            buyable = bool(opn > 0 and not bool(rq.get("is_yizi", False) or opn >= zt - 0.005))
            ev_raw = f23.evaluate_2to3_candidate(rc, op, buyable)
            nonpsz_ok = len([v for v in ev_raw["veto_reasons"] if "板块涨停" not in v]) == 0
            tf_cands.append({
                "dt": bdt, "sig_date": sdt, "c6": c6, "name": str(rc.get("name") or rq.get("name", c6)),
                "rc": rc, "op": op, "buyable": buyable, "buy_px": opn,
                "raw_passed": bool(ev_raw["passed_gates"]), "nonpsz_ok": nonpsz_ok,
                "raw_sc": float(ev_raw["score"]) + float(d23[idx]), "raw_psz": float(rc.get("plate_sz", 0)),
                "raw_plate": str(rc.get("plate", "")),
            })

    return {
        "s42": s42, "ra_full": ra_full, "p_trib": p_trib, "df_d18": df_d18,
        "pref": pref, "hist_lu": hist_lu, "orig_lu": orig_lu, "in_orig": in_orig,
        "tf_cands": tf_cands, "tf30_23": tf30_23, "tf80_23": tf80_23,
        "hist_sim_cache": {}, "tf_sim_cache": {}, "tf_sim_ctx": None,
    }


def compute_hist_nonplate_pts(df: pd.DataFrame) -> np.ndarray:
    """Compute non-plate score component of pref once (strictly independent of KPL)."""
    out = np.zeros(len(df), dtype=float)
    for idx, r in enumerate(df.itertuples(index=False)):
        p12, p23, maxb = float(r.mkt_p12_prev), float(r.mkt_p23_prev), int(r.mkt_maxb_prev)
        xq, ir20, d2_lp = int(r.xq_cnt_tot), int(r.ir_has_20d), float(r.d2_low_pct)
        oc = int(r.d2_open_cnt_tape) if pd.notna(r.d2_open_cnt_tape) else -1
        sec = float(r.d2_seal_sec_causal) if pd.notna(r.d2_seal_sec_causal) else np.nan
        sar = float(r.d2_seal_amt_ratio) if pd.notna(r.d2_seal_amt_ratio) else np.nan
        d2_wk = (oc >= 1) and (((0.0 if np.isnan(sec) else sec) >= 1800.0) or ((1.0 if np.isnan(sar) else sar) < 0.05))
        d2_fz = (oc == 0) and ((99999.0 if np.isnan(sec) else sec) <= 300.0)
        pos20 = float(r.pos_20d_d0) if pd.notna(r.pos_20d_d0) else 0.5
        rt = float(r.d2_real_turn) if pd.notna(r.d2_real_turn) else np.nan
        lk = float(r.lock_top10) if pd.notna(r.lock_top10) else 0.0
        p4_4 = -8.0 if (30.0 if np.isnan(rt) else rt) < 15.0 else (8.0 if (lk >= 50.0 and 25.0 <= (0.0 if np.isnan(rt) else rt) <= 65.0) else (5.0 if (lk >= 50.0 and 15.0 <= (0.0 if np.isnan(rt) else rt) < 25.0) else 0.0))
        out[idx] = (
            60.0 + (8.0 if (p12 < 0.18 and p23 < 0.28) else (5.0 if p23 < 0.28 else 0.0))
            + (6.0 if maxb <= 3 else 0.0) + (0.0 if xq == 0 else (-18.0 if xq >= 4 else -10.0)) + (-10.0 if ir20 == 1 else 0.0)
            + (6.0 if d2_lp <= -0.02 else 0.0)
            + (-16.0 if (0.0 if np.isnan(sar) else sar) >= 0.25 else (-8.0 if d2_fz else (6.0 if d2_wk else 0.0)))
            + (6.0 if pos20 <= 0.40 else 0.0) + p4_4
            + (-6.0 if (not np.isnan(sec) and sec >= 12600.0) else 0.0)
            + (-6.0 if bool(r.d1_is_yizi_causal) else 0.0) + (5.0 if float(r.open_pct) < 0.0 else 0.0)
        )
    return out


def _fill_missing_daily_by_code(ctx: dict[str, Any], codes: set[str]) -> None:
    ca = ctx["ra_full"]["c_assets_aug"]
    dbc = ca["daily_by_code"]
    miss = [c for c in sorted(codes) if c not in dbc]
    if not miss:
        return
    d_win = next(iter(dbc.values()))["dates"]
    d2i = {d: i for i, d in enumerate(d_win)}
    T = len(d_win)
    df_sub = ctx["df_d18"][ctx["df_d18"]["c6"].isin(miss)]
    for c6 in miss:
        sub = df_sub[df_sub["c6"] == c6].set_index("dt_str")
        o_r = np.zeros(T, np.float32); h_r = np.zeros(T, np.float32); l_r = np.zeros(T, np.float32); c_r = np.zeros(T, np.float32)
        ao = np.zeros(T, np.float32); ah = np.zeros(T, np.float32); al = np.zeros(T, np.float32); ac = np.zeros(T, np.float32); pac = np.zeros(T, np.float32)
        adjf = np.ones(T, np.float32); ht = np.zeros(T, bool); is_zt = np.zeros(T, bool); is_ldt = np.zeros(T, bool)
        zt_px = np.full(T, np.nan, np.float32); dt_px = np.full(T, np.nan, np.float32)
        prev_ac = np.nan
        for i, dt_s in enumerate(d_win):
            if dt_s in sub.index:
                r = sub.loc[dt_s]
                vol = float(r["volume"] or 0.0)
                op, hi, lo, cl = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
                af = float(r["adjf"]) if pd.notna(r["adjf"]) and float(r["adjf"]) > 0 else 1.0
                acl = cl * af
                has_t = (vol > 0 and cl > 0 and op > 0)
                o_r[i], h_r[i], l_r[i], c_r[i], adjf[i] = op, hi, lo, cl, af
                ao[i], ah[i], al[i], ac[i], ht[i] = op * af, hi * af, lo * af, acl, has_t
                if np.isfinite(prev_ac) and af > 0:
                    pac[i] = prev_ac
                    pre_raw = prev_ac / af
                    zp = float(np.floor(pre_raw * 1.10 * 100.0 + 0.5) / 100.0)
                    dp = float(np.floor(pre_raw * 0.90 * 100.0 + 0.5) / 100.0)
                    zt_px[i], dt_px[i] = zp, dp
                    if has_t:
                        is_zt[i] = (cl >= zp - 0.005)
                        is_ldt[i] = (hi <= dp + 0.005) and (lo <= dp + 0.005)
                if has_t:
                    prev_ac = acl
            elif np.isfinite(prev_ac):
                pac[i] = prev_ac
        dbc[c6] = {
            "dates": d_win, "d2i": d2i, "open_raw": o_r, "high_raw": h_r, "low_raw": l_r, "close_raw": c_r,
            "ao": ao, "ah": ah, "al": al, "ac": ac, "pac": pac, "adjf": adjf,
            "ht": ht, "is_zt": is_zt, "is_ldt": is_ldt, "zt_px": zt_px, "dt_px": dt_px,
        }


def _ensure_hist_sims(ctx: dict[str, Any], mask: np.ndarray, sc_arr: np.ndarray) -> None:
    pref, hist_lu, sim_c = ctx["pref"], ctx["hist_lu"], ctx["hist_sim_cache"]
    idxs = [i for i in np.flatnonzero(mask) if (pref.iloc[i]["buy_date"], pref.iloc[i]["code"]) not in hist_lu and (pref.iloc[i]["buy_date"], pref.iloc[i]["code"]) not in sim_c]
    if not idxs:
        return
    need_df = pref.iloc[idxs].copy()
    need_df["sim_sc"] = sc_arr[idxs]
    _fill_missing_daily_by_code(ctx, set(need_df["code"].astype(str).str.zfill(6)))
    sim_c.update(e23._sim_new_hist_2to3_rows(need_df, ctx["ra_full"], ctx["s42"]["pools"]["1to2"]["cal_5y_v22"]))


def _ensure_tf_sims(ctx: dict[str, Any], idxs: list[int], sc_arr: list[float]) -> None:
    tf_cands, tf30, tf80, tf_c = ctx["tf_cands"], ctx["tf30_23"], ctx["tf80_23"], ctx["tf_sim_cache"]
    need_codes = set()
    to_sim = []
    for i in idxs:
        r = tf_cands[i]
        k = (r["dt"], r["c6"])
        if k not in tf30 and k not in tf_c:
            need_codes.add(r["c6"])
            to_sim.append((i, r, k))
    if not to_sim:
        return
    if ctx["tf_sim_ctx"] is None or not need_codes.issubset(ctx["tf_sim_codes"]):
        all_tf_codes = {x["c6"] for x in tf_cands}
        ctx["tf_sim_ctx"] = spl._build_tf_sim_context(ctx["p_trib"], all_tf_codes)
        ctx["tf_sim_codes"] = all_tf_codes
    cal_set = set(ctx["p_trib"]["tf_data_full"]["cal_w"])
    for i, r, k in to_sim:
        s30, s80 = spl._sim_tf_one("2to3", r["dt"], r["c6"], r["name"], float(sc_arr[i]), r["op"] * 100.0, 925, r["buy_px"], 0.0, ctx["tf_sim_ctx"], cal_set)
        p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
        tf_c[k] = {"exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]), "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30}


def eval_2to3_single(
    ctx: dict[str, Any],
    old_h: dict[str, np.ndarray],
    old_t: dict[str, np.ndarray],
    new_h: dict[str, np.ndarray] | None = None,
    new_t: dict[str, np.ndarray] | None = None,
    use_new_terms: set[str] | None = None,
    thr: float = 90.0,
    drop_keys: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Evaluate 2to3 5Y + TF under arbitrary threshold, ablation term set, or pre-slot drop_keys."""
    terms_set = use_new_terms if use_new_terms is not None else set()
    use_raw_tf = (new_h is None) or (len(terms_set) == 0)
    pref, hist_lu = ctx["pref"], ctx["hist_lu"]

    # Hist scores & masks
    ppts_h = np.zeros(len(pref), dtype=float)
    for t in ALL_TERMS:
        ppts_h += new_h[t] if (new_h is not None and t in terms_set) else old_h[t]
    psz_h = new_h["psz"] if (new_h is not None and "psz" in terms_set) else old_h["psz"]
    pl_h = new_h["plate"] if (new_h is not None and len(terms_set) > 0) else old_h["plate"]
    sc_h = ctx["hist_base_o"] - old_h["ppts"] + ppts_h + ctx["hist_ml_d"]
    pass_h = ctx["hist_bmask"] & (psz_h < 15) & (sc_h >= thr)
    if drop_keys:
        dk_mask = np.array([(bd, c6) not in drop_keys for bd, c6 in zip(pref["buy_date"], pref["code"])], dtype=bool)
        pass_h = pass_h & dk_mask

    _ensure_hist_sims(ctx, pass_h, sc_h)
    h_rows = []
    sim_c = ctx["hist_sim_cache"]
    for idx in np.flatnonzero(pass_h):
        r = pref.iloc[idx]
        k = (str(r["buy_date"]), str(r["code"]).zfill(6))
        if k in hist_lu:
            hr = hist_lu[k]
            h_rows.append({
                "dt": k[0], "exit_dt": hr.exit_dt, "buy_hhmm": int(hr.buy_hhmm), "exit_hhmm": int(hr.exit_hhmm),
                "c6": k[1], "name": hr.name, "plate": pl_h[idx], "score": float(sc_h[idx]),
                "_sc_use": float(sc_h[idx]), "thr_eff": float(thr), "net_ret_030": float(hr.net_ret_030),
                "net_ret_080": float(hr.net_ret_080), "mtm_pairs_030": hr.mtm_pairs_030,
                "sort_key_extra": (-float(r["open_pct"]), -float(psz_h[idx])), "open_pct": float(r["open_pct"]),
                "exit_at_open": bool(hr.exit_at_open), "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })
        else:
            sm = sim_c[k]
            h_rows.append({
                "dt": k[0], "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
                "c6": k[1], "name": str(r["name"]), "plate": pl_h[idx], "score": float(sc_h[idx]),
                "_sc_use": float(sc_h[idx]), "thr_eff": float(thr), "net_ret_030": sm["net_ret_030"],
                "net_ret_080": sm["net_ret_080"], "mtm_pairs_030": sm["mtm_pairs_030"],
                "sort_key_extra": (-float(r["open_pct"]), -float(psz_h[idx])), "open_pct": float(r["open_pct"]),
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })

    # TF scores & masks
    tf_cands, tf30, tf80, tf_c = ctx["tf_cands"], ctx["tf30_23"], ctx["tf80_23"], ctx["tf_sim_cache"]
    ntf = len(tf_cands)
    if use_raw_tf:
        sc_t = [x["raw_sc"] for x in tf_cands]
        pass_idx = [i for i, x in enumerate(tf_cands) if x["raw_passed"] and sc_t[i] >= thr and (not drop_keys or (x["dt"], x["c6"]) not in drop_keys)]
        pl_t = [x["raw_plate"] for x in tf_cands]
        psz_t = [x["raw_psz"] for x in tf_cands]
    else:
        ppts_t = np.zeros(ntf, dtype=float)
        for t in ALL_TERMS:
            ppts_t += new_t[t] if t in terms_set else old_t[t]
        psz_t_arr = new_t["psz"] if "psz" in terms_set else old_t["psz"]
        sc_t = [tf_cands[i]["raw_sc"] - float(old_t["ppts"][i]) + float(ppts_t[i]) for i in range(ntf)]
        pass_idx = [i for i, x in enumerate(tf_cands) if x["nonpsz_ok"] and int(psz_t_arr[i]) < 15 and sc_t[i] >= thr and (not drop_keys or (x["dt"], x["c6"]) not in drop_keys)]
        pl_t = list(new_t["plate"])
        psz_t = [float(x) for x in psz_t_arr]

    _ensure_tf_sims(ctx, pass_idx, sc_t)
    t_rows = []
    for i in pass_idx:
        r = tf_cands[i]
        k = (r["dt"], r["c6"])
        if k in tf30:
            t3 = tf30[k]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30, r80 = float(t3["net_ret"]), tf80.get(k, (1.0 + float(t3["net_ret"])) / 0.997 * 0.992 - 1.0)
            ed, bh, eh = str(t3["exit_date"])[:10], int(t3["buy_hhmm"]), int(t3["exit_hhmm"])
        else:
            sm = tf_c[k]
            p30, r30, r80, ed, bh, eh = sm["mtm_pairs_030"], sm["net_ret_030"], sm["net_ret_080"], sm["exit_dt"], sm["buy_hhmm"], sm["exit_hhmm"]
        t_rows.append({
            "dt": r["dt"], "exit_dt": ed, "buy_hhmm": bh, "exit_hhmm": eh, "c6": r["c6"], "name": r["name"],
            "plate": pl_t[i], "score": float(sc_t[i]), "_sc_use": float(sc_t[i]), "thr_eff": float(thr),
            "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30,
            "sort_key_extra": (-r["op"], -float(psz_t[i])), "open_pct": r["op"],
            "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })

    pool = pd.DataFrame(h_rows + t_rows)
    s42 = ctx["s42"]
    ev = sim_single_slot_s42(pool, "2to3", s42["cal"], s42["c300"], s42["c1k"])
    return {"pool": pool, "ev": ev}


def finalize_ctx_bases(ctx: dict[str, Any], old_h: dict[str, np.ndarray]) -> None:
    """Attach exact old_base, ml_d, bmask numpy arrays onto ctx once old_h is computed."""
    pref, orig_lu, in_orig = ctx["pref"], ctx["orig_lu"], ctx["in_orig"]
    non_plate = compute_hist_nonplate_pts(pref)
    orig_old_sc = non_plate + old_h["ppts"]
    ctx["hist_non_plate"] = non_plate
    ctx["hist_base_o"] = np.array([
        orig_lu[(r.buy_date, r.code)][0] if (r.buy_date, r.code) in orig_lu else orig_old_sc[i]
        for i, r in enumerate(pref.itertuples(index=False))
    ], dtype=float)
    ctx["hist_ml_d"] = pref["ml_d"].to_numpy(float)
    ctx["hist_bmask"] = pref["bmask"].to_numpy(bool)
