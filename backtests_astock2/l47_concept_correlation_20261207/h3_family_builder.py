#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""h3_family_builder.py — Build strictly PIT expanded family events & tables for H3 without post double-counting."""
from __future__ import annotations

import bisect
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

UPG_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207")
if str(UPG_DIR) not in sys.path:
    sys.path.insert(0, str(UPG_DIR))

import build_zsxq_pit_theme_map as bmap  # noqa: E402
import zsxq_theme_lib as ztl  # noqa: E402
import dominant_concept_bt_lib as dlib  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def load_zsxq_matched_posts(cutoff: str) -> tuple[list[tuple[str, list[str], list[str]]], dict[str, list[str]]]:
    """Parse qualifying ZSXQ posts once <= cutoff for clean multi-family deduplication."""
    rx_items = list(ztl.build_concept_regex_map().items())
    cal_ext = bmap.load_extended_calendar()
    alias_map = ztl.load_stock_name_aliases()

    cols = [
        "topic_hash", "date", "parsed_time", "category",
        "is_empty_or_ad", "is_recap", "is_cluster_head",
        "pit_listed_tickers", "n_pit_tickers", "full_clean_text", "stripped_text",
    ]
    cl = pd.read_parquet(bmap.CLEAN_ZSXQ_PQ, columns=cols)
    ev = pd.read_parquet(bmap.EVENTS_PIT_PQ, columns=["topic_hash", "neg_debunk"])
    df = cl.merge(ev, on="topic_hash", how="left")
    del cl, ev

    m = (
        df["category"].isin(bmap.QUAL_CATS)
        & (df["n_pit_tickers"] >= 1) & (df["n_pit_tickers"] <= 6)
        & (~df["is_empty_or_ad"].fillna(False))
        & (~df["is_recap"].fillna(False))
        & df["is_cluster_head"].fillna(False)
        & (~df["neg_debunk"].fillna(False))
    )
    df = df.loc[m].copy()
    df = df[~df["stripped_text"].astype(str).str.slice(0, 80).str.contains(bmap.RE_EXTRA_RECAP, na=False)].copy()
    df["activation_date"] = bmap.compute_strict_activation_dates(
        df["date"].astype(str).tolist(), df["parsed_time"].astype(str).tolist(), cal_ext,
    )
    df = df[df["activation_date"] <= cutoff].sort_values(["activation_date", "parsed_time", "topic_hash"], kind="mergesort")

    posts: list[tuple[str, list[str], list[str]]] = []
    stock_dts: dict[str, list[str]] = defaultdict(list)
    for txt, full_txt, ntk, tks_s, act_d in zip(
        df["stripped_text"].astype(str), df["full_clean_text"].astype(str),
        df["n_pit_tickers"].to_numpy(np.int32), df["pit_listed_tickers"].astype(str),
        df["activation_date"].astype(str),
    ):
        tks_raw = [x.strip().zfill(6) for x in tks_s.split(",") if x.strip()]
        tks = ztl.order_tickers_by_mention(tks_raw, full_txt, txt, alias_map)
        for c6 in tks:
            stock_dts[c6].append(act_d)
        t_clean = bmap.RE_EMOJI.sub(" ", bmap.RE_DISC.sub("", txt))
        short_or_single = (ntk == 1) or (len(t_clean) <= 250)
        matched_subs = [
            tid for tid, rx in rx_items
            if (m1 := rx.search(t_clean)) is not None and (short_or_single or (m1.start() < 220) or (rx.search(t_clean, m1.end()) is not None))
        ]
        if matched_subs:
            posts.append((act_d, tks, matched_subs))
    for c6 in stock_dts:
        stock_dts[c6].sort()
    return posts, stock_dts


def build_custom_family_plan_and_mats(
    posts: list[tuple[str, list[str], list[str]]],
    stock_dts: dict[str, list[str]],
    cal: np.ndarray, codes: np.ndarray, cutoff: str,
    tctx_base: dict[str, Any], sub_raw: dict[str, np.ndarray],
    clean_existing: np.ndarray, merge_groups: dict[str, tuple[str, tuple[str, ...]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build custom family Table-2 mats & F5A_B6_PURITY60 plan on expanded family groups."""
    sub_ids = list(ztl.SUB_THEME_IDS)
    sub_to_k = {s: i for i, s in enumerate(sub_ids)}
    sub_to_fam: dict[str, str] = {}
    fam_to_members: dict[str, tuple[str, ...]] = {}
    fam_to_anchor: dict[str, str] = {}
    for fid, (anc, mbs) in merge_groups.items():
        fam_to_anchor[fid] = anc
        fam_to_members[fid] = mbs
        for m in mbs:
            sub_to_fam[m] = fid
    for tid in sub_ids:
        if tid not in sub_to_fam:
            sub_to_fam[tid] = tid
            fam_to_anchor[tid] = tid
            fam_to_members[tid] = (tid,)

    fam_ids = tuple(dict.fromkeys(sub_to_fam[s] for s in sub_ids))
    fam_to_idx = {fid: i for i, fid in enumerate(fam_ids)}
    KF = len(fam_ids)
    assert KF <= 64, f"KF={KF} > 64"

    T, N = len(cal), len(codes)
    nc_s = np.nan_to_num(tctx_base["sub"]["n_const"], nan=0.0)
    t4_s = np.nan_to_num(tctx_base["sub"]["t4_reflex"], nan=50.0)
    t2_s = np.nan_to_num(tctx_base["sub"]["t2_money"], nan=50.0)
    d1_s = np.nan_to_num(tctx_base["sub"]["d1_inst"], nan=0.0)
    sp2_s, ext_s, brk_s = sub_raw["sp2"], sub_raw["ext_zt"], (sub_raw["brk"] > 0.5).astype(np.float32)

    fam_nc = np.zeros((T, KF), dtype=np.float32)
    fam_t4 = np.zeros((T, KF), dtype=np.float32)
    fam_t2 = np.zeros((T, KF), dtype=np.float32)
    fam_d1 = np.zeros((T, KF), dtype=np.float32)
    fam_sp2 = np.zeros((T, KF), dtype=np.float32)
    fam_ext = np.zeros((T, KF), dtype=np.float32)
    fam_brk = np.zeros((T, KF), dtype=np.float32)
    for fi, fid in enumerate(fam_ids):
        mems = [sub_to_k[m] for m in fam_to_members[fid]]
        if len(mems) == 1:
            k = mems[0]
            fam_nc[:, fi], fam_t4[:, fi], fam_t2[:, fi], fam_d1[:, fi] = nc_s[:, k], t4_s[:, k], t2_s[:, k], d1_s[:, k]
            fam_sp2[:, fi], fam_ext[:, fi], fam_brk[:, fi] = sp2_s[:, k], ext_s[:, k], brk_s[:, k]
        else:
            w_raw = np.where(nc_s[:, mems] >= 3.0, nc_s[:, mems], 0.0)
            w_sum = w_raw.sum(axis=1, keepdims=True)
            w_fb = np.maximum(nc_s[:, mems], 1.0)
            w = np.where(w_sum > 0, w_raw / np.maximum(w_sum, 1.0), w_fb / np.maximum(w_fb.sum(axis=1, keepdims=True), 1.0))
            fam_nc[:, fi] = nc_s[:, mems].sum(axis=1)
            fam_t4[:, fi] = (w * t4_s[:, mems]).sum(axis=1)
            fam_t2[:, fi] = (w * t2_s[:, mems]).sum(axis=1)
            fam_d1[:, fi] = (w * d1_s[:, mems]).sum(axis=1)
            fam_sp2[:, fi] = (w * sp2_s[:, mems]).sum(axis=1)
            fam_ext[:, fi] = (w * ext_s[:, mems]).sum(axis=1)
            fam_brk[:, fi] = ((w * brk_s[:, mems]).sum(axis=1) >= 0.5).astype(np.float32)

    sub_mask_orig = tctx_base["sub_mask"]
    fam_mask_orig = np.zeros_like(sub_mask_orig)
    for si, sid in enumerate(sub_ids):
        fi = fam_to_idx[sub_to_fam[sid]]
        m_on = (sub_mask_orig & (np.uint64(1) << np.uint64(si))) != 0
        fam_mask_orig = np.where(m_on, fam_mask_orig | (np.uint64(1) << np.uint64(fi)), fam_mask_orig)

    fam_info = {
        "KF": KF, "fam_mask_orig": fam_mask_orig,
        "nc": fam_nc, "t4": fam_t4, "t2": fam_t2, "d1": fam_d1,
        "sp2": fam_sp2, "ext_zt": fam_ext, "brk": fam_brk,
    }

    # Build top1_cross >= 0.60 plan
    pair_evs: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for act_d, tks, matched_subs in posts:
        if act_d > cutoff:
            continue
        fids = list(dict.fromkeys(fam_to_idx[sub_to_fam[s]] for s in matched_subs))
        n1 = 1 if len(tks) == 1 else 0
        for c6 in tks:
            for fi in fids:
                pair_evs[(c6, fi)].append((act_d, n1))

    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    by_j_ti: dict[int, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for (c6, fi), evs in pair_evs.items():
        j = c2j.get(c6)
        if j is None:
            continue
        stk_arr = stock_dts[c6]
        cum = cum_n1 = 0
        by_d: dict[str, tuple[int, int]] = {}
        for ad, n1 in evs:
            cum += 1; cum_n1 += n1
            by_d[ad] = (cum, cum_n1)
        for ad, (cv, cn1) in by_d.items():
            ti = int(np.searchsorted(cal, ad, side="left"))
            if ti < T:
                stk_c = bisect.bisect_right(stk_arr, ad)
                by_j_ti[j].append((ti, fi, cv, cn1, stk_c))

    rep_flag = np.zeros((T, N), dtype=bool)
    rep_mask = np.zeros((T, N), dtype=np.uint64)
    rep_ids = np.full((T, N, 3), -1, dtype=np.int16)
    rep_wts = np.zeros((T, N, 3), dtype=np.float32)
    rep_sh1 = np.zeros((T, N), dtype=np.float32)
    ti_lo = int(np.searchsorted(cal, dlib.ZSXQ_LO, side="left"))

    for j, lst in by_j_ti.items():
        lst.sort(key=lambda x: (x[0], x[1]))
        state: dict[int, tuple[int, int, int]] = {}
        ti_vals = sorted({x[0] for x in lst})
        idx_p = 0
        for ig, ti_s in enumerate(ti_vals):
            ti_e = ti_vals[ig + 1] if ig + 1 < len(ti_vals) else T
            while idx_p < len(lst) and lst[idx_p][0] == ti_s:
                _, fi, cv, cn1, sk = lst[idx_p]
                state[fi] = (cv, cn1, sk)
                idx_p += 1
            if ti_e <= ti_lo or not state:
                continue
            s_lo = max(ti_s, ti_lo)
            ranked = sorted(((cv, cn1, -fi, fi, cv / max(sk, 1)) for fi, (cv, cn1, sk) in state.items()), reverse=True)
            c1, _, _, t1, sh1 = ranked[0]
            if c1 < 3 or sh1 < 0.60:
                continue
            ok_seg = ~clean_existing[s_lo:ti_e, j]
            if not ok_seg.any():
                continue
            rep_flag[s_lo:ti_e, j] = ok_seg
            rep_mask[s_lo:ti_e, j] = np.where(ok_seg, np.uint64(1 << t1), np.uint64(0))
            rep_ids[s_lo:ti_e, j, 0] = np.where(ok_seg, t1, -1)
            rep_wts[s_lo:ti_e, j, 0] = np.where(ok_seg, 1.0, 0.0)
            rep_sh1[s_lo:ti_e, j] = np.where(ok_seg, sh1, 0.0)

    plan = {"rep_flag": rep_flag, "rep_mask": rep_mask, "rep_ids": rep_ids, "rep_wts": rep_wts, "rep_sh1": rep_sh1, "K_TH": KF}
    return fam_info, plan
