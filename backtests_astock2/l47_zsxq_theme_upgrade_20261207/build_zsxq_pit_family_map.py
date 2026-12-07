#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_zsxq_pit_family_map.py — Build strictly PIT Raw-v2 and Family-Merged ZSXQ share tables."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import build_zsxq_pit_theme_map as bmap  # noqa: E402
import zsxq_theme_lib as ztl  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def _build_event_tables(
    pair_events: dict[tuple[str, str], list[tuple[str, int, float, int, int, int]]],
    stock_dts: dict[str, list[str]],
    stock_wt_prefix: dict[str, list[float]],
    id_to_idx: dict[str, int],
    id_names: dict[str, str],
    is_fam: bool,
    fam_sub_counts: dict[tuple[str, str], dict[str, int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows, event_rows = [], []
    for (c6, tid), evs in sorted(pair_events.items()):
        evs.sort(key=lambda x: x[0])
        tot = len(evs)
        n1_tot = sum(x[1] for x in evs)
        wt_tot = float(sum(x[2] for x in evs))
        pos0_tot = sum(x[3] for x in evs)
        multi_tot = sum(x[4] for x in evs)
        mpos0_tot = sum(x[5] for x in evs)
        stk_arr = stock_dts[c6]
        wt_pref = stock_wt_prefix[c6]
        stk_tot = len(stk_arr)
        stk_wt_tot = float(wt_pref[-1]) if wt_pref else 0.0
        s_idx = id_to_idx[tid]
        anc_sub = ztl.FAM_TO_ANCHOR[tid] if is_fam else tid
        lead_sh = round(pos0_tot / max(tot, 1), 4)
        sub_cnts = fam_sub_counts.get((c6, tid), {}) if fam_sub_counts is not None else {tid: tot}
        sub_br_str = "|".join(f"{k}:{v}" for k, v in sorted(sub_cnts.items(), key=lambda kv: (-kv[1], kv[0])))
        summary_rows.append({
            "code6": c6,
            "theme_id": tid,
            "anchor_sub": anc_sub,
            "theme_idx": np.int16(s_idx),
            "theme_name": id_names[tid],
            "us_cid": np.int8(ztl.SUB_TO_US_CID.get(anc_sub, -1)),
            "act_date_k1": evs[0][0],
            "act_date_k3": evs[2][0] if tot >= 3 else "",
            "total_cnt_asof": np.int32(tot),
            "n1_cnt_asof": np.int32(n1_tot),
            "stock_total_posts": np.int32(stk_tot),
            "share": np.float32(round(tot / max(stk_tot, 1), 4)),
            "lead_wt_asof": np.float32(round(wt_tot, 2)),
            "stock_lead_wt": np.float32(round(stk_wt_tot, 2)),
            "lead_wt_share": np.float32(round(wt_tot / max(stk_wt_tot, 1.0), 4)),
            "lead_pos_cnt": np.int32(pos0_tot),
            "lead_pos_share": np.float32(lead_sh),
            "multi_cnt_asof": np.int32(multi_tot),
            "multi_lead_cnt": np.int32(mpos0_tot),
            "multi_lead_share": np.float32(round(mpos0_tot / max(multi_tot, 1), 4)),
            "sub_branch_counts": sub_br_str,
            "sub_branch_note": ztl.format_sub_branch_note(tid, lead_sh, sub_cnts),
        })
        by_d: dict[str, tuple[int, int, float, int, int, int]] = {}
        cum = cum_n1 = cum_p0 = cum_m = cum_mp0 = 0
        cum_wt = 0.0
        for ad, n1, pw, p0, is_m, mp0 in evs:
            cum += 1
            cum_n1 += n1
            cum_wt += pw
            cum_p0 += p0
            cum_m += is_m
            cum_mp0 += mp0
            by_d[ad] = (cum, cum_n1, cum_wt, cum_p0, cum_m, cum_mp0)
        for ad, (c_val, cn1_val, cwt_val, cp0_val, cm_val, cmp0_val) in by_d.items():
            stk_cum = bisect.bisect_right(stk_arr, ad)
            stk_wt_cum = float(wt_pref[stk_cum]) if stk_cum < len(wt_pref) else stk_wt_tot
            event_rows.append({
                "code6": c6,
                "theme_id": tid,
                "anchor_sub": anc_sub,
                "theme_idx": np.int16(s_idx),
                "activation_date": ad,
                "cum_cnt": np.int32(c_val),
                "cum_n1_cnt": np.int32(cn1_val),
                "cum_stock_posts": np.int32(stk_cum),
                "cum_lead_wt": np.float32(round(cwt_val, 2)),
                "cum_stock_lead_wt": np.float32(round(stk_wt_cum, 2)),
                "cum_pos0_cnt": np.int32(cp0_val),
                "cum_multi_cnt": np.int32(cm_val),
                "cum_multi_pos0_cnt": np.int32(cmp0_val),
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(event_rows).sort_values(["activation_date", "code6", "theme_idx"]).reset_index(drop=True)


def main() -> None:
    t0 = time.time()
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
        & (df["n_pit_tickers"] >= 1)
        & (df["n_pit_tickers"] <= 6)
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
    df = df.sort_values(["activation_date", "parsed_time", "topic_hash"], kind="mergesort").reset_index(drop=True)

    raw_pair_evs: dict[tuple[str, str], list[tuple[str, int, float, int, int, int]]] = defaultdict(list)
    fam_pair_evs: dict[tuple[str, str], list[tuple[str, int, float, int, int, int]]] = defaultdict(list)
    fam_sub_cnts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    stock_post_evs: dict[str, list[tuple[str, float]]] = defaultdict(list)

    for txt, full_txt, ntk, tks_s, act_d in zip(
        df["stripped_text"].astype(str),
        df["full_clean_text"].astype(str),
        df["n_pit_tickers"].to_numpy(np.int32),
        df["pit_listed_tickers"].astype(str),
        df["activation_date"].astype(str),
    ):
        tks_raw = [x.strip().zfill(6) for x in tks_s.split(",") if x.strip()]
        tks = ztl.order_tickers_by_mention(tks_raw, full_txt, txt, alias_map)
        is_m = 1 if len(tks) > 1 else 0
        for pos, c6 in enumerate(tks):
            pw = 2.0 if pos == 0 else (1.5 if pos == 1 else 1.0)
            stock_post_evs[c6].append((act_d, pw))
        t_clean = bmap.RE_EMOJI.sub(" ", bmap.RE_DISC.sub("", txt))
        short_or_single = (ntk == 1) or (len(t_clean) <= 250)
        matched_subs: list[str] = []
        for tid, rx in rx_items:
            m1 = rx.search(t_clean)
            if m1 is None:
                continue
            if short_or_single or (m1.start() < 220) or (rx.search(t_clean, m1.end()) is not None):
                matched_subs.append(tid)
        if not matched_subs:
            continue
        matched_fams = list(dict.fromkeys(ztl.SUB_TO_FAM[s] for s in matched_subs))
        is_n1 = 1 if len(tks) == 1 else 0
        for pos, c6 in enumerate(tks):
            pw = 2.0 if pos == 0 else (1.5 if pos == 1 else 1.0)
            p0 = 1 if pos == 0 else 0
            mp0 = 1 if (is_m and pos == 0) else 0
            ev_t = (act_d, is_n1, pw, p0, is_m, mp0)
            for tid in matched_subs:
                raw_pair_evs[(c6, tid)].append(ev_t)
                fam_sub_cnts[(c6, ztl.SUB_TO_FAM[tid])][tid] += 1
            for fid in matched_fams:
                fam_pair_evs[(c6, fid)].append(ev_t)

    stock_dts: dict[str, list[str]] = {}
    stock_wt_prefix: dict[str, list[float]] = {}
    for c6, evs in stock_post_evs.items():
        evs.sort(key=lambda x: x[0])
        stock_dts[c6] = [x[0] for x in evs]
        pref = [0.0]
        for _, pw in evs:
            pref.append(pref[-1] + pw)
        stock_wt_prefix[c6] = pref

    raw_sum, raw_ev = _build_event_tables(raw_pair_evs, stock_dts, stock_wt_prefix, ztl.SUB_TO_IDX, ztl.SUB_NAMES, False, None)
    fam_sum, fam_ev = _build_event_tables(fam_pair_evs, stock_dts, stock_wt_prefix, ztl.FAM_TO_IDX, ztl.FAM_NAMES, True, fam_sub_cnts)

    raw_ev.to_parquet(THIS_DIR / "zsxq_pit_raw_events_v2.parquet", index=False, compression="zstd")
    fam_sum.to_parquet(THIS_DIR / "zsxq_pit_family_map.parquet", index=False, compression="zstd")
    fam_ev.to_parquet(THIS_DIR / "zsxq_pit_family_events.parquet", index=False, compression="zstd")

    cat_p = THIS_DIR / "zsxq_theme_enrichment_catalog.csv"
    if cat_p.exists():
        cat = pd.read_csv(cat_p, dtype={"code6": str})
        cat["code6"] = cat["code6"].astype(str).str.zfill(6)
        f3 = fam_sum[fam_sum["total_cnt_asof"] >= 3].sort_values(
            ["code6", "lead_wt_asof", "total_cnt_asof", "n1_cnt_asof", "theme_id"],
            ascending=[True, False, False, False, True],
        ).drop_duplicates("code6")
        f_cols = f3[[
            "code6", "theme_id", "theme_name", "total_cnt_asof", "share",
            "lead_wt_asof", "lead_wt_share", "lead_pos_cnt", "lead_pos_share",
            "multi_cnt_asof", "multi_lead_cnt", "multi_lead_share",
            "sub_branch_counts", "sub_branch_note",
        ]].rename(columns={"theme_id": "fam_id", "theme_name": "fam_name", "total_cnt_asof": "fam_cnt", "share": "fam_share"})
        drop_old = [c for c in f_cols.columns if c != "code6" and c in cat.columns]
        if drop_old:
            cat = cat.drop(columns=drop_old)
        cat.merge(f_cols, on="code6", how="left").to_csv(cat_p, index=False, encoding="utf-8-sig")

    # Print diagnostics
    top1_r = raw_sum[raw_sum["total_cnt_asof"] >= 3].sort_values(["code6", "total_cnt_asof", "n1_cnt_asof"], ascending=[True, False, False]).drop_duplicates("code6")
    top1_f = fam_sum[fam_sum["total_cnt_asof"] >= 3].sort_values(["code6", "total_cnt_asof", "n1_cnt_asof"], ascending=[True, False, False]).drop_duplicates("code6")
    top1_w = fam_sum[fam_sum["total_cnt_asof"] >= 3].sort_values(["code6", "lead_wt_asof", "total_cnt_asof"], ascending=[True, False, False]).drop_duplicates("code6")
    print(f"[RAW_V2] K>=3 stocks={len(top1_r):,}, top1_share>=50%={(top1_r['share'] >= 0.50).sum():,}")
    print(f"[FAM_V2] K>=3 stocks={len(top1_f):,}, top1_share>=50%={(top1_f['share'] >= 0.50).sum():,}, lead_wt_share>=50%={(top1_w['lead_wt_share'] >= 0.50).sum():,}")
    for c6, nm in [("300308","中际旭创"),("300502","新易盛"),("300394","天孚通信"),("601869","长飞光纤"),("600522","中天科技"),("002130","沃尔核材"),("688808","联讯仪器"),("300476","胜宏科技"),("688516","奥特维"),("688249","晶合集成"),("300953","震裕科技"),("603119","浙江荣泰"),("002126","银轮股份"),("301413","安培龙"),("000901","航天科技")]:
        rows = fam_sum[(fam_sum["code6"] == c6) & (fam_sum["total_cnt_asof"] >= 3)].sort_values("lead_wt_asof", ascending=False)
        top_s = [(r.theme_id, int(r.total_cnt_asof), round(float(r.share), 3), round(float(r.lead_pos_share), 3), r.sub_branch_note) for r in rows.head(2).itertuples()]
        print(f"  {c6} {nm}: {top_s}")
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
