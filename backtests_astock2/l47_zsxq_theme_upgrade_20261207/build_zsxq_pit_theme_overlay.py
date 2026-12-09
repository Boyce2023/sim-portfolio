#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_zsxq_pit_theme_overlay.py — Production-ready PIT ZSXQ Theme Overlay & Master Enrichment Builder.

Designed to run right after `zsxq_l47_daily_refresh.py` (20:05 CST).
Read-only overlay: upgrades institutional theme classification & candidate display without altering L4.7 execution.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
THEME_MASTER_PQ = DATA_DIR / "local_stock_theme_master.parquet"
TZ_CST = timezone(timedelta(hours=8))


def build_overlay(
    as_of: str,
    k_thr: int = 3,
    min_share: float = 0.15,
    out_overlay: Path = THIS_DIR / "zsxq_pit_theme_overlay.parquet",
    out_master_shadow: Path | None = THIS_DIR / "local_stock_theme_master_shadow.parquet",
) -> dict:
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
    df = df[df["activation_date"] <= as_of].copy()
    df = df.sort_values(["activation_date", "parsed_time", "topic_hash"], kind="mergesort").reset_index(drop=True)

    pair_evs: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    fam_stats: dict[tuple[str, str], dict] = defaultdict(lambda: {"evs": [], "sub_cnts": defaultdict(int)})
    stock_total: dict[str, int] = defaultdict(int)
    for txt, full_txt, ntk, tks_s, act_d in zip(
        df["stripped_text"].astype(str),
        df["full_clean_text"].astype(str),
        df["n_pit_tickers"].to_numpy(np.int32),
        df["pit_listed_tickers"].astype(str),
        df["activation_date"].astype(str),
    ):
        tks_raw = [x.strip().zfill(6) for x in tks_s.split(",") if x.strip()]
        tks = ztl.order_tickers_by_mention(tks_raw, full_txt, txt, alias_map)
        for c6 in tks:
            stock_total[c6] += 1
        t_clean = bmap.RE_EMOJI.sub(" ", bmap.RE_DISC.sub("", txt))
        short_or_single = (ntk == 1) or (len(t_clean) <= 250)
        matched: list[str] = []
        for tid, rx in rx_items:
            m1 = rx.search(t_clean)
            if m1 is None:
                continue
            if short_or_single or (m1.start() < 220) or (rx.search(t_clean, m1.end()) is not None):
                matched.append(tid)
        if not matched:
            continue
        matched_fams = list(dict.fromkeys(ztl.SUB_TO_FAM[s] for s in matched))
        is_n1 = 1 if len(tks) == 1 else 0
        is_m = 1 if len(tks) > 1 else 0
        for pos, c6 in enumerate(tks):
            p0 = 1 if pos == 0 else 0
            mp0 = 1 if (is_m and pos == 0) else 0
            for tid in matched:
                pair_evs[(c6, tid)].append((act_d, is_n1))
                fam_stats[(c6, ztl.SUB_TO_FAM[tid])]["sub_cnts"][tid] += 1
            for fid in matched_fams:
                fam_stats[(c6, fid)]["evs"].append((act_d, is_n1, p0, is_m, mp0))

    tm = pd.read_parquet(THEME_MASTER_PQ)
    tm["code6"] = tm["code6"].astype(str).str.zfill(6)
    sw2_map = dict(zip(tm["code6"], tm["sw2"].astype(str)))

    by_stock: dict[str, list[dict]] = defaultdict(list)
    for (c6, tid), evs in pair_evs.items():
        cnt = len(evs)
        if cnt < k_thr:
            continue
        n1_cnt = sum(x[1] for x in evs)
        stk_tot = stock_total[c6]
        share = cnt / max(stk_tot, 1)
        if share < min_share and n1_cnt < 2:
            continue
        by_stock[c6].append({
            "sub_id": tid,
            "sub_name": ztl.SUB_NAMES[tid],
            "cnt": cnt,
            "n1_cnt": n1_cnt,
            "share": round(share, 4),
            "act_date_k": evs[k_thr - 1][0],
            "last_post_date": evs[-1][0],
        })

    fam_by_stock: dict[str, list[dict]] = defaultdict(list)
    for (c6, fid), fdata in fam_stats.items():
        evs = fdata["evs"]
        cnt = len(evs)
        if cnt < k_thr:
            continue
        n1_cnt = sum(x[1] for x in evs)
        pos0_cnt = sum(x[2] for x in evs)
        multi_cnt = sum(x[3] for x in evs)
        mpos0_cnt = sum(x[4] for x in evs)
        stk_tot = stock_total[c6]
        f_sh = cnt / max(stk_tot, 1)
        if f_sh < min_share and n1_cnt < 2:
            continue
        lead_sh = pos0_cnt / max(cnt, 1)
        fam_by_stock[c6].append({
            "fam_id": fid,
            "fam_name": ztl.FAM_NAMES[fid],
            "anchor_sub": ztl.FAM_TO_ANCHOR[fid],
            "cnt": cnt,
            "n1_cnt": n1_cnt,
            "share": round(f_sh, 4),
            "lead_pos_cnt": pos0_cnt,
            "lead_pos_share": round(lead_sh, 4),
            "multi_cnt": multi_cnt,
            "multi_lead_cnt": mpos0_cnt,
            "multi_lead_share": round(mpos0_cnt / max(multi_cnt, 1), 4),
            "act_date_k": evs[k_thr - 1][0],
            "last_post_date": evs[-1][0],
            "sub_branch_note": ztl.format_sub_branch_note(fid, lead_sh, dict(fdata["sub_cnts"])),
        })

    ov_rows: list[dict] = []
    for c6 in sorted(set(by_stock) | set(fam_by_stock)):
        items = sorted(by_stock.get(c6, []), key=lambda x: (-x["cnt"], -x["n1_cnt"], ztl.SUB_TO_IDX[x["sub_id"]]))
        f_items = sorted(fam_by_stock.get(c6, []), key=lambda x: (-x["cnt"], -x["n1_cnt"], ztl.FAM_TO_IDX[x["fam_id"]]))
        if f_items:
            fpri = f_items[0]
        else:
            pri_tmp = items[0]
            fid_fb = ztl.SUB_TO_FAM[pri_tmp["sub_id"]]
            fdata_fb = fam_stats.get((c6, fid_fb), {"evs": [], "sub_cnts": {pri_tmp["sub_id"]: pri_tmp["cnt"]}})
            evs_fb = fdata_fb["evs"]
            fcnt = max(len(evs_fb), pri_tmp["cnt"])
            fp0 = sum(x[2] for x in evs_fb)
            fm_cnt = sum(x[3] for x in evs_fb)
            fmp0 = sum(x[4] for x in evs_fb)
            f_lsh = fp0 / max(fcnt, 1)
            fpri = {
                "fam_id": fid_fb,
                "fam_name": ztl.FAM_NAMES[fid_fb],
                "anchor_sub": ztl.FAM_TO_ANCHOR[fid_fb],
                "cnt": fcnt,
                "share": round(fcnt / max(stock_total[c6], 1), 4),
                "lead_pos_cnt": fp0,
                "lead_pos_share": round(f_lsh, 4),
                "multi_cnt": fm_cnt,
                "multi_lead_cnt": fmp0,
                "multi_lead_share": round(fmp0 / max(fm_cnt, 1), 4),
                "act_date_k": evs_fb[k_thr - 1][0] if len(evs_fb) >= k_thr else pri_tmp["act_date_k"],
                "last_post_date": evs_fb[-1][0] if evs_fb else pri_tmp["last_post_date"],
                "sub_branch_note": ztl.format_sub_branch_note(fid_fb, f_lsh, dict(fdata_fb["sub_cnts"])),
            }
        if items:
            pri, sec = items[0], items[1:5]
        else:
            anc_s = fpri["anchor_sub"]
            pri = {"sub_id": anc_s, "sub_name": ztl.SUB_NAMES[anc_s], "cnt": fpri["cnt"], "share": fpri["share"], "act_date_k": fpri["act_date_k"], "last_post_date": fpri["last_post_date"]}
            sec = []
        sw2_s = sw2_map.get(c6, "")
        us_cid = ztl.map_us_cid_with_zsxq(sw2_s, fpri["anchor_sub"], "", zsxq_primary_sub=pri["sub_id"])
        doms = sorted(ztl.classify_domains_with_zsxq(sw2_s, pri["sub_id"], "", [x["sub_id"] for x in items]))
        ov_rows.append({
            "code6": c6,
            "as_of_date": as_of,
            "zsxq_primary_sub": pri["sub_id"],
            "zsxq_primary_name": pri["sub_name"],
            "zsxq_primary_cnt": np.int32(pri["cnt"]),
            "zsxq_total_posts": np.int32(stock_total[c6]),
            "zsxq_primary_share": np.float32(pri["share"]),
            "fam_id": fpri["fam_id"],
            "fam_name": fpri["fam_name"],
            "fam_cnt": np.int32(fpri["cnt"]),
            "fam_share": np.float32(fpri["share"]),
            "lead_pos_cnt": np.int32(fpri["lead_pos_cnt"]),
            "lead_pos_share": np.float32(fpri["lead_pos_share"]),
            "multi_lead_cnt": np.int32(fpri["multi_lead_cnt"]),
            "multi_lead_share": np.float32(fpri["multi_lead_share"]),
            "sub_branch_note": fpri["sub_branch_note"],
            "zsxq_secondary_subs": "|".join(f"{x['sub_id']}:{x['sub_name']}({x['cnt']})" for x in sec),
            "zsxq_all_k3_subs": "|".join(f"{x['sub_id']}({x['cnt']})" for x in items),
            "zsxq_us_cid": np.int8(us_cid),
            "zsxq_pol_domains": ",".join(doms),
            "act_date_k3": pri["act_date_k"],
            "last_post_date": pri["last_post_date"],
        })

    ov_df = pd.DataFrame(ov_rows)
    out_overlay.parent.mkdir(parents=True, exist_ok=True)
    ov_df.to_parquet(out_overlay, index=False, compression="zstd")

    if out_master_shadow is not None:
        assert out_master_shadow.resolve() != THEME_MASTER_PQ.resolve(), "NEVER overwrite live local_stock_theme_master.parquet"
        ov_lu = ov_df.set_index("code6").to_dict(orient="index")
        tm_sh = tm.copy()
        orig_pri = tm_sh["primary_theme"].astype(str).tolist()
        new_pri, new_sec, new_src, new_note = [], [], [], []
        z_pri_col, z_fam_col, z_dt_col = [], [], []
        upgraded_sw3, upgraded_pri = 0, 0
        for r in tm_sh.itertuples(index=False):
            c6 = str(r.code6).zfill(6)
            pri_old = str(r.primary_theme or "")
            src = str(r.source or "")
            sec = str(r.secondary_themes or "")
            nt = str(r.note or "")
            oi = ov_lu.get(c6)
            if oi is not None:
                z_pri_col.append(str(oi["zsxq_primary_name"]))
                z_fam_col.append(str(oi["fam_name"]))
                z_dt_col.append(str(oi["last_post_date"]))
                z_tag = oi["sub_branch_note"]
                sec_parts = [p for p in [z_tag, oi["zsxq_secondary_subs"], sec] if p]
                if src in ("sw3_raw", "sw3_rule"):
                    hi_pure = (float(oi["zsxq_primary_share"]) >= 0.30) or (float(oi["fam_share"]) >= 0.30)
                    new_pri.append(str(oi["zsxq_primary_name"]) if hi_pure else pri_old)
                    if hi_pure and str(oi["zsxq_primary_name"]) != pri_old:
                        upgraded_pri += 1
                    new_sec.append(" | ".join(dict.fromkeys(sec_parts)))
                    new_src.append(f"{src}+zsxq_pit_bt")
                    new_note.append(f"ZSXQ_PIT[{oi['fam_cnt']}/{oi['zsxq_total_posts']}@{oi['act_date_k3']}] {oi['sub_branch_note']}" + (f"; {nt}" if nt else ""))
                    upgraded_sw3 += 1
                else:
                    new_pri.append(pri_old)
                    new_sec.append(" | ".join(dict.fromkeys(sec_parts)))
                    new_src.append(f"{src}+zsxq_sec_bt")
                    new_note.append(f"ZSXQ_SEC[{oi['fam_cnt']}/{oi['zsxq_total_posts']}@{oi['act_date_k3']}] {oi['sub_branch_note']}" + (f"; {nt}" if nt else ""))
            else:
                z_pri_col.append("")
                z_fam_col.append("")
                z_dt_col.append("")
                new_pri.append(pri_old)
                new_sec.append(sec)
                new_src.append(src)
                new_note.append(nt)
        tm_sh["primary_theme_orig"] = orig_pri
        tm_sh["primary_theme"] = new_pri
        tm_sh["secondary_themes"] = new_sec
        tm_sh["zsxq_primary_theme"] = z_pri_col
        tm_sh["zsxq_fam_name"] = z_fam_col
        tm_sh["zsxq_last_post_date"] = z_dt_col
        tm_sh["zsxq_as_of_date"] = as_of
        tm_sh["source"] = new_src
        tm_sh["note"] = new_note
        out_master_shadow.parent.mkdir(parents=True, exist_ok=True)
        tm_sh.to_parquet(out_master_shadow, index=False, compression="zstd")
        tm_sh.to_csv(out_master_shadow.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    else:
        upgraded_sw3, upgraded_pri = 0, 0

    res = {
        "ok": True,
        "as_of_date": as_of,
        "k_thr": k_thr,
        "n_overlay_stocks": int(len(ov_df)),
        "upgraded_sw3_master": int(upgraded_sw3),
        "upgraded_primary_theme_bt": int(upgraded_pri),
        "out_overlay": str(out_overlay),
        "out_master_shadow": str(out_master_shadow) if out_master_shadow else None,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(json.dumps(res, ensure_ascii=False))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=datetime.now(TZ_CST).strftime("%Y-%m-%d"))
    ap.add_argument("--k-thr", type=int, default=3)
    ap.add_argument("--min-share", type=float, default=0.15)
    ap.add_argument("--out-overlay", default=str(THIS_DIR / "zsxq_pit_theme_overlay.parquet"))
    ap.add_argument("--out-master-shadow", default=str(THIS_DIR / "local_stock_theme_master_shadow.parquet"))
    args = ap.parse_args()
    out_ms = Path(args.out_master_shadow) if args.out_master_shadow else None
    build_overlay(args.as_of, args.k_thr, args.min_share, Path(args.out_overlay), out_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
