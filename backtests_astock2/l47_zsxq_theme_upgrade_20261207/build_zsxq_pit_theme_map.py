#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_zsxq_pit_theme_map.py — Strictly PIT ZSXQ Sell-Side Concept-to-Stock Sub-Theme Mapping."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import importlib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import zsxq_theme_lib as ztl  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
_PCP_PY = ROOT / "infra" / "parallel_compute_policy.py"
_WORKER_RX_ITEMS: list[tuple[str, re.Pattern]] | None = None


def _load_parallel_policy():
    """Load infra/parallel_compute_policy.py via sys.path so macOS spawn pickling resolves module cleanly."""
    infra_dir = str(ROOT / "infra")
    if not _PCP_PY.is_file():
        return None
    try:
        if infra_dir not in sys.path:
            sys.path.insert(0, infra_dir)
        import_mod = importlib.import_module("parallel_compute_policy")
        return import_mod
    except Exception:
        return None


def _match_chunk_worker(chunk: list[tuple[str, int, str, str]]) -> tuple[dict[tuple[str, str], list[tuple[str, int]]], dict[str, list[str]]]:
    """Match 60 concept regexes on a contiguous chunk of qualifying posts (spawn-safe lazy regex init)."""
    global _WORKER_RX_ITEMS
    if _WORKER_RX_ITEMS is None:
        _WORKER_RX_ITEMS = list(ztl.build_concept_regex_map().items())
    rx_items = _WORKER_RX_ITEMS
    pair_ev: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    stk_dts: dict[str, list[str]] = defaultdict(list)
    for txt, ntk, tks_s, act_d in chunk:
        t_clean = RE_EMOJI.sub(" ", RE_DISC.sub("", txt))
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
        tks = [x.strip().zfill(6) for x in tks_s.split(",") if x.strip()]
        is_n1 = 1 if len(tks) == 1 else 0
        for c6 in tks:
            stk_dts[c6].append(act_d)
            for tid in matched_subs:
                pair_ev[(c6, tid)].append((act_d, is_n1))
    return dict(pair_ev), dict(stk_dts)
DATA_DIR = ROOT / "sim-portfolio/data"
CLEAN_ZSXQ_PQ = ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet"
EVENTS_PIT_PQ = ROOT / "sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
THEME_MASTER_PQ = DATA_DIR / "local_stock_theme_master.parquet"
NPZ_20261202 = ROOT / "sim-portfolio/backtests_astock/rd_money_info_mainline_resonance_20261203/_cache/stock_theme_pit_20261202.npz"

QUAL_CATS = frozenset({"研报纪要", "订单催化", "涨价缺货", "个股调研"})
RE_EXTRA_RECAP = re.compile(r"(?:^\s*\d{6,8}\s*复盘|每日复盘|每日速报|晚间复盘|午评|早评|收评)")
RE_DISC = re.compile(r"(?:风险提示|免责声明|特别提示|风险因素|投资建议及风险)[:：][\s\S]*$")
RE_EMOJI = re.compile(r"\[[\u4e00-\u9fffA-Za-z0-9]{1,5}\]")


def load_extended_calendar() -> list[str]:
    """Load A-share trading calendar from a_daily + confirmed 2026-12-04 + future weekdays (no tail capping)."""
    import pyarrow.dataset as ds
    tbl = ds.dataset(DATA_DIR / "cn_hk_price_db/a_daily.parquet").scanner(
        columns=["date"], filter=ds.field("date") >= pd.Timestamp("2025-01-01")
    ).to_table()
    dts_set: set[str] = set()
    for d in tbl.column("date").unique().to_pylist():
        if d:
            ts = pd.Timestamp(d)
            if isinstance(ts, pd.Timestamp):
                dts_set.add(ts.strftime("%Y-%m-%d"))
    dts = sorted(dts_set)
    if "2026-12-04" not in dts:
        dts.append("2026-12-04")
        dts.sort()
    last_d = date.fromisoformat(dts[-1])
    for off in range(1, 20):
        nd = last_d + timedelta(days=off)
        if nd.weekday() < 5:
            dts.append(nd.isoformat())
    return dts


def compute_strict_activation_dates(dates: list[str], parsed_times: list[str], cal_ext: list[str]) -> list[str]:
    """Return exact next_open_trade_date with zero tail-capping leakage."""
    cal_set = set(cal_ext)
    n_cal = len(cal_ext)
    out: list[str] = []
    for dt_s, pt_s in zip(dates, parsed_times):
        hhmm = pt_s[11:16] if len(pt_s) >= 16 else "23:59"
        if dt_s in cal_set:
            if hhmm < "09:25":
                out.append(dt_s)
            else:
                pr = bisect.bisect_right(cal_ext, dt_s)
                out.append(cal_ext[pr] if pr < n_cal else dt_s)
        else:
            pl = bisect.bisect_left(cal_ext, dt_s)
            out.append(cal_ext[pl] if pl < n_cal else dt_s)
    return out


def build_pit_mapping(
    cutoff: str | None = None,
    save_outputs: bool = True,
    out_dir: Path | None = None,
    parallel: bool = True,
    max_workers: int | None = None,
) -> dict:
    t0 = time.time()
    cal_ext = load_extended_calendar()

    cols = [
        "topic_hash", "date", "parsed_time", "category",
        "is_empty_or_ad", "is_recap", "is_cluster_head",
        "pit_listed_tickers", "n_pit_tickers", "stripped_text",
    ]
    cl = pd.read_parquet(CLEAN_ZSXQ_PQ, columns=cols)
    ev = pd.read_parquet(EVENTS_PIT_PQ, columns=["topic_hash", "neg_debunk"])
    df = cl.merge(ev, on="topic_hash", how="left")
    del cl, ev

    m = (
        df["category"].isin(QUAL_CATS)
        & (df["n_pit_tickers"] >= 1)
        & (df["n_pit_tickers"] <= 6)
        & (~df["is_empty_or_ad"].fillna(False))
        & (~df["is_recap"].fillna(False))
        & df["is_cluster_head"].fillna(False)
        & (~df["neg_debunk"].fillna(False))
    )
    df = df.loc[m].copy()
    df = df[~df["stripped_text"].astype(str).str.slice(0, 80).str.contains(RE_EXTRA_RECAP, na=False)].copy()

    act_dates = compute_strict_activation_dates(
        df["date"].astype(str).tolist(),
        df["parsed_time"].astype(str).tolist(),
        cal_ext,
    )
    df["activation_date"] = act_dates
    if cutoff is not None:
        df = df[df["activation_date"] <= cutoff].copy()

    df = df.sort_values(["activation_date", "parsed_time", "topic_hash"], kind="mergesort").reset_index(drop=True)
    print(f"[Step1] Filtered qualifying posts: {len(df):,} (act_date {df['activation_date'].min()}..{df['activation_date'].max()}) in {time.time()-t0:.1f}s")

    # Match concepts using fast search-twice salience check (M5 adaptive multi-core via parallel_compute_policy)
    t_m = time.time()
    pair_events: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)  # (c6, sub_id) -> [(act_dt, is_n1)]
    stock_post_dates: dict[str, list[str]] = defaultdict(list)

    texts = df["stripped_text"].astype(str).tolist()
    n_tks = df["n_pit_tickers"].to_numpy(np.int32).tolist()
    tks_list = df["pit_listed_tickers"].astype(str).tolist()
    acts = df["activation_date"].astype(str).tolist()
    items = list(zip(texts, n_tks, tks_list, acts))

    pcp = _load_parallel_policy() if parallel else None
    used_workers = 1
    if pcp is not None and len(items) >= 4000:
        pol = pcp.get_parallel_policy("cpu_sweep")
        eff_workers = min(int(max_workers or pol["process_workers"]), int(pol["process_workers"]))
        if eff_workers > 1:
            used_workers = eff_workers
            n_chunks = eff_workers * 3
            chunk_sz = max(1, (len(items) + n_chunks - 1) // n_chunks)
            chunks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]
            chunk_res = pcp.map_parallel_cpu(_match_chunk_worker, chunks, max_workers=eff_workers)
            for p_dict, s_dict in chunk_res:
                for k, v in p_dict.items():
                    pair_events[k].extend(v)
                for c6, dts in s_dict.items():
                    stock_post_dates[c6].extend(dts)
        else:
            p_dict, s_dict = _match_chunk_worker(items)
            pair_events.update(p_dict)
            stock_post_dates.update(s_dict)
    else:
        p_dict, s_dict = _match_chunk_worker(items)
        pair_events.update(p_dict)
        stock_post_dates.update(s_dict)

    print(f"[Step2] Regex matching done in {time.time()-t_m:.1f}s (workers={used_workers}); raw (code6, sub_id) pairs={len(pair_events):,}")

    # Build strictly PIT summary table + cumulative event log
    stock_post_sorted = {c: sorted(dts) for c, dts in stock_post_dates.items()}
    summary_rows: list[dict] = []
    event_rows: list[dict] = []

    for (c6, tid), evs in sorted(pair_events.items()):
        evs.sort(key=lambda x: x[0])
        tot = len(evs)
        n1_tot = sum(x[1] for x in evs)
        stk_tot = len(stock_post_sorted[c6])
        act_k1 = evs[0][0]
        act_k2 = evs[1][0] if tot >= 2 else ""
        act_k3 = evs[2][0] if tot >= 3 else ""
        act_k5 = evs[4][0] if tot >= 5 else ""
        s_idx = ztl.SUB_TO_IDX[tid]
        us_cid = ztl.SUB_TO_US_CID.get(tid, -1)
        doms = ",".join(ztl.SUB_TO_DOMAINS.get(tid, ()))
        summary_rows.append({
            "code6": c6,
            "sub_id": tid,
            "sub_idx": np.int16(s_idx),
            "sub_name": ztl.SUB_NAMES[tid],
            "us_cid": np.int8(us_cid),
            "pol_domains": doms,
            "act_date_k1": act_k1,
            "act_date_k2": act_k2,
            "act_date_k3": act_k3,
            "act_date_k5": act_k5,
            "total_cnt_asof": np.int32(tot),
            "n1_cnt_asof": np.int32(n1_tot),
            "stock_total_posts": np.int32(stk_tot),
            "sub_share": np.float32(round(tot / max(stk_tot, 1), 4)),
            "last_post_date": evs[-1][0],
        })
        if tot >= 2:
            # Group by activation_date to keep event table compact
            by_d: dict[str, tuple[int, int]] = {}
            cum, cum_n1 = 0, 0
            for ad, n1 in evs:
                cum += 1
                cum_n1 += n1
                by_d[ad] = (cum, cum_n1)
            stk_arr = stock_post_sorted[c6]
            for ad, (c_val, cn1_val) in by_d.items():
                stk_cum = bisect.bisect_right(stk_arr, ad)
                event_rows.append({
                    "code6": c6,
                    "sub_id": tid,
                    "sub_idx": np.int16(s_idx),
                    "activation_date": ad,
                    "cum_cnt": np.int32(c_val),
                    "cum_n1_cnt": np.int32(cn1_val),
                    "cum_stock_posts": np.int32(stk_cum),
                })

    map_df = pd.DataFrame(summary_rows)
    ev_df = pd.DataFrame(event_rows).sort_values(["activation_date", "code6", "sub_idx"]).reset_index(drop=True)

    # Audit against local_stock_theme_master.parquet & stock_theme_pit_20261202.npz
    tm = pd.read_parquet(THEME_MASTER_PQ)
    tm["code6"] = tm["code6"].astype(str).str.zfill(6)
    sw3_raw_codes = set(tm[tm["source"] == "sw3_raw"]["code6"])
    all_master_codes = set(tm["code6"])

    npz = np.load(NPZ_20261202, allow_pickle=True)
    npz_codes = [str(c).zfill(6) for c in npz["codes"]]
    npz_c2j = {c: j for j, c in enumerate(npz_codes)}
    npz_last_mask = npz["sub_mask"][-1]
    sub_ids_npz = [str(x) for x in npz["sub_ids"]]
    npz.close()

    cov_stats: dict[str, dict] = {}
    for K in (2, 3, 5):
        sub_k = map_df[map_df["total_cnt_asof"] >= K]
        stk_k = set(sub_k["code6"])
        sw3_k = stk_k & sw3_raw_codes
        new_bits = 0
        new_stk_from_zero = set()
        for r in sub_k.itertuples(index=False):
            j = npz_c2j.get(r.code6)
            if j is not None:
                has_bit = bool((int(npz_last_mask[j]) >> int(r.sub_idx)) & 1)
                if not has_bit:
                    new_bits += 1
                    if int(npz_last_mask[j]) == 0:
                        new_stk_from_zero.add(r.code6)
        cov_stats[f"K={K}"] = {
            "pairs": int(len(sub_k)),
            "unique_stocks": int(len(stk_k)),
            "all_master_hit": int(len(stk_k & all_master_codes)),
            "all_master_total": int(len(all_master_codes)),
            "sw3_raw_hit": int(len(sw3_k)),
            "sw3_raw_total": int(len(sw3_raw_codes)),
            "sw3_raw_pct": round(len(sw3_k) / max(len(sw3_raw_codes), 1) * 100.0, 2),
            "new_sub_tags_vs_20261202_npz": int(new_bits),
            "zero_sub_stocks_unlocked": int(len(new_stk_from_zero)),
        }

    # Build enrichment catalog (as of 2026-12-07)
    k3_df = map_df[map_df["total_cnt_asof"] >= 3].sort_values(
        ["code6", "total_cnt_asof", "n1_cnt_asof", "sub_id"], ascending=[True, False, False, True]
    )
    cat_rows = []
    tm_lu = tm.set_index("code6").to_dict(orient="index")
    for c6, g in k3_df.groupby("code6", sort=False):
        meta = tm_lu.get(c6, {})
        subs = g["sub_id"].tolist()
        cnts = g["total_cnt_asof"].tolist()
        sub_names = g["sub_name"].tolist()
        pri_sub = subs[0]
        pri_name = sub_names[0]
        pri_cnt = int(cnts[0])
        stk_tot = int(g["stock_total_posts"].iloc[0])
        sec_subs = [f"{s}({c})" for s, c in zip(subs[1:5], cnts[1:5])]
        j = npz_c2j.get(c6)
        old_npz_subs = [sub_ids_npz[k] for k in range(len(sub_ids_npz)) if (int(npz_last_mask[j]) >> k) & 1] if j is not None else []
        new_added = [s for s in subs if s not in old_npz_subs]
        sw2_s = str(meta.get("sw2", ""))
        old_cid = ztl.tax.map_sw2_to_us_cid(sw2_s, old_npz_subs[0] if old_npz_subs else "", "")
        new_cid = ztl.map_us_cid_with_zsxq(sw2_s, pri_sub, "", zsxq_primary_sub=pri_sub)
        cat_rows.append({
            "code6": c6,
            "name": str(meta.get("name", "")),
            "master_source": str(meta.get("source", "")),
            "sw1": str(meta.get("sw1", "")),
            "sw2": sw2_s,
            "sw3": str(meta.get("sw3", "")),
            "old_primary_theme": str(meta.get("primary_theme", "")),
            "old_npz_subs": "|".join(old_npz_subs),
            "zsxq_primary_sub": pri_sub,
            "zsxq_primary_name": pri_name,
            "zsxq_primary_cnt": pri_cnt,
            "zsxq_total_posts": stk_tot,
            "zsxq_primary_share": round(pri_cnt / max(stk_tot, 1), 3),
            "zsxq_all_k3_subs": "|".join(f"{s}({c})" for s, c in zip(subs, cnts)),
            "zsxq_new_added_subs": "|".join(new_added),
            "old_us_cid": int(old_cid),
            "new_us_cid": int(new_cid),
            "us_cid_upgraded": int(old_cid != new_cid),
            "act_date_k3_primary": str(g["act_date_k3"].iloc[0]),
        })
    cat_df = pd.DataFrame(cat_rows).sort_values(
        ["us_cid_upgraded", "zsxq_primary_cnt"], ascending=[False, False]
    ).reset_index(drop=True)

    if save_outputs:
        target_dir = Path(out_dir) if out_dir is not None else THIS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        map_df.to_parquet(target_dir / "zsxq_pit_theme_map.parquet", index=False, compression="zstd")
        ev_df.to_parquet(target_dir / "zsxq_pit_theme_events.parquet", index=False, compression="zstd")
        cat_df.to_csv(target_dir / "zsxq_theme_enrichment_catalog.csv", index=False, encoding="utf-8-sig")
        (target_dir / "coverage_stats.json").write_text(json.dumps(cov_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Coverage Stats ===")
    print(json.dumps(cov_stats, ensure_ascii=False, indent=2))
    print("\n=== Target Cross-Industry Stocks ===")
    for nm in ("浙江荣泰", "银轮股份", "联讯仪器", "安培龙", "航天科技"):
        row = cat_df[cat_df["name"] == nm]
        if not row.empty:
            r = row.iloc[0]
            print(f"  {r['code6']} {r['name']} ({r['master_source']} {r['sw2']}->{r['sw3']}): pri={r['zsxq_primary_sub']}({r['zsxq_primary_cnt']}/{r['zsxq_total_posts']}, act={r['act_date_k3_primary']}) | cid {r['old_us_cid']}->{r['new_us_cid']} | new_vs_npz={r['zsxq_new_added_subs']}")
    print(f"\nSaved outputs in {time.time()-t0:.1f}s")
    return {"map_df": map_df, "ev_df": ev_df, "cat_df": cat_df, "cov_stats": cov_stats}


if __name__ == "__main__":
    build_pit_mapping()
