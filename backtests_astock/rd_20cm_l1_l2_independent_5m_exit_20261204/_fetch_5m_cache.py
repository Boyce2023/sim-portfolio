#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_fetch_5m_cache.py — Collect & backfill exact Baostock adjustflag=3 5m exit-window bars for L1 & L2."""
from __future__ import annotations

import datetime
import pickle
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_PQ = CACHE_DIR / "exit_5m_l1_l2.parquet"

sys.path.insert(0, str(SIM / "backtests_astock/rd_20cm_l2_l4_independent_cap_audit_20261204"))
import _audit_lib as al  # noqa: E402
import _u31_scorers as sc  # noqa: E402

CACHED_PQS = [
    SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/exit_5m_20cm.parquet",
    SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/intraday_5m_20cm_full.parquet",
    SIM / "backtests_astock/rd_20cm_divergence_2to3_rebuild_20261204/_cache/bs_5m_20cm_rebuild.parquet",
    SIM / "backtests_astock/rd_v25_overfitting_audit_20261203/_tmp_caches/bs_5m_true_fut.parquet",
    SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/baostock_5m_v231_backfill.parquet",
    SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/bs_5m_rebuild_backfill.parquet",
]


def _worker(args: tuple[int, list[tuple[str, str, str, set[str]]]]) -> list[tuple]:
    wid, q_list = args
    socket.setdefaulttimeout(8.0)
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"worker {wid} login fail: {lg.error_msg}")
    out: list[tuple] = []
    try:
        for idx, (c6, s_dt, e_dt, t_dts) in enumerate(q_list):
            if idx % 20 == 0:
                print(f"  [w{wid}] {idx}/{len(q_list)}", flush=True)
            bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
            rows: list[list[str]] = []
            for att in range(3):
                try:
                    rs = bs.query_history_k_data_plus(
                        bc, "date,time,open,high,low,close,volume,amount",
                        start_date=s_dt, end_date=e_dt, frequency="5", adjustflag="3",
                    )
                    if rs.error_code == "0":
                        while rs.next():
                            rows.append(rs.get_row_data())
                        break
                except Exception:
                    try:
                        bs.logout()
                    except Exception:
                        pass
                    time.sleep(0.5 * (att + 1))
                    bs.login()
            for rr in rows:
                dt_r = str(rr[0])[:10]
                if dt_r not in t_dts:
                    continue
                hh = int(str(rr[1])[8:12])
                out.append((
                    c6, dt_r, hh,
                    float(rr[2] or 0.0), float(rr[3] or 0.0), float(rr[4] or 0.0), float(rr[5] or 0.0),
                    float(rr[6] or 0.0), float(rr[7] or 0.0),
                ))
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    return out


def _build_queries(pairs: list[tuple[str, str]], max_gap: int = 5) -> list[tuple[str, str, str, set[str]]]:
    by_code: dict[str, list[str]] = {}
    for c6, dt in pairs:
        by_code.setdefault(c6, []).append(dt)
    qs: list[tuple[str, str, str, set[str]]] = []
    for c6, dts in sorted(by_code.items()):
        dts = sorted(set(dts))
        s_dt = e_dt = dts[0]
        cset = {dts[0]}
        for d in dts[1:]:
            if (datetime.date.fromisoformat(d) - datetime.date.fromisoformat(e_dt)).days <= max_gap:
                e_dt = d
                cset.add(d)
            else:
                qs.append((c6, s_dt, e_dt, cset))
                s_dt = e_dt = d
                cset = {d}
        qs.append((c6, s_dt, e_dt, cset))
    return qs


def main() -> None:
    t0 = time.time()
    d, ns, _, _, _ = al.load_and_verify_pit_data()
    l2 = al.build_leg_candidates(d, ns, "L2_Inst", "base")
    l1_src = d["l1"].copy()
    t1, s1 = ns["L1"]
    l1_src["score_uni"] = 70.0 + (l1_src["score_l1"].to_numpy(float) - t1) / s1 * 10.0 + sc._compute_pillar_deltas(l1_src, "L1", sc.DEFAULT_CFG, al.FINAL_4_ACT)
    l1 = l1_src[l1_src["score_uni"] >= sc.DEFAULT_CFG["thr_uni"]].sort_values(["dt", "c6", "score_uni"], ascending=[True, True, False]).drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)

    with open(SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204/_cache/daily_idx20_full.pkl", "rb") as f:
        d20 = pickle.load(f)

    needed: set[tuple[str, str]] = set()
    for df_leg in (l2, l1):
        for r in df_leg.itertuples(index=False):
            c6, bd = str(r.c6).zfill(6), str(r.dt)[:10]
            dc = d20.get(c6)
            if not dc or bd not in dc["d2i"]:
                continue
            b0 = dc["d2i"][bd]
            if b0 + 1 >= len(dc["dates"]):
                continue
            max_k = b0 + 1
            if dc["is_zt"][b0] or dc["is_zt"][b0 + 1]:
                k = b0 + 1
                while k < len(dc["dates"]) - 1 and (k - b0) < 10 and dc["is_zt"][k]:
                    k += 1
                max_k = max(max_k, k)
            for col in ("simp_exit_date", "v11_4b_exit_date"):
                ed = str(getattr(r, col, ""))[:10]
                if ed in dc["d2i"]:
                    max_k = max(max_k, dc["d2i"][ed])
            for k in range(b0 + 1, min(max_k + 1, len(dc["dates"]))):
                needed.add((c6, dc["dates"][k]))

    frames = []
    have: set[tuple[str, str]] = set()
    if OUT_PQ.exists():
        ex = pd.read_parquet(OUT_PQ)
        frames.append(ex)
        have.update(zip(ex["c6"].astype(str).str.zfill(6), ex["dt"].astype(str).str[:10]))
    for fp in CACHED_PQS:
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        cc = "c6" if "c6" in df.columns else "code6"
        dc_col = "dt" if "dt" in df.columns else "date"
        df["c6"] = df[cc].astype(str).str.zfill(6)
        df["dt"] = df[dc_col].astype(str).str[:10]
        if "hhmm_int" not in df.columns:
            if "hhmm" in df.columns:
                df["hhmm_int"] = df["hhmm"].astype(int)
            elif "time" in df.columns:
                df["hhmm_int"] = df["time"].astype(str).str[8:12].astype(int)
        sub_mask = [((c6, dt) in needed and (c6, dt) not in have) for c6, dt in zip(df["c6"], df["dt"])]
        sub = df.loc[sub_mask, ["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]].copy()
        if not sub.empty:
            frames.append(sub)
            have.update(zip(sub["c6"], sub["dt"]))

    todo = sorted(p for p in needed if p not in have)
    print(f"[fetch_5m] needed={len(needed)}, cached={len(needed)-len(todo)}, todo={len(todo)}", flush=True)
    if todo:
        qs = _build_queries(todo, max_gap=5)
        n_w = min(4, len(qs))
        tasks = [(w, qs[w::n_w]) for w in range(n_w)]
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            res = list(ex.map(_worker, tasks))
        new_rows = [r for sub in res for r in sub]
        if new_rows:
            frames.append(pd.DataFrame(new_rows, columns=["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]))
    if frames:
        comb = pd.concat(frames, ignore_index=True)
        comb["hhmm_int"] = comb["hhmm_int"].astype(int)
        comb = comb.drop_duplicates(["c6", "dt", "hhmm_int"], keep="last").sort_values(["c6", "dt", "hhmm_int"]).reset_index(drop=True)
        comb.to_parquet(OUT_PQ, index=False)
        cov = set(zip(comb["c6"], comb["dt"])) & needed
        print(f"[fetch_5m DONE] rows={len(comb):,}, coverage={len(cov)}/{len(needed)} ({len(cov)/max(1,len(needed))*100:.2f}%), elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
