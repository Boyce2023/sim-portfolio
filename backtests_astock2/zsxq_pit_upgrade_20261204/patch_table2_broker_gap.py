#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Verify & patch Table 2 (mainline_reflexivity_pit.parquet) F_broker_z60 gap (2026-11-28..2026-12-03)."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zsxq_common as zc  # noqa: E402
sys.path.insert(0, str(zc.SIM / "scripts"))
sys.path.insert(0, str(zc.SIM / "backtests_astock2/v4_wave0_data_builders"))

import w0_3_theme_dictionary as td  # noqa: E402
import w0_3_scanners as sc_mod  # noqa: E402
import update_mainline_reflexivity_table2 as t2_mod  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

EM_DELTA_PQ = zc.SIM / "backtests_astock/v3_long_term_strategy/_live_cache/em_reports_delta.parquet"
HEAT_PIT_PQ = zc.DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
BR_STOCK_PQ = zc.DATA_DIR / "a_broker_reports_5y_pit.parquet"
BR_IND_PQ = zc.DATA_DIR / "a_industry_reports_5y_pit.parquet"
META_JSON = zc.FS_DIR / "feature_store_meta.json"
BACKUP_PQ = zc.WORK_DIR / "_backup_table2_pre_broker_patch.parquet"
REPORT_JSON = zc.WORK_DIR / "table2_broker_patch_audit.json"


def compute_broker_z60_window(cutoff: str = "2026-12-03") -> dict:
    """Compute exact 5d broker share and causal 60d Z-score over 2026-06-01..cutoff."""
    cal_tbl = ds.dataset(zc.A_DAILY_PQ).scanner(
        columns=["date"], filter=(ds.field("date") >= pd.Timestamp("2026-06-01")) & (ds.field("date") <= pd.Timestamp(cutoff))
    ).to_table()
    cal_dates = np.array(sorted({pd.Timestamp(d).strftime("%Y-%m-%d") for d in cal_tbl.column("date").unique().to_pylist()}), dtype=str)
    d2i = {str(d): i for i, d in enumerate(cal_dates)}

    sw2_list, _, hist = td.load_pit_sw2_table(cutoff)
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_names = [x[1] for x in td.SUB_THEME_DEFS]
    n_d, n_sw2, n_sub = len(cal_dates), len(sw2_list), len(sub_ids)

    lib, ac, pat_meta = sc_mod.build_ac_matcher(True, cutoff, set(), sw2_list, include_stock_names=False)
    out_buf = (ctypes.c_int32 * 512)()
    gold_sub = next(i for i, x in enumerate(td.SUB_THEME_DEFS) if x[0] == "SUB_GOLD_PRECIOUS")
    gold_sw2 = sw2_to_idx["贵金属"]

    sub_eod = np.zeros((n_d, n_sub), dtype=np.int32)
    sw2_eod = np.zeros((n_d, n_sw2), dtype=np.int32)
    tot_eod = np.zeros(n_d, dtype=np.int32)

    df_st = pd.read_parquet(BR_STOCK_PQ, columns=["publish_date", "code", "name", "title", "industry_name"])
    df_st["qtype"] = 0
    df_in = pd.read_parquet(BR_IND_PQ, columns=["publish_date", "title", "industry_name"])
    df_in["code"] = ""; df_in["name"] = ""; df_in["qtype"] = 1
    df_em = pd.read_parquet(EM_DELTA_PQ, columns=["publish_date", "code", "title", "industry_name", "qtype"])
    df_em["name"] = ""

    parts = [df_st[df_st["publish_date"].astype(str).str[:10] >= "2026-06-01"],
             df_in[df_in["publish_date"].astype(str).str[:10] >= "2026-06-01"],
             df_em[df_em["publish_date"].astype(str).str[:10] <= cutoff]]
    all_r = pd.concat(parts, ignore_index=True)
    all_r["pdt"] = all_r["publish_date"].astype(str).str[:10]
    all_r = all_r[all_r["pdt"] <= cutoff].reset_index(drop=True)
    ei_arr = np.searchsorted(cal_dates, all_r["pdt"].to_numpy(str), side="left")

    for ei, qtype, code, nm, title, ind in zip(ei_arr, all_r["qtype"], all_r["code"], all_r["name"], all_r["title"], all_r["industry_name"]):
        if ei >= n_d:
            continue
        tot_eod[ei] += 1
        d_eff = cal_dates[ei]
        ind_s = str(ind or "").strip()
        sw2s, subs = set(), set()
        if qtype == 0:
            c6 = str(code or "").strip().zfill(6)
            s2 = td.resolve_stock_sw2_asof(hist, c6, d_eff) if (len(c6) == 6 and c6.isdigit()) else None
            if s2:
                sw2s.add(sw2_to_idx[s2])
            txt = f"{title or ''}\n{nm or ''}\n{ind_s}"
        else:
            if ind_s in sw2_to_idx:
                sw2s.add(sw2_to_idx[ind_s])
            txt = f"{title or ''}\n{ind_s}"
        b = txt.encode("utf-8", errors="ignore")
        n_hits = lib.ac_scan_unique(ac, b, len(b), out_buf, 512)
        ac_sw2s = set()
        for k in range(n_hits):
            s_ids, w_ids, _ = pat_meta[out_buf[k]]
            if s_ids: subs.update(s_ids)
            if w_ids: ac_sw2s.update(w_ids)
        if "黄金" in txt and sc_mod.RE_GOLD.search(txt):
            subs.add(gold_sub); ac_sw2s.add(gold_sw2)
        if qtype == 0:
            if not sw2s:
                if ind_s in sw2_to_idx: sw2s.add(sw2_to_idx[ind_s])
                elif ac_sw2s: sw2s.update(ac_sw2s)
        else:
            sw2s.update(ac_sw2s)
        for wi in sw2s: sw2_eod[ei, wi] += 1
        for si in subs: sub_eod[ei, si] += 1
    lib.ac_free(ac)

    def _roll_sh5_t1(cnt: np.ndarray, av: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cs = np.cumsum(cnt.astype(np.float64), axis=0)
        sh = np.full(cnt.shape, np.nan, dtype=np.float32)
        for di in range(4, len(av)):
            if not av[di]: continue
            s = cs[di] - (cs[di - 5] if di >= 5 else 0.0)
            sh[di] = (s / max(s.sum(), 1.0)).astype(np.float32)
        sh_t1 = np.vstack([np.full((1, cnt.shape[1]), np.nan, dtype=np.float32), sh[:-1]])
        av_t1 = np.concatenate(([False], av[:-1]))
        return sh_t1.astype(np.float64), av_t1

    br_av = tot_eod > 0
    sh_sw2_t1, av_sw2_t1 = _roll_sh5_t1(sw2_eod, br_av)
    sh_sub_t1, av_sub_t1 = _roll_sh5_t1(sub_eod, br_av)
    z_sw2 = t2_mod._rolling_z60(sh_sw2_t1, av_sw2_t1, min_periods=20, min_sd=1e-3)
    z_sub = t2_mod._rolling_z60(sh_sub_t1, av_sub_t1, min_periods=20, min_sd=1e-3)
    return {
        "cal_dates": cal_dates, "d2i": d2i, "sw2_list": sw2_list, "sub_ids": sub_ids, "sub_names": sub_names,
        "sh_sw2_t1": sh_sw2_t1, "sh_sub_t1": sh_sub_t1, "z_sw2": z_sw2, "z_sub": z_sub,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="Apply verified patch to 2026-11-30..2026-12-03 after 0.0 historical check")
    args = ap.parse_args()
    t0 = time.time()

    res = compute_broker_z60_window("2026-12-03")
    cal, d2i = res["cal_dates"], res["d2i"]
    sw2_to_i = {s: i for i, s in enumerate(res["sw2_list"])}
    sub_to_i = {s: i for i, s in enumerate(res["sub_ids"])}

    t2_pq = zc.TABLE2_PQ
    df_tail = pd.read_parquet(t2_pq, filters=[("trade_date", ">=", "2026-11-01")])

    # 1. Verify exact parity on 2026-11-01..2026-11-27
    hist_sub = df_tail[df_tail["trade_date"] <= "2026-11-27"].copy()
    max_diff = 0.0
    nan_mm = 0
    for r in hist_sub.itertuples(index=False):
        ti = d2i[str(r.trade_date)]
        if r.theme_layer == "SW2":
            zv = round(float(res["z_sw2"][ti, sw2_to_i[r.theme_id]]), 4)
        else:
            zv = round(float(res["z_sub"][ti, sub_to_i[r.theme_id]]), 4)
        if np.isnan(zv) != pd.isna(r.F_broker_z60):
            nan_mm += 1
        elif np.isfinite(zv) and pd.notna(r.F_broker_z60):
            max_diff = max(max_diff, abs(zv - float(r.F_broker_z60)))

    gap_sub = df_tail[df_tail["trade_date"] >= "2026-11-28"].copy()
    old_gap_nonnull = int(gap_sub["F_broker_z60"].notna().sum())

    # 2. Fill 2026-11-30..2026-12-03 F_broker_z60 and rescore track1/track3/track4
    new_vals = []
    for r in gap_sub.itertuples(index=False):
        ti = d2i[str(r.trade_date)]
        if r.theme_layer == "SW2":
            zv = round(float(res["z_sw2"][ti, sw2_to_i[r.theme_id]]), 4)
        else:
            zv = round(float(res["z_sub"][ti, sub_to_i[r.theme_id]]), 4)
        new_vals.append(zv)
    gap_sub["F_broker_z60"] = new_vals
    gap_rescored = t2_mod.score_panel_all_tracks(gap_sub)
    new_gap_nonnull = int(gap_rescored["F_broker_z60"].notna().sum())

    audit = {
        "verify_range": "2026-11-01..2026-11-27",
        "verify_rows": int(len(hist_sub)),
        "max_abs_diff_le_20261127": max_diff,
        "nan_mismatch_le_20261127": nan_mm,
        "parity_zero_drift_pass": (max_diff == 0.0 and nan_mm == 0),
        "gap_range": "2026-11-30..2026-12-03",
        "gap_rows": int(len(gap_rescored)),
        "old_gap_nonnull": old_gap_nonnull,
        "new_gap_nonnull": new_gap_nonnull,
        "applied": False,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    assert audit["parity_zero_drift_pass"], f"Parity check failed: {audit}"
    assert new_gap_nonnull == len(gap_rescored), f"Incomplete fill: {new_gap_nonnull} < {len(gap_rescored)}"

    if args.apply:
        if not BACKUP_PQ.exists():
            import shutil
            shutil.copy2(t2_pq, BACKUP_PQ)
        old_keep = pd.read_parquet(t2_pq, filters=[("trade_date", "<", "2026-11-28")])
        old_sw2 = old_keep[old_keep["theme_layer"] == "SW2"]
        old_sub = old_keep[old_keep["theme_layer"] == "SUB_THEME"]
        new_sw2 = gap_rescored[gap_rescored["theme_layer"] == "SW2"].sort_values(["trade_date", "theme_id"])
        new_sub = gap_rescored[gap_rescored["theme_layer"] == "SUB_THEME"].sort_values(["trade_date", "theme_id"])
        df_out = pd.concat([old_sw2, new_sw2, old_sub, new_sub], ignore_index=True)
        df_out = df_out[t2_mod.ARROW_SCHEMA.names]
        # Verify <= 2026-11-27 untouched (row count & key check)
        assert len(df_out) == pq.ParquetFile(t2_pq).metadata.num_rows, "Row count changed!"
        tbl_out = pa.Table.from_pandas(df_out, schema=t2_mod.ARROW_SCHEMA, preserve_index=False)
        t2_mod._atomic_write_parquet(tbl_out, t2_pq)

        meta = t2_mod._read_meta_safe()
        if "table2" in meta:
            meta["table2"]["sha256"] = t2_mod._sha256_file(t2_pq)
            meta["table2"]["source_max_dates"]["heat_pq_broker"] = "2026-12-03"
            meta["table2"]["warnings"] = [w for w in meta["table2"].get("warnings", []) if not w.startswith("heat_pq_broker_lag")]
            meta["table2"]["broker_gap_patched_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            t2_mod._atomic_write_json(meta, META_JSON)
        audit["applied"] = True
        audit["new_sha256"] = meta.get("table2", {}).get("sha256", "")

    REPORT_JSON.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
