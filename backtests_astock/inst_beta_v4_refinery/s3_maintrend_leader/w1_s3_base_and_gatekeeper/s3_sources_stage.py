"""Isolated Stage 2b worker: packs PIT lookup dicts into flat float32 stores & shards valuation once."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from s3_pit_hygiene import DATA_DIR, assert_rss_budget
from s3_pit_sources import (
    _date_to_int,
    build_fund_and_top50_pm_pit,
    build_statements_and_preannounce_pit,
    load_sw2021_map,
)
from s3_social_broker_heat import build_sw2_indrep_and_heat_matrices

pa.set_cpu_count(1)
pa.set_io_thread_count(1)


class FlatAsofStore:
    """Compact contiguous as-of lookup store (<30 MB RAM vs 700+ MB Python dict-of-arrays)."""

    def __init__(
        self,
        avail_int: np.ndarray,
        mat: np.ndarray,
        cols: list[str],
        slices: dict[str, list[int]],
        default_avail_int: np.ndarray | None = None,
    ):
        self.avail_int = avail_int
        self.mat = mat
        self.cols = cols
        self.col_to_j = {c: j for j, c in enumerate(cols)}
        self.slices = slices
        self.default_avail_int = default_avail_int

    def lookup(self, code6: str, kd_int: np.ndarray, out_cols: list[str], fill_zero: bool = False) -> dict[str, np.ndarray]:
        n = len(kd_int)
        sl = self.slices.get(code6)
        out: dict[str, np.ndarray] = {}
        if sl is None or sl[1] <= sl[0]:
            for c in out_cols:
                out[c] = np.zeros(n, dtype=np.float32) if fill_zero else np.full(n, np.nan, dtype=np.float32)
            av_out = np.zeros(n, dtype=np.int32)
            if self.default_avail_int is not None and len(self.default_avail_int) > 0:
                idx_d = np.searchsorted(self.default_avail_int, kd_int, side="right") - 1
                v_d = idx_d >= 0
                if v_d.any():
                    av_out[v_d] = self.default_avail_int[idx_d[v_d]]
            out["_avail_int"] = av_out
            return out
        s0, s1 = sl[0], sl[1]
        av = self.avail_int[s0:s1]
        idx = np.searchsorted(av, kd_int, side="right") - 1
        valid = idx >= 0
        g_idx = s0 + idx[valid]
        for c in out_cols:
            arr = np.zeros(n, dtype=np.float32) if fill_zero else np.full(n, np.nan, dtype=np.float32)
            j = self.col_to_j.get(c, -1)
            if j >= 0 and valid.any():
                arr[valid] = self.mat[g_idx, j]
            out[c] = arr
        av_out = np.zeros(n, dtype=np.int32)
        if valid.any():
            av_out[valid] = self.avail_int[g_idx]
        out["_avail_int"] = av_out
        return out

    @classmethod
    def from_map(
        cls,
        src_map: dict[str, dict[str, np.ndarray]],
        avail_key: str,
        cols: list[str],
        tmp_dir: Path,
        name: str,
        default_avail: list[int] | None = None,
    ) -> dict:
        tot = sum(len(d[avail_key]) for d in src_map.values())
        avail_int = np.empty(tot, dtype=np.int32)
        mat = np.empty((tot, len(cols)), dtype=np.float32)
        slices: dict[str, list[int]] = {}
        pos = 0
        for c6, d in src_map.items():
            m = len(d[avail_key])
            avail_int[pos : pos + m] = d[avail_key]
            for j, c in enumerate(cols):
                mat[pos : pos + m, j] = d[c]
            slices[c6] = [pos, pos + m]
            pos += m
        av_p = tmp_dir / f"flat_{name}_av.npy"
        mt_p = tmp_dir / f"flat_{name}_mat.npy"
        sl_p = tmp_dir / f"flat_{name}_slices.json"
        np.save(av_p, avail_int, allow_pickle=False)
        np.save(mt_p, mat, allow_pickle=False)
        meta_obj: dict = {"cols": cols, "slices": slices}
        if default_avail is not None:
            meta_obj["default_avail"] = default_avail
        sl_p.write_text(json.dumps(meta_obj), encoding="utf-8")
        return {"av": str(av_p), "mat": str(mt_p), "meta": str(sl_p)}

    @classmethod
    def load(cls, paths_dict: dict) -> "FlatAsofStore":
        meta = json.loads(Path(paths_dict["meta"]).read_text(encoding="utf-8"))
        da = meta.get("default_avail")
        return cls(
            avail_int=np.load(paths_dict["av"]),
            mat=np.load(paths_dict["mat"]),
            cols=meta["cols"],
            slices=meta["slices"],
            default_avail_int=np.array(da, dtype=np.int32) if da is not None else None,
        )


def shard_valuation_once(
    dates_all: np.ndarray,
    tickers_all: list[str],
    cutoff_date: str | None,
    tmp_dir: Path,
    chunk_size: int = 150,
) -> dict[str, list[str]]:
    """Stream a_valuation_isst_pit ONCE row-group by row-group -> batch-sharded float32 .npy files."""
    n_t = len(dates_all)
    n_s = len(tickers_all)
    date_to_t = {str(d): i for i, d in enumerate(dates_all)}
    tkr_to_s = {t: i for i, t in enumerate(tickers_all)}
    v_cols = ["isST", "float_mv_yi", "total_mv_yi", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"]
    mats = {c: np.full((n_t, n_s), np.nan, dtype=np.float32) for c in v_cols}

    pf = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=["date", "ticker"] + v_cols).to_pandas()
        df["date_str"] = df["date"].astype(str).str.slice(0, 10)
        if cutoff_date:
            df = df[df["date_str"] <= cutoff_date]
        df = df[df["date_str"] >= "2015-01-05"]
        if df.empty:
            continue
        ti = df["date_str"].map(date_to_t).fillna(-1).to_numpy(dtype=np.int32)
        si = df["ticker"].map(tkr_to_s).fillna(-1).to_numpy(dtype=np.int32)
        ok = (ti >= 0) & (si >= 0)
        if ok.any():
            ti_ok, si_ok = ti[ok], si[ok]
            for c in v_cols:
                mats[c][ti_ok, si_ok] = df[c].iloc[ok].to_numpy(dtype=np.float32)
        del df
        pa.default_memory_pool().release_unused()
    gc.collect()

    out_paths: dict[str, list[str]] = {}
    for c in v_cols:
        arr = mats.pop(c)
        plist: list[str] = []
        for b, s0 in enumerate(range(0, n_s, chunk_size)):
            p = tmp_dir / f"val_{c}_b{b}.npy"
            np.save(p, arr[:, s0 : s0 + chunk_size], allow_pickle=False)
            plist.append(str(p))
        out_paths[c] = plist
        del arr
        gc.collect()
    return out_paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2b worker: pack PIT sources & shard valuation.")
    ap.add_argument("--cutoff-date", type=str, default=None)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--meta-json", type=Path, required=True)
    ap.add_argument("--chunk-size", type=int, default=150)
    args = ap.parse_args()

    meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
    dates_all = np.array(meta["dates_all"], dtype=object)
    tickers_all = list(meta["tickers_all"])

    # 1. Shard valuation first while memory is fresh (6 x 67MB = ~400 MB)
    val_shards = shard_valuation_once(dates_all, tickers_all, args.cutoff_date, args.tmp_dir, chunk_size=args.chunk_size)
    assert_rss_budget(tag="stage2b_val")

    # 2. SW2021 + SW2 matrices
    sw_map = load_sw2021_map(args.cutoff_date)
    sw2_list = sorted({sw2 for arrs in sw_map.values() for sw2 in arrs[2] if sw2 and sw2 != "未知"})
    sw2_mats, sw2_to_idx, audit_ir_heat = build_sw2_indrep_and_heat_matrices(dates_all, sw2_list, args.cutoff_date)
    sw_serial = {c6: [arr[0].tolist(), arr[1].tolist(), arr[2].tolist()] for c6, arr in sw_map.items()}
    (args.tmp_dir / "sw_map.json").write_text(json.dumps(sw_serial, ensure_ascii=False), encoding="utf-8")
    sw2_paths = {}
    for mk, mat in sw2_mats.items():
        p = args.tmp_dir / f"sw2_{mk}.npy"
        np.save(p, mat, allow_pickle=False)
        sw2_paths[mk] = str(p)
    del sw_map, sw_serial, sw2_mats
    gc.collect()

    # 3. 3-Statements & Preannounce -> flat .npy
    stmt_cols = [
        "rev_q_yoy", "rev_q_qoq", "np_q_yoy", "np_ytd_yoy", "dnp_q_yoy", "dnp_q_qoq",
        "deduct_np_ratio_q", "gm_q", "gm_q_qoq", "gm_q_yoy",
        "inv_yoy", "neg_inv_scissors", "inv_minus_rev_yoy", "inv_turn_yoy_chg",
        "opex_ratio_q", "opex_ratio_q_yoy", "opex_ratio_q_qoq", "rd_ratio_q",
        "capex_to_rev_q", "capex_to_rev_ttm", "cl_yoy", "cl_qoq",
        "ocf_to_ni_q", "ocf_to_ni_ttm", "dnp_ttm", "rev_ttm",
    ]
    pre_cols = ["preann_amp_mid", "preann_decel_pp", "preann_is_neg_type", "preann_bad_exit_flag"]
    stmt_map, pre_map, audit_st_pre = build_statements_and_preannounce_pit(args.cutoff_date)
    stmt_flat = FlatAsofStore.from_map(stmt_map, "notice_int", stmt_cols, args.tmp_dir, "stmt")
    pre_flat = FlatAsofStore.from_map(pre_map, "notice_int", pre_cols, args.tmp_dir, "pre")
    del stmt_map, pre_map
    pa.default_memory_pool().release_unused()
    gc.collect()

    # 4. Fund Holdings & Top50 PM -> flat .npy
    fh_cols = ["fund_cnt", "fund_cnt_yoy", "hold_pct_float", "hold_pct_float_yoy", "fund_cnt_semi", "hold_pct_float_semi"]
    pm_cols = [
        "top50_pm_cnt", "top50_pm_cnt_qoq", "top50_pm_cnt_yoy", "top50_pm_wt_sum",
        "top50_pm_wt_chg_pp", "top50_pm_wt_chg_full_pp", "top50_pm_reduce_cnt",
        "top50_pm_add_cnt", "top50_pm_net_reduce_cnt", "top50_pm_new_entry_cnt",
        "top50_pm_heavy_add_cnt", "top50_pm_prev4q_max_cnt", "is_fresh_face_pit",
    ]
    fh_map, pm_map, audit_fh_pm = build_fund_and_top50_pm_pit(args.cutoff_date)
    pm_glob_av = audit_fh_pm.pop("pm_global_avail_ints", None)
    fh_flat = FlatAsofStore.from_map(fh_map, "avail_int", fh_cols, args.tmp_dir, "fh")
    pm_flat = FlatAsofStore.from_map(pm_map, "avail_int", pm_cols, args.tmp_dir, "pm", default_avail=pm_glob_av)
    del fh_map, pm_map
    pa.default_memory_pool().release_unused()
    gc.collect()
    rss = assert_rss_budget(tag="stage2b_done")

    out = {
        "val_shards": val_shards,
        "sw2_to_idx": sw2_to_idx,
        "sw2_paths": sw2_paths,
        "stmt_flat": stmt_flat,
        "pre_flat": pre_flat,
        "fh_flat": fh_flat,
        "pm_flat": pm_flat,
        "audit_st_pre": audit_st_pre,
        "audit_fh_pm": audit_fh_pm,
        "audit_ir_heat": audit_ir_heat,
        "rss_mb": round(rss, 1),
    }
    (args.tmp_dir / "sources_stage_meta.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[SourcesStage] packed flat stores + val shards | RSS={rss:.1f} MB")


if __name__ == "__main__":
    main()
