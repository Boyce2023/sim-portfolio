#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""refresh_mainline_wave_elo_daily.py — Idempotent atomic daily EOD updater for L5.4 mainline & Wave-Elo."""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from _atomic_io import atomic_write_json, atomic_write_parquet, process_flock

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR_DEFAULT = SIM / "data"
RD064_DIR_DEFAULT = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
LOCK_PATH_DEFAULT = DATA_DIR_DEFAULT / ".locks/refresh_mainline_wave_elo_daily.lock"
TZ_CST = ZoneInfo("Asia/Shanghai")
BASE_SEAL_DATE = "2026-12-11"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_a_daily_max_date(a_daily_pq: Path) -> str:
    df = pd.read_parquet(a_daily_pq, columns=["date"])
    if df.empty:
        raise RuntimeError(f"Empty a_daily parquet: {a_daily_pq}")
    mx = pd.to_datetime(df["date"]).max()
    return mx.strftime("%Y-%m-%d")


def _parquet_date_max(path: Path, col: str) -> str:
    if not path.exists():
        return ""
    df = pd.read_parquet(path, columns=[col])
    if df.empty:
        return ""
    return str(df[col].astype(str).str[:10].max())


def _cast_to_reference_schema(df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    out = df[list(ref_df.columns)].copy()
    for col in ref_df.columns:
        rdt = ref_df[col].dtype
        if str(out[col].dtype) != str(rdt):
            try:
                out[col] = out[col].astype(rdt)
            except Exception:
                pass
    return out


def _refresh_live_master(
    target_d: str,
    ml_live_pq: Path,
    ml_live_json: Path,
    stock_flow_pq: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Atomically advance all_a_mainline_live_master.parquet & .json to target_d (anchored to a_daily)."""
    if not ml_live_pq.exists():
        raise FileNotFoundError(f"Missing live master parquet: {ml_live_pq}")
    lm = pd.read_parquet(ml_live_pq)
    prev_asof = str(lm["live_as_of_date"].astype(str).str[:10].max()) if not lm.empty else ""
    lm["code6"] = lm["code6"].astype(str).str.zfill(6)
    lm["live_as_of_date"] = target_d

    sf_day = pd.DataFrame()
    if stock_flow_pq.exists():
        sf_day = pd.read_parquet(
            stock_flow_pq,
            columns=["date", "code6", "name", "is_st", "listed_days"],
            filters=[("date", "==", target_d)],
        )
    updated_meta = 0
    sf_by_code: dict[str, tuple[str, bool, int]] = {}
    if not sf_day.empty:
        sf_day["code6"] = sf_day["code6"].astype(str).str.zfill(6)
        sf_day = sf_day.drop_duplicates("code6", keep="last")
        for r in sf_day.itertuples(index=False):
            nm = str(r.name).strip() if pd.notna(r.name) else ""
            ist = bool(r.is_st) if pd.notna(r.is_st) else False
            ld = int(r.listed_days) if pd.notna(r.listed_days) else -1
            sf_by_code[str(r.code6)] = (nm, ist, ld)
        mask = lm["code6"].isin(sf_by_code)
        updated_meta = int(mask.sum())
        if updated_meta > 0:
            lm.loc[mask, "is_st"] = lm.loc[mask, "code6"].map(lambda c: sf_by_code[c][1]).astype(bool)
            ld_new = lm.loc[mask, "code6"].map(lambda c: sf_by_code[c][2])
            valid_ld = ld_new >= 0
            if valid_ld.any():
                idx_ld = lm.loc[mask].index[valid_ld]
                lm.loc[idx_ld, "listed_days"] = ld_new[valid_ld].astype(lm["listed_days"].dtype)
            nm_new = lm.loc[mask, "code6"].map(lambda c: sf_by_code[c][0])
            valid_nm = nm_new.str.len() > 0
            if valid_nm.any():
                idx_nm = lm.loc[mask].index[valid_nm]
                lm.loc[idx_nm, "name"] = nm_new[valid_nm]

    if not dry_run:
        atomic_write_parquet(lm, ml_live_pq, index=False)
        if ml_live_json.exists():
            jdoc = json.loads(ml_live_json.read_text(encoding="utf-8"))
            jdoc["live_as_of_date"] = target_d
            jdoc["generated_at"] = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S")
            stocks = jdoc.get("stocks")
            if isinstance(stocks, dict):
                for c6, rec in stocks.items():
                    if not isinstance(rec, dict):
                        continue
                    rec["live_as_of_date"] = target_d
                    upd = sf_by_code.get(str(c6).zfill(6))
                    if upd:
                        if upd[0]:
                            rec["name"] = upd[0]
                        rec["is_st"] = upd[1]
                        if upd[2] >= 0:
                            rec["listed_days"] = upd[2]
            atomic_write_json(ml_live_json, jdoc, indent=None)

    return {
        "prev_live_asof": prev_asof,
        "new_live_asof": target_d,
        "rows": int(len(lm)),
        "meta_refreshed": updated_meta,
    }


def _refresh_wave_and_elo(
    target_d: str,
    data_dir: Path,
    rd064_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Incrementally advance RD064 waves, daily_l2_ignition, and Wave-Elo to target_d (<= BASE_SEAL_DATE untouched)."""
    a_daily_pq = data_dir / "cn_hk_price_db/a_daily.parquet"
    a_delist_pq = data_dir / "cn_hk_price_db/a_delisted_daily.parquet"
    stock_flow_pq = data_dir / "feature_store/stock_flow_chip_pit.parquet"
    ml_pit_pq = data_dir / "mainline_master/all_a_mainline_pit_5y.parquet"
    elo_pq = data_dir / "mainline_master/stock_wave_elo_pit_5y.parquet"
    elo_fb_pq = rd064_dir / "stock_wave_elo_pit_5y.parquet"
    ign_pq = rd064_dir / "daily_l2_ignition_5y_pit.parquet"
    waves_pq = rd064_dir / "track_discrete_waves_5y_pit.parquet"
    panel_pq = rd064_dir / "stock_wave_realized_panel.parquet"

    wd_mod = _load_module("_rd064_wd_inc", RD064_DIR_DEFAULT / "01_wave_detector.py")
    elo_mod = _load_module("_rd064_elo_inc", RD064_DIR_DEFAULT / "02_wave_elo_engine.py")
    wd_mod.DAILY_PATH = a_daily_pq
    wd_mod.DELIST_PATH = a_delist_pq
    wd_mod.FLOW_CHIP_PATH = stock_flow_pq
    wd_mod.PIT_PATH = ml_pit_pq

    waves_new, panel_new, daily_new = wd_mod.run_pipeline(truncate_date=target_d)
    tail_dates = sorted(
        d for d in daily_new["trade_date"].astype(str).str[:10].unique()
        if BASE_SEAL_DATE < d <= target_d
    )

    def _merge_sealed(existing_pq: Path, fresh_df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        fresh_tail = fresh_df[
            (fresh_df[date_col].astype(str).str[:10] > BASE_SEAL_DATE)
            & (fresh_df[date_col].astype(str).str[:10] <= target_d)
        ].copy()
        if existing_pq.exists():
            old_df = pd.read_parquet(existing_pq)
            sealed = old_df[old_df[date_col].astype(str).str[:10] <= BASE_SEAL_DATE].copy()
            if fresh_tail.empty:
                return sealed
            return pd.concat([sealed, _cast_to_reference_schema(fresh_tail, old_df)], ignore_index=True)
        return fresh_df[fresh_df[date_col].astype(str).str[:10] <= target_d].copy()

    waves_merged = _merge_sealed(waves_pq, waves_new, "wave_confirm_end_date")
    panel_merged = _merge_sealed(panel_pq, panel_new, "wave_confirm_end_date")
    daily_merged = _merge_sealed(ign_pq, daily_new, "trade_date")

    ml_cols = [
        "as_of_date", "code6", "name", "is_delisted", "l1_id", "l1_name",
        "l2_id", "l2_name", "total_score", "rank_in_l1", "rank_in_l2",
        "stock_ml_rank", "stock_ml_weight", "core_tier", "dragon_decouple_flag",
    ]
    mainline = pd.read_parquet(ml_pit_pq, columns=ml_cols)
    mainline = mainline[mainline["as_of_date"].astype(str).str[:10] <= target_d].copy()
    panel_w = panel_merged.merge(
        waves_merged[["l2_id", "wave_id", "member_cnt_wave"]],
        on=["l2_id", "wave_id"], how="left",
    )
    eom_dates = sorted(mainline["as_of_date"].astype(str).str[:10].unique().tolist())
    eom_set = set(eom_dates)
    ml_by_dt = {
        dt: {l2: g for l2, g in g_dt.groupby("l2_id", sort=False)}
        for dt, g_dt in mainline.groupby("as_of_date", sort=False)
    }
    panel_grp = {k: g for k, g in panel_w.groupby(["l2_id", "wave_id"], sort=False)}
    waves_by_end: dict[str, list[tuple[str, int, str, int]]] = {}
    for _, w in waves_merged.sort_values(["wave_confirm_end_date", "l2_id", "wave_id"]).iterrows():
        waves_by_end.setdefault(str(w["wave_confirm_end_date"])[:10], []).append(
            (str(w["l2_id"]), int(w["wave_id"]), str(w["l1_id"]), int(w["member_cnt_wave"]))
        )

    tail_set = set(tail_dates)
    all_dates = sorted(eom_set | set(waves_by_end.keys()) | tail_set)
    latest_eom_l2: dict[str, pd.DataFrame] = {}
    state: dict[tuple[str, str], dict[str, Any]] = {}
    l1_leads: dict[str, list[tuple[str, str, str]]] = {}
    tail_chunks: list[pd.DataFrame] = []
    new_wave_ends = 0

    for dt in all_dates:
        if dt > target_d:
            break
        if dt in eom_set:
            for l2_id, g_l2 in ml_by_dt[dt].items():
                latest_eom_l2[l2_id] = g_l2
        closed_l2s: list[tuple[str, int]] = []
        for l2_id, wid, l1_id, mcnt in waves_by_end.get(dt, []):
            g = panel_grp.get((l2_id, wid))
            if g is not None and mcnt >= elo_mod.MIN_WAVE_MEMBERS:
                for _, r in g.iterrows():
                    pct = r["stock_pct_rank_in_track"]
                    if pd.isna(pct):
                        continue
                    c = str(r["code6"]).zfill(6)
                    st = state.setdefault(
                        (c, l2_id),
                        {"raw_elo": 1000.0, "lc": 0, "ms": 0, "last_lead_end": "", "last_pct": np.nan, "last_wid": 0},
                    )
                    exp = 1.0 / (1.0 + 10.0 ** ((1000.0 - st["raw_elo"]) / 400.0))
                    bonus = 0.25 if pct >= elo_mod.LEAD_PCT_THR else (0.10 if pct >= elo_mod.MID_PCT_THR else 0.0)
                    st["raw_elo"] = st["raw_elo"] + elo_mod.K_ELO * ((float(pct) + bonus) - exp)
                    st["last_pct"] = float(pct)
                    st["last_wid"] = wid
                    if pct >= elo_mod.LEAD_PCT_THR:
                        st["lc"] += 1
                        st["ms"] = 0
                        st["last_lead_end"] = dt
                        l1_leads.setdefault(c, []).append((dt, l1_id, l2_id))
                    elif st["lc"] >= 1 and pct < elo_mod.MISS_PCT_THR:
                        st["ms"] += 1
            closed_l2s.append((l2_id, wid))
            if dt > BASE_SEAL_DATE:
                new_wave_ends += 1
        if dt <= BASE_SEAL_DATE:
            continue
        emitted_today: set[str] = set()
        if dt in eom_set:
            for l2_id, g_l2 in ml_by_dt[dt].items():
                tail_chunks.append(elo_mod._emit_l2_snapshot(dt, "eom", 0, g_l2, state, l1_leads))
                emitted_today.add(l2_id)
        for l2_id, wid in closed_l2s:
            if l2_id not in emitted_today and l2_id in latest_eom_l2:
                tail_chunks.append(elo_mod._emit_l2_snapshot(dt, "wave_end", wid, latest_eom_l2[l2_id], state, l1_leads))
                emitted_today.add(l2_id)
        if dt in tail_set:
            for l2_id, g_l2 in latest_eom_l2.items():
                if l2_id not in emitted_today:
                    tail_chunks.append(elo_mod._emit_l2_snapshot(dt, "daily_live", 0, g_l2, state, l1_leads))
                    emitted_today.add(l2_id)

    elo_src = elo_pq if elo_pq.exists() else elo_fb_pq
    if not elo_src.exists():
        raise FileNotFoundError(f"Missing baseline Wave-Elo parquet: {elo_pq}")
    old_elo = pd.read_parquet(elo_src)
    sealed_elo = old_elo[old_elo["as_of_date"].astype(str).str[:10] <= BASE_SEAL_DATE].copy()
    if tail_chunks:
        tail_elo = _cast_to_reference_schema(pd.concat(tail_chunks, ignore_index=True), old_elo)
        elo_merged = pd.concat([sealed_elo, tail_elo], ignore_index=True)
    else:
        elo_merged = sealed_elo

    if not dry_run:
        atomic_write_parquet(waves_merged, waves_pq, index=False)
        atomic_write_parquet(panel_merged, panel_pq, index=False)
        atomic_write_parquet(daily_merged, ign_pq, index=False)
        atomic_write_parquet(elo_merged, elo_pq, index=False)
        if elo_fb_pq.parent.exists():
            atomic_write_parquet(elo_merged, elo_fb_pq, index=False)

    return {
        "tail_dates": tail_dates,
        "new_wave_ends": new_wave_ends,
        "elo_max_date": str(elo_merged["as_of_date"].astype(str).str[:10].max()),
        "elo_rows": int(len(elo_merged)),
        "ign_max_date": str(daily_merged["trade_date"].astype(str).str[:10].max()),
        "ign_rows": int(len(daily_merged)),
    }


def run_daily_refresh(
    as_of: str | None = None,
    data_dir: Path = DATA_DIR_DEFAULT,
    rd064_dir: Path = RD064_DIR_DEFAULT,
    lock_path: Path | None = None,
    dry_run: bool = False,
    force: bool = False,
    check_only: bool = False,
    allow_synthetic_asof: bool = False,
) -> dict[str, Any]:
    """Idempotent locked daily refresh for mainline live master + RD064 waves/ignition + Wave-Elo."""
    t0 = time.time()
    a_daily_pq = data_dir / "cn_hk_price_db/a_daily.parquet"
    stock_flow_pq = data_dir / "feature_store/stock_flow_chip_pit.parquet"
    ml_live_pq = data_dir / "mainline_master/all_a_mainline_live_master.parquet"
    ml_live_json = data_dir / "mainline_master/all_a_mainline_live_master.json"
    elo_pq = data_dir / "mainline_master/stock_wave_elo_pit_5y.parquet"
    ign_pq = rd064_dir / "daily_l2_ignition_5y_pit.parquet"

    a_daily_max = resolve_a_daily_max_date(a_daily_pq)
    target_d = str(as_of)[:10] if as_of else a_daily_max
    if (not allow_synthetic_asof) and target_d > a_daily_max:
        raise ValueError(f"Requested as_of={target_d} exceeds a_daily max_date={a_daily_max}")

    cur_live = _parquet_date_max(ml_live_pq, "live_as_of_date")
    cur_elo = _parquet_date_max(elo_pq, "as_of_date")
    cur_ign = _parquet_date_max(ign_pq, "trade_date")
    already_fresh = (cur_live == target_d) and (cur_elo >= target_d) and (cur_ign >= target_d)
    if check_only:
        return {
            "status": "OK" if already_fresh else "STALE",
            "target_date": target_d, "a_daily_max": a_daily_max,
            "live_asof": cur_live, "elo_max": cur_elo, "ign_max": cur_ign,
            "elapsed_sec": round(time.time() - t0, 3),
        }
    if already_fresh and (not force):
        return {
            "status": "FRESH_SKIP",
            "target_date": target_d, "a_daily_max": a_daily_max,
            "live_asof": cur_live, "elo_max": cur_elo, "ign_max": cur_ign,
            "elapsed_sec": round(time.time() - t0, 3),
        }

    lp = lock_path or (data_dir / ".locks/refresh_mainline_wave_elo_daily.lock")
    with process_flock(lp, blocking=True):
        live_info = _refresh_live_master(target_d, ml_live_pq, ml_live_json, stock_flow_pq, dry_run=dry_run)
        wave_info = _refresh_wave_and_elo(target_d, data_dir=data_dir, rd064_dir=rd064_dir, dry_run=dry_run)
    return {
        "status": "DRY_RUN_OK" if dry_run else "UPDATED",
        "target_date": target_d, "a_daily_max": a_daily_max,
        "live": live_info, "wave_elo": wave_info,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Daily incremental updater for mainline live_master & Wave-Elo.")
    ap.add_argument("--as-of", default=None, help="Target trade date YYYY-MM-DD (default: a_daily max date)")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--rd064-dir", default=str(RD064_DIR_DEFAULT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--allow-synthetic-asof", action="store_true")
    args = ap.parse_args()
    res = run_daily_refresh(
        as_of=args.as_of,
        data_dir=Path(args.data_dir),
        rd064_dir=Path(args.rd064_dir),
        dry_run=args.dry_run,
        force=args.force,
        check_only=args.check_only,
        allow_synthetic_asof=args.allow_synthetic_asof,
    )
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("status") != "STALE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
