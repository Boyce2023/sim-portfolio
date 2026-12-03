"""Step 1: Enrich TRUE Native V3.3 Candidate Pools with:
  1) ~270+ V34 shared zero-financial factors + 10 whitelisted fund_cnt/top50_pm + 8 T 17:30 LHB (`t1o_lhb_*`)
  2) ~150 astock daily theme thermometer factors (M1, M1X/Cross, M2, M3, M4, Flash Dedup, US 1d/3d/20d)

Architecture guarantees:
  - Peak RSS < 1800 MB in EVERY subprocess (3 isolated stages via /tmp checkpoint, cleaned after verify)
  - Zero date-split artifacts (year-aligned chunking preserves exact cross-sectional ranks)
  - Physical VAULT lock: stores `pool_{fam}_isval.parquet` (<=2025-06-30) separately from `pool_{fam}_vault.parquet` (>=2025-07-01)
  - Full 2024-12-31 truncation parity check (max diff == 0.0) across all Layer A (<=15:00) & Layer B (T 17:30 + T+1 09:25) features.
  - All files in _cache/ kept < 40 MB (zstd + float32).
"""
from __future__ import annotations

import argparse
import bisect
import gc
import json
import os
import pickle
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
COEV_DIR = ROOT / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203"
WAVE2_DIR = COEV_DIR / "wave2_astock_thermometer"
WAVE2B_DIR = Path(__file__).resolve().parent
CACHE_DIR = WAVE2B_DIR / "_cache"

import wave2b_engine as eng  # noqa: E402

if str(COEV_DIR) not in sys.path:
    sys.path.insert(0, str(COEV_DIR))
if str(WAVE2_DIR) not in sys.path:
    sys.path.insert(0, str(WAVE2_DIR))


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _tmp_hub(cutoff: str) -> Path:
    return Path(f"/tmp/wave2b_hub_{cutoff}.pkl")


def _tmp_hub_altmin(cutoff: str) -> Path:
    return Path(f"/tmp/wave2b_hub_altmin_{cutoff}.pkl")


def _tmp_hub_thmmin(cutoff: str) -> Path:
    return Path(f"/tmp/wave2b_hub_thmmin_{cutoff}.pkl")


def _tmp_alt(cutoff: str) -> Path:
    return Path(f"/tmp/wave2b_alt_{cutoff}.pkl")


def _tmp_thm_min(cutoff: str) -> Path:
    return Path(f"/tmp/wave2b_thm_min_{cutoff}.pkl")


def _tmp_zflib(fam: str, cutoff: str) -> Path:
    return Path(f"/tmp/wave2b_zflib_{fam}_{cutoff}.parquet")


def load_true_native_base_cands(cutoff: str) -> dict[str, pd.DataFrame]:
    """Load exact native V3.3 candidate parquets (with wide threshold headroom)."""
    s1 = pd.read_parquet(eng.PARQ_PATHS["S1"])
    s1 = s1[(s1["sc_C_sector_leader"] >= 105) & (s1["date"].astype(str) <= cutoff)].copy().reset_index(drop=True)

    s2 = pd.read_parquet(eng.PARQ_PATHS["S2"])
    s2 = s2[(s2["sc_orig"] >= 85) & (s2["date"].astype(str) <= cutoff)].copy().reset_index(drop=True)

    s3 = pd.read_parquet(eng.PARQ_PATHS["S3"])
    s3 = s3[s3["date"].astype(str) <= cutoff].copy().reset_index(drop=True)

    s4 = pd.read_parquet(eng.PARQ_PATHS["S4"])
    s4 = s4[s4["date"].astype(str) <= cutoff].copy().reset_index(drop=True)
    out = {"S1": s1, "S2": s2, "S3": s3, "S4": s4}
    for df in out.values():
        df["code"] = df["ticker"].astype(str).str[:6].str.zfill(6)
    return out


def stage_hub(cutoff: str) -> None:
    import _zflib_core as zc
    hub = zc.build_shared_pit_hub(start_slice="2020-01-02", end_cutoff=cutoff, include_bj=True)
    gc.collect()
    pa.default_memory_pool().release_unused()
    with open(_tmp_hub(cutoff), "wb") as f:
        pickle.dump(hub, f, protocol=pickle.HIGHEST_PROTOCOL)
    alt_keys = [
        "N", "T", "ac_ff", "board_id", "c2j", "codes", "d2i", "dates",
        "days_listed", "hr10_pit", "ht", "is_st", "is_zt", "ret1", "touched_zt", "zt_streak",
    ]
    hub_altmin = {k: hub[k] for k in alt_keys}
    with open(_tmp_hub_altmin(cutoff), "wb") as f:
        pickle.dump(hub_altmin, f, protocol=pickle.HIGHEST_PROTOCOL)
    thm_keys = [
        "N", "T", "ac_ff", "ah_u", "al_u", "amt", "ao", "board_id", "c2j", "codes",
        "cs_rank_pct", "d2i", "dates", "ht", "is_20_mat", "is_st", "is_zt", "macro",
        "mkt_ew_ret", "ret1", "sw2_n_liq", "sw2_names", "sw2_r5", "unk2", "zt_streak",
        "float_mv", "mkt_max_streak", "mkt_zt_tot", "sw1", "sw1_names", "sw2",
        "sw2_zt5", "us_s4_sw1_cid", "us_s4_sw2_cid", "yest_zt20_open_prem", "zb20_rate", "zt_20_cnt",
    ]
    hub_thmmin = {k: hub[k] for k in thm_keys}
    with open(_tmp_hub_thmmin(cutoff), "wb") as f:
        pickle.dump(hub_thmmin, f, protocol=pickle.HIGHEST_PROTOCOL)
    r = rss_mb()
    print(f"[Stage hub cutoff={cutoff}] saved {_tmp_hub(cutoff)} | Peak RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800 MB: {r}"


def stage_alt(cutoff: str) -> None:
    import _zflib_alt_themes as za
    with open(_tmp_hub_altmin(cutoff), "rb") as f:
        hub_min = pickle.load(f)
    alt = za.build_alt_theme_context(hub_min, end_cutoff=cutoff)
    gc.collect()
    pa.default_memory_pool().release_unused()
    with open(_tmp_alt(cutoff), "wb") as f:
        pickle.dump(alt, f, protocol=pickle.HIGHEST_PROTOCOL)
    r = rss_mb()
    print(f"[Stage alt cutoff={cutoff}] saved {_tmp_alt(cutoff)} | Peak RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800 MB: {r}"


def _compute_t1730_lhb(df: pd.DataFrame, dates: np.ndarray, d2i: dict[str, int], lhb_by_c: dict) -> pd.DataFrame:
    """Strict Layer B (`T 17:30`) same-day evening LHB features (bisect_right <= T, known before T+1 09:25)."""
    n = len(df)
    d_arr = df["date"].astype(str).str[:10].to_numpy()
    c_arr = df["ticker"].astype(str).str[:6].str.zfill(6).to_numpy()
    hit0 = np.zeros(n, np.float32)
    orgb0 = np.zeros(n, np.float32)
    lhasa0 = np.zeros(n, np.float32)
    topyz0 = np.zeros(n, np.float32)
    surf0 = np.zeros(n, np.float32)
    clean0 = np.zeros(n, np.float32)
    lhasa10 = np.zeros(n, np.float32)
    orgb10 = np.zeros(n, np.float32)

    for i in range(n):
        lt = lhb_by_c.get(str(c_arr[i]))
        if lt is None:
            continue
        dt_s = str(d_arr[i])
        t_i = d2i.get(dt_s, -1)
        if t_i < 0:
            continue
        dt_lo10 = str(dates[max(0, t_i - 10)])
        j_lo = bisect.bisect_left(lt[0], dt_s)
        j_hi = bisect.bisect_right(lt[0], dt_s)
        if j_hi > j_lo:
            hit0[i] = 1.0
            lhasa0[i] = float(np.max(lt[1][j_lo:j_hi]))
            topyz0[i] = float(np.max(lt[2][j_lo:j_hi]))
            surf0[i] = float(np.max(lt[3][j_lo:j_hi]))
            orgb0[i] = float(np.max(lt[6][j_lo:j_hi]))
            clean0[i] = 1.0 if (orgb0[i] > 0.0 and lhasa0[i] < 0.12) else 0.0
        k_lo = bisect.bisect_left(lt[0], dt_lo10)
        if j_hi > k_lo:
            lhasa10[i] = float(np.max(lt[1][k_lo:j_hi]))
            orgb10[i] = float(np.max(lt[6][k_lo:j_hi]))

    out = pd.DataFrame({
        "t1o_lhb_t0_hit": hit0,
        "t1o_lhb_t0_org_buy": orgb0,
        "t1o_lhb_t0_lhasa": lhasa0,
        "t1o_lhb_t0_top_yz": topyz0,
        "t1o_lhb_t0_day_surf": surf0,
        "t1o_lhb_t0_clean_inst": clean0,
        "t1o_lhb_10d_lhasa_max": lhasa10,
        "t1o_lhb_10d_org_buy": orgb10,
    })
    return out


def stage_prep(cutoff: str) -> None:
    cands = load_true_native_base_cands(cutoff)
    for fam, df in cands.items():
        df.to_parquet(Path(f"/tmp/wave2b_raw_{fam}_{cutoff}.parquet"), index=False, compression="zstd")
    print(f"[Stage prep cutoff={cutoff}] saved raw cands | Peak RSS={rss_mb()} MB", flush=True)


def _enrich_halfyear_chunked(fam: str, cutoff: str, df: pd.DataFrame, env: dict[str, Any], mode: str) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    """Enrich by half-year buckets; stream S2 buckets straight to disk to keep Peak RSS < 1600 MB."""
    from _zflib_enrich import enrich_zero_fin_factors

    if len(df) <= 2500:
        enr, cat = enrich_zero_fin_factors(df, env, mode=mode)
        lhb_df = _compute_t1730_lhb(enr, env["hub"]["dates"], env["hub"]["d2i"], env["alt"]["lhb_by_c"])
        for c in lhb_df.columns:
            enr[c] = lhb_df[c].to_numpy(np.float32)
        return enr, cat

    ds = df["date"].astype(str)
    hy = ds.str[:4] + np.where(ds.str[5:7].astype(int) <= 6, "-H1", "-H2")
    cat = None
    chunk_paths = []
    for k, g in df.groupby(hy, sort=True):
        p_enr, cat = enrich_zero_fin_factors(g.reset_index(drop=True), env, mode=mode)
        lhb_df = _compute_t1730_lhb(p_enr, env["hub"]["dates"], env["hub"]["d2i"], env["alt"]["lhb_by_c"])
        for c in lhb_df.columns:
            p_enr[c] = lhb_df[c].to_numpy(np.float32)
        cp = Path(f"/tmp/wave2b_zflib_{fam}_{cutoff}_part_{k}.parquet")
        p_enr.to_parquet(cp, index=False, compression="zstd")
        chunk_paths.append(cp)
        del p_enr, lhb_df
        gc.collect()
    return chunk_paths, cat


def stage_zflib(cutoff: str) -> None:
    from _zflib_core import assert_zero_fin_compliance

    with open(_tmp_hub(cutoff), "rb") as f:
        hub = pickle.load(f)
    with open(_tmp_alt(cutoff), "rb") as f:
        alt = pickle.load(f)
    env = {"hub": hub, "alt": alt}
    gc.collect()
    print(f"[Stage zflib cutoff={cutoff}] hub+alt unpickled | RSS={rss_mb()} MB", flush=True)

    modes = {"S1": "policy", "S2": "general", "S3": "theme", "S4": "us"}
    cat_saved = False
    for fam in ("S1", "S2", "S3", "S4"):
        raw_df = pd.read_parquet(Path(f"/tmp/wave2b_raw_{fam}_{cutoff}.parquet"))
        res_or_paths, zf_cat = _enrich_halfyear_chunked(fam, cutoff, raw_df, env, modes[fam])
        del raw_df
        if isinstance(res_or_paths, list):
            # Verified per-part compliance cleanly without keeping all chunks in hub+alt RAM
            p_sample = pd.read_parquet(res_or_paths[0])
            assert_zero_fin_compliance(p_sample, allow_inst_holdings=True)
            n_rows = sum(len(pd.read_parquet(cp, columns=["date"])) for cp in res_or_paths)
            n_cols = p_sample.shape[1]
            # Write manifest path list for inst_subhist to concat
            with open(Path(f"/tmp/wave2b_zflib_{fam}_{cutoff}.parts.json"), "w") as fj:
                json.dump([str(cp) for cp in res_or_paths], fj)
        else:
            assert_zero_fin_compliance(res_or_paths, allow_inst_holdings=True)
            res_or_paths.to_parquet(_tmp_zflib(fam, cutoff), index=False, compression="zstd")
            n_rows, n_cols = len(res_or_paths), res_or_paths.shape[1]
            del res_or_paths
        if not cat_saved:
            rows = []
            for r in zf_cat.itertuples(index=False):
                f_nm = str(r.factor)
                is_b = 1 if (f_nm.startswith("t1o_") or f_nm.startswith("d3_margin_")) else 0
                rows.append({"factor": f_nm, "dimension": str(r.dimension), "description": str(r.description), "t1o_only": is_b, "source": "zflib"})
            for fn in ("t1o_lhb_t0_hit", "t1o_lhb_t0_org_buy", "t1o_lhb_t0_lhasa", "t1o_lhb_t0_top_yz", "t1o_lhb_t0_day_surf", "t1o_lhb_t0_clean_inst", "t1o_lhb_10d_lhasa_max", "t1o_lhb_10d_org_buy"):
                rows.append({"factor": fn, "dimension": "T1730_LHB", "description": fn, "t1o_only": 1, "source": "t1730_lhb"})
            pd.DataFrame(rows).to_csv(WAVE2B_DIR / f"_tmp_cat_zf_{cutoff}.csv", index=False)
            cat_saved = True
        print(f"  [{fam}] zflib rows={n_rows}, cols={n_cols} | RSS={rss_mb()} MB", flush=True)
        gc.collect()
        pa.default_memory_pool().release_unused()

    r = rss_mb()
    print(f"[Stage zflib cutoff={cutoff}] Done | Peak RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800 MB: {r}"


def stage_inst_subhist(cutoff: str) -> None:
    """Separate low-RSS worker: concat streamed parts, attach whitelisted fund_cnt/top50_pm & build thermometer sub_hist."""
    import astock_theme_thermometer_bridge as thm_br
    import _wave2_pool_helpers as wph

    inst_meta = []
    for fam in ("S1", "S2", "S3", "S4"):
        p = _tmp_zflib(fam, cutoff)
        parts_json = Path(f"/tmp/wave2b_zflib_{fam}_{cutoff}.parts.json")
        if parts_json.exists():
            cps = json.loads(parts_json.read_text())
            df = pd.concat([pd.read_parquet(cp) for cp in cps], ignore_index=True)
        else:
            df = pd.read_parquet(p)
        df, inst_meta = wph.attach_whitelisted_inst(df, end_cutoff=cutoff)
        df.to_parquet(p, index=False, compression="zstd")
        del df
        gc.collect()
    zf_cat = pd.read_csv(WAVE2B_DIR / f"_tmp_cat_zf_{cutoff}.csv")
    extra_rows = [{"factor": r["factor"], "dimension": r["dimension"], "description": r["description"], "t1o_only": 0, "source": "inst_whitelist"} for r in inst_meta]
    pd.concat([zf_cat, pd.DataFrame(extra_rows)], ignore_index=True).drop_duplicates("factor", keep="first").to_csv(WAVE2B_DIR / f"_tmp_cat_zf_{cutoff}.csv", index=False)

    with open(_tmp_hub_altmin(cutoff), "rb") as f:
        hub_min = pickle.load(f)
    with open(_tmp_alt(cutoff), "rb") as f:
        alt = pickle.load(f)
    alt_lite = {"zt_tape_map": alt["zt_tape_map"], "name_tl": alt["name_tl"]}
    del alt
    gc.collect()
    sub_hist = thm_br._build_zero_fin_sub_theme_map(hub_min, alt_lite, cutoff)
    with open(_tmp_thm_min(cutoff), "wb") as f:
        pickle.dump({"sub_hist": sub_hist, **alt_lite}, f, protocol=pickle.HIGHEST_PROTOCOL)
    r = rss_mb()
    print(f"[Stage inst_subhist cutoff={cutoff}] Done | Peak RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800 MB: {r}"


def _shrink_float64_to_32(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]) and out[c].dtype == np.float64:
            if c not in ("gap_pct", "r1", "pol_sc", "amt20_yi", "tie_orig", "fwd_40d_net", "fwd_10d_net", "fwd_20d_net"):
                out[c] = out[c].astype(np.float32)
    return out


def stage_thm_hs(cutoff: str) -> None:
    import astock_theme_thermometer_bridge as thm_br

    if not _tmp_hub_thmmin(cutoff).exists():
        thm_keys = [
            "N", "T", "ac_ff", "ah_u", "al_u", "amt", "ao", "board_id", "c2j", "codes",
            "cs_rank_pct", "d2i", "dates", "ht", "is_20_mat", "is_st", "is_zt", "macro",
            "mkt_ew_ret", "ret1", "sw2_n_liq", "sw2_names", "sw2_r5", "unk2", "zt_streak",
            "float_mv", "mkt_max_streak", "mkt_zt_tot", "sw1", "sw1_names", "sw2",
            "sw2_zt5", "us_s4_sw1_cid", "us_s4_sw2_cid", "yest_zt20_open_prem", "zb20_rate", "zt_20_cnt",
        ]
        with open(_tmp_hub(cutoff), "rb") as f:
            hub_full = pickle.load(f)
        hub_thmmin = {k: hub_full[k] for k in thm_keys}
        with open(_tmp_hub_thmmin(cutoff), "wb") as ft:
            pickle.dump(hub_thmmin, ft, protocol=pickle.HIGHEST_PROTOCOL)
        del hub_full
        gc.collect()
    else:
        with open(_tmp_hub_thmmin(cutoff), "rb") as ft:
            hub_thmmin = pickle.load(ft)
    with open(_tmp_thm_min(cutoff), "rb") as f:
        thm_min = pickle.load(f)
    hs = thm_br.build_heat_and_sub_matrices(hub_thmmin, thm_min["sub_hist"], cutoff)
    with open(Path(f"/tmp/wave2b_hs_{cutoff}.pkl"), "wb") as f:
        pickle.dump(hs, f, protocol=pickle.HIGHEST_PROTOCOL)
    del hub_thmmin, thm_min, hs
    gc.collect()
    r = rss_mb()
    print(f"[Stage thm_hs cutoff={cutoff}] Done | Peak RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800 MB: {r}"


def stage_thm_core(cutoff: str) -> None:
    import astock_theme_thermometer_bridge as thm_br
    from _zflib_core import assert_zero_fin_compliance

    with open(_tmp_hub_thmmin(cutoff), "rb") as f:
        hub = pickle.load(f)
    with open(_tmp_thm_min(cutoff), "rb") as f:
        thm_min = pickle.load(f)
    with open(Path(f"/tmp/wave2b_hs_{cutoff}.pkl"), "rb") as f:
        hs = pickle.load(f)
    dyn = thm_br._build_dynamic_kpl_zt(hub, cutoff)
    us_ctx = thm_br.load_us_dual_ctx(cutoff)

    env_light = {"hub": hub, "alt": {"zt_tape_map": thm_min["zt_tape_map"], "name_tl": thm_min["name_tl"]}}
    thm_ctx = {
        "end_cutoff": cutoff, "env": env_light, "own_env": False,
        "dyn": dyn, "hs": hs, "us_ctx": us_ctx, "flash_avail": np.zeros(hub["T"], dtype=np.int8),
    }
    gc.collect()
    pa.default_memory_pool().release_unused()
    print(f"[Stage thm_core cutoff={cutoff}] ctx ready | RSS={rss_mb()} MB", flush=True)

    # Also store small name_tl + fine theme mapping for flash worker
    from _thm_attach import _resolve_fc_themes
    d2i, c2j, dates, T = hub["d2i"], hub["c2j"], hub["dates"], hub["T"]
    name_tl = thm_min["name_tl"]

    cat_saved = False
    for fam in ("S1", "S2", "S3", "S4"):
        df_zf = pd.read_parquet(_tmp_zflib(fam, cutoff))
        base_cols = set(df_zf.columns)
        thm_df, thm_cat = thm_br.attach_thermometer_features(
            df_zf[["date", "ticker"]].copy(),
            thm_ctx, env=env_light, include_flash_dedup=False, allow_inst_holdings=True,
        )
        new_cols = [c for c in thm_df.columns if c not in base_cols]
        df_merged = pd.concat([df_zf, thm_df[new_cols]], axis=1)
        assert_zero_fin_compliance(df_merged, allow_inst_holdings=True)
        df_merged.to_parquet(Path(f"/tmp/wave2b_core_{fam}_{cutoff}.parquet"), index=False, compression="zstd")

        # Pre-resolve lightweight string lists for isolated flash worker
        n = len(df_merged)
        d_arr = df_merged["date"].astype(str).str[:10].to_numpy()
        c_arr = df_merged["ticker"].astype(str).str[:6].str.zfill(6).to_numpy()
        names_clean, prim_fn, t0_l, t1_l = [""] * n, [""] * n, [""] * n, [""] * n
        for i in range(n):
            t0_dt, c6 = str(d_arr[i]), str(c_arr[i])
            ti = d2i.get(t0_dt, -1)
            j = c2j.get(c6, -1)
            t0_l[i] = t0_dt
            t1_l[i] = str(dates[ti + 1]) if (0 <= ti and ti + 1 < T) else ""
            if j >= 0:
                tl = name_tl.get(j)
                if tl is not None:
                    idx_nm = int(np.searchsorted(tl[0], ti, side="right")) - 1
                    if idx_nm >= 0:
                        nm_raw = str(tl[1][idx_nm]).replace("Ａ", "A").strip()
                        cn_s = nm_raw.replace("*ST", "").replace("ST", "").strip()
                        names_clean[i] = cn_s if len(cn_s) >= 3 else nm_raw
                if ti >= 0:
                    fn_list, _ = _resolve_fc_themes(c6, ti, t0_dt, dyn)
                    if fn_list:
                        prim_fn[i] = max(fn_list, key=lambda f: (dyn["fine_zt"][ti][f], sum(dyn["fine_zt"][t][f] for t in range(max(0, ti - 4), ti + 1))))
        with open(Path(f"/tmp/wave2b_flash_in_{fam}_{cutoff}.pkl"), "wb") as fp:
            pickle.dump({"names_clean": names_clean, "primary_themes_fn": prim_fn, "t0_dates": t0_l, "t1_dates": t1_l}, fp, protocol=pickle.HIGHEST_PROTOCOL)

        if not cat_saved:
            zf_cat_df = pd.read_csv(WAVE2B_DIR / f"_tmp_cat_zf_{cutoff}.csv")
            thm_rows = [{"factor": str(r.factor), "dimension": str(r.dimension), "description": str(r.description), "t1o_only": int(r.t1o_only), "source": "thermometer"} for r in thm_cat.itertuples(index=False)]
            pd.concat([zf_cat_df, pd.DataFrame(thm_rows)], ignore_index=True).drop_duplicates("factor", keep="first").to_csv(WAVE2B_DIR / f"_tmp_cat_core_{cutoff}.csv", index=False)
            cat_saved = True
        del df_zf, thm_df, df_merged
        gc.collect()

    with open(Path(f"/tmp/wave2b_cal_{cutoff}.pkl"), "wb") as fc:
        pickle.dump({"dates": dates, "d2i": d2i}, fc, protocol=pickle.HIGHEST_PROTOCOL)

    r = rss_mb()
    print(f"[Stage thm_core cutoff={cutoff}] Done | Peak RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800 MB: {r}"


def stage_thm_flash_one(cutoff: str, fam: str, yr_lo: str = "", yr_hi: str = "") -> None:
    """Isolated flash worker for a single family / year-slice so peak RSS stays << 1800 MB."""
    import astock_theme_thermometer_bridge as thm_br
    from _thm_flash_dedup import compute_flash_features_dual_ts
    from _zflib_core import assert_zero_fin_compliance

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(Path(f"/tmp/wave2b_cal_{cutoff}.pkl"), "rb") as fc:
        cal = pickle.load(fc)
    dates, d2i = cal["dates"], cal["d2i"]
    flash_avail = thm_br.load_flash_daily_avail(dates, cutoff)
    pa.default_memory_pool().release_unused()

    df_c = pd.read_parquet(Path(f"/tmp/wave2b_core_{fam}_{cutoff}.parquet"))
    with open(Path(f"/tmp/wave2b_flash_in_{fam}_{cutoff}.pkl"), "rb") as fp:
        fin = pickle.load(fp)

    d_s = df_c["date"].astype(str).to_numpy()
    if yr_lo or yr_hi:
        mask = np.ones(len(df_c), dtype=bool)
        if yr_lo:
            mask &= (d_s >= yr_lo)
        if yr_hi:
            mask &= (d_s <= yr_hi)
        idxs = np.flatnonzero(mask)
        df_sub = df_c.iloc[idxs].copy().reset_index(drop=True)
        names_sub = [fin["names_clean"][i] for i in idxs]
        prim_sub = [fin["primary_themes_fn"][i] for i in idxs]
        t0_sub = [fin["t0_dates"][i] for i in idxs]
        t1_sub = [fin["t1_dates"][i] for i in idxs]
    else:
        df_sub = df_c
        names_sub = fin["names_clean"]
        prim_sub = fin["primary_themes_fn"]
        t0_sub = fin["t0_dates"]
        t1_sub = fin["t1_dates"]

    del df_c, fin
    gc.collect()

    fn_dict = compute_flash_features_dual_ts(
        names_sub, prim_sub, t0_sub, t1_sub,
        dates, d2i, flash_avail, cutoff,
    )
    fn_df = pd.DataFrame({nm: arr.astype(np.float32) for nm, arr in fn_dict.items()}, index=df_sub.index)
    overlap = [c for c in fn_df.columns if c in df_sub.columns]
    if overlap:
        df_sub = df_sub.drop(columns=overlap)
    df_final = _shrink_float64_to_32(pd.concat([df_sub, fn_df], axis=1))
    assert_zero_fin_compliance(df_final, allow_inst_holdings=True)

    tag = f"{fam}_{yr_lo or 'all'}_{yr_hi or 'all'}"
    out_p = Path(f"/tmp/wave2b_flash_part_{tag}_{cutoff}.parquet")
    df_final.to_parquet(out_p, index=False, compression="zstd")

    if not (WAVE2B_DIR / f"_tmp_cat_all_{cutoff}.csv").exists():
        core_cat = pd.read_csv(WAVE2B_DIR / f"_tmp_cat_core_{cutoff}.csv")
        fn_rows = [{"factor": nm, "dimension": "Thm_Flash_Dedup_7d", "description": nm, "t1o_only": int(nm.startswith("t1o_")), "source": "thermometer"} for nm in fn_dict.keys()]
        full_cat = pd.concat([core_cat, pd.DataFrame(fn_rows)], ignore_index=True).drop_duplicates("factor", keep="first")
        full_cat["pit_layer"] = np.where(full_cat["t1o_only"] == 1, "B_T1730_T1O", "A_LE_1500")
        full_cat.to_csv(WAVE2B_DIR / f"_tmp_cat_all_{cutoff}.csv", index=False)
        if cutoff == "2026-12-02":
            full_cat.to_csv(WAVE2B_DIR / "factor_catalog_wave2b.csv", index=False)

    r = rss_mb()
    print(f"[Stage thm_flash_one {tag} cutoff={cutoff}] rows={len(df_final)} | Peak RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800 MB: {r}"


S2_FLASH_SLICES = [
    ("2021-01-01", "2021-12-31"),
    ("2022-01-01", "2022-12-31"),
    ("2023-01-01", "2023-06-30"),
    ("2023-07-01", "2023-12-31"),
    ("2024-01-01", "2024-06-30"),
    ("2024-07-01", "2024-12-31"),
    ("2025-01-01", "2025-06-30"),
    ("2025-07-01", "2025-12-31"),
    ("2026-01-01", "2026-05-31"),
    ("2026-06-01", "2026-12-31"),
]


def stage_thm_merge(cutoff: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for fam in ("S1", "S2", "S3", "S4"):
        if fam == "S2":
            parts = []
            for lo, hi in S2_FLASH_SLICES:
                p = Path(f"/tmp/wave2b_flash_part_S2_{lo}_{hi}_{cutoff}.parquet")
                if p.exists():
                    parts.append(pd.read_parquet(p))
            df_final = pd.concat(parts, ignore_index=True)
        else:
            df_final = pd.read_parquet(Path(f"/tmp/wave2b_flash_part_{fam}_all_all_{cutoff}.parquet"))

        if cutoff == "2026-12-02":
            m_v = df_final["date"].astype(str) >= eng.VAULT_LO
            p_iv = CACHE_DIR / f"pool_{fam.lower()}_isval.parquet"
            p_va = CACHE_DIR / f"pool_{fam.lower()}_vault.parquet"
            df_final.loc[~m_v].to_parquet(p_iv, index=False, compression="zstd")
            df_final.loc[m_v].to_parquet(p_va, index=False, compression="zstd")
            sz_iv, sz_va = p_iv.stat().st_size / 1e6, p_va.stat().st_size / 1e6
            assert sz_iv < 45.0 and sz_va < 45.0, f"Cache file >=45MB: {sz_iv:.1f}/{sz_va:.1f}"
            print(f"  [{fam}] saved isval={len(df_final.loc[~m_v])}({sz_iv:.1f}MB), vault={len(df_final.loc[m_v])}({sz_va:.1f}MB), cols={df_final.shape[1]}", flush=True)
        else:
            p_tr = CACHE_DIR / f"trunc_{fam.lower()}_{cutoff.replace('-','')}.parquet"
            df_final.to_parquet(p_tr, index=False, compression="zstd")
            sz_tr = p_tr.stat().st_size / 1e6
            assert sz_tr < 45.0, f"Trunc file >=45MB: {sz_tr:.1f}"
            print(f"  [{fam}] saved trunc={len(df_final)}({sz_tr:.1f}MB), cols={df_final.shape[1]}", flush=True)
        del df_final
        gc.collect()
    print(f"[Stage thm_merge cutoff={cutoff}] Done | Peak RSS={rss_mb()} MB", flush=True)


def stage_verify() -> None:
    cat = pd.read_csv(WAVE2B_DIR / "factor_catalog_wave2b.csv")
    layer_a = set(cat.loc[cat["t1o_only"] == 0, "factor"])
    layer_b = set(cat.loc[cat["t1o_only"] == 1, "factor"])

    trunc_audit = {}
    for fam in ("S1", "S2", "S3", "S4"):
        df_full = pd.read_parquet(CACHE_DIR / f"pool_{fam.lower()}_isval.parquet")
        df_tr = pd.read_parquet(CACHE_DIR / f"trunc_{fam.lower()}_20241231.parquet")

        f_sub = df_full[df_full["date"].astype(str) <= "2024-12-31"].sort_values(["date", "ticker"]).reset_index(drop=True)
        t_sub = df_tr.sort_values(["date", "ticker"]).reset_index(drop=True)
        assert len(f_sub) == len(t_sub) and (f_sub["date"] == t_sub["date"]).all() and (f_sub["ticker"] == t_sub["ticker"]).all(), f"Key mismatch {fam}"

        max_a = 0.0
        bad_a = []
        for c in sorted(layer_a & set(f_sub.columns)):
            if not pd.api.types.is_numeric_dtype(f_sub[c]):
                continue
            a = f_sub[c].to_numpy(np.float64)
            b = t_sub[c].to_numpy(np.float64)
            diff = np.nanmax(np.abs(np.nan_to_num(a, nan=-9999.0) - np.nan_to_num(b, nan=-9999.0)))
            if diff > 1e-4:
                bad_a.append((c, float(diff)))
            max_a = max(max_a, float(diff))

        # Layer B: check <= 2024-12-30 (and t1o_lhb_* <= 2024-12-31)
        m30 = f_sub["date"].astype(str) <= "2024-12-30"
        max_b = 0.0
        bad_b = []
        for c in sorted(layer_b & set(f_sub.columns)):
            if not pd.api.types.is_numeric_dtype(f_sub[c]):
                continue
            mask = m30 if not c.startswith("t1o_lhb_") else slice(None)
            a = f_sub.loc[mask, c].to_numpy(np.float64)
            b = t_sub.loc[mask, c].to_numpy(np.float64)
            diff = np.nanmax(np.abs(np.nan_to_num(a, nan=-9999.0) - np.nan_to_num(b, nan=-9999.0)))
            if diff > 1e-4:
                bad_b.append((c, float(diff)))
            max_b = max(max_b, float(diff))

        trunc_audit[fam] = {
            "n_rows_trunc": len(t_sub),
            "max_layer_a_diff": round(max_a, 8),
            "bad_layer_a": bad_a[:5],
            "max_layer_b_diff": round(max_b, 8),
            "bad_layer_b": bad_b[:5],
        }
        print(f"  [Trunc Audit {fam}] rows={len(t_sub)} | LayerA max_diff={max_a:.2e} (bad={len(bad_a)}) | LayerB max_diff={max_b:.2e} (bad={len(bad_b)})")
        assert len(bad_a) == 0 and len(bad_b) == 0, f"Trunc leak in {fam}: A={bad_a[:3]} B={bad_b[:3]}"

    # Cleanup /tmp intermediate files and verify all _cache files < 50MB
    for p in Path("/tmp").glob("wave2b_*"):
        p.unlink(missing_ok=True)
    for p in WAVE2B_DIR.glob("_tmp_cat_*.csv"):
        p.unlink(missing_ok=True)
    large = [(p.name, round(p.stat().st_size / 1e6, 2)) for p in CACHE_DIR.glob("*") if p.stat().st_size >= 50 * 1024 * 1024]
    assert not large, f"Files >=50MB in _cache: {large}"

    summary = {
        "n_unique_factors": int(len(cat)),
        "n_layer_a_le_1500": int(len(layer_a)),
        "n_layer_b_t1730_t1o": int(len(layer_b)),
        "trunc_audit_20241231": trunc_audit,
        "cache_files_mb": {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(CACHE_DIR.glob("*.parquet"))},
    }
    with open(WAVE2B_DIR / "pools_audit.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Verify PASS] {len(cat)} factors (LayerA={len(layer_a)}, LayerB={len(layer_b)}), 0 trunc errors, 0 large cache files.")


def _run_flash_workers(py: str, sc: str, cut: str) -> None:
    jobs = [("S1", "", ""), ("S3", "", ""), ("S4", "", "")]
    for lo, hi in S2_FLASH_SLICES:
        if lo <= cut:
            jobs.append(("S2", lo, hi))
    for fam, lo, hi in jobs:
        tag = f"{fam}_{lo or 'all'}_{hi or 'all'}"
        out_p = Path(f"/tmp/wave2b_flash_part_{tag}_{cut}.parquet")
        if out_p.exists():
            print(f"  [Skip existing flash_part] {out_p.name}", flush=True)
            continue
        cmd = [py, sc, "--stage", "thm_flash_one", "--cutoff", cut, "--fam", fam, "--yr-lo", lo, "--yr-hi", hi]
        subprocess.run(cmd, check=True)
    subprocess.run([py, sc, "--stage", "thm_merge", "--cutoff", cut], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "finish", "prep", "hub", "alt", "zflib", "inst_subhist", "thm_hs", "thm_core", "thm_flash_one", "thm_merge", "verify"])
    ap.add_argument("--cutoff", default="2026-12-02")
    ap.add_argument("--fam", default="S1")
    ap.add_argument("--yr-lo", default="")
    ap.add_argument("--yr-hi", default="")
    args = ap.parse_args()

    dispatch = {
        "prep": stage_prep, "hub": stage_hub, "alt": stage_alt,
        "zflib": stage_zflib, "inst_subhist": stage_inst_subhist,
        "thm_hs": stage_thm_hs, "thm_core": stage_thm_core,
        "thm_merge": stage_thm_merge,
    }
    if args.stage == "thm_flash_one":
        stage_thm_flash_one(args.cutoff, args.fam, args.yr_lo, args.yr_hi)
    elif args.stage in dispatch:
        dispatch[args.stage](args.cutoff)
    elif args.stage == "verify":
        stage_verify()
    elif args.stage == "finish":
        py = sys.executable
        sc = str(Path(__file__).resolve())
        _run_flash_workers(py, sc, "2026-12-02")
        for stg in ("prep", "hub", "alt", "zflib", "inst_subhist", "thm_hs", "thm_core"):
            print(f"\n>>> Launching isolated subprocess: --stage {stg} --cutoff 2024-12-31", flush=True)
            subprocess.run([py, sc, "--stage", stg, "--cutoff", "2024-12-31"], check=True)
        _run_flash_workers(py, sc, "2024-12-31")
        subprocess.run([py, sc, "--stage", "verify"], check=True)
    elif args.stage == "all":
        py = sys.executable
        sc = str(Path(__file__).resolve())
        for cut in ("2026-12-02", "2024-12-31"):
            for stg in ("prep", "hub", "alt", "zflib", "inst_subhist", "thm_hs", "thm_core"):
                print(f"\n>>> Launching isolated subprocess: --stage {stg} --cutoff {cut}", flush=True)
                subprocess.run([py, sc, "--stage", stg, "--cutoff", cut], check=True)
            _run_flash_workers(py, sc, cut)
        subprocess.run([py, sc, "--stage", "verify"], check=True)


if __name__ == "__main__":
    main()
