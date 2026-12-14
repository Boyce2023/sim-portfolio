#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w1b_sg_pb_opt.py — RD068 Wave 1B: SG + PB + T2_L2PB_V2 + L5.1 Wideband Deep Audit & Optimization."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
L51_DIR = SIM / "l51_factor_lab"
RD062_DIR = SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD065_DIR = SIM / "backtests_astock2/rd065_l3_beta_gate_l53_20261214"
OUT_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(L50_DIR), str(L51_DIR), str(RD062_DIR), str(RD064_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402
import l51_lab_core as core  # noqa: E402
import stage2_small_reassembly_and_new_branches as s2  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402

IS_LO, IS_HI = "2021-01-04", "2024-12-31"
VAL_LO, VAL_HI = "2025-01-01", "2025-12-31"
DEV_CUT = "2025-12-31"
TRUNC_CUT = "2024-12-31"
OOS26_LO, FULL_END = "2026-01-01", "2026-12-08"
EXJUL_LO = "2026-08-01"

WINDOWS = [
    ("IS", IS_LO, IS_HI),
    ("VAL", VAL_LO, VAL_HI),
    ("DEV25", IS_LO, DEV_CUT),
    ("OOS26", OOS26_LO, FULL_END),
    ("26H2_exJul", EXJUL_LO, FULL_END),
    ("FULL", IS_LO, FULL_END),
]
FORBIDDEN_SUBS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_bj(val: Any) -> bool:
    s = str(val).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def load_mother_panel(cutoff: str = FULL_END) -> pd.DataFrame:
    """Load unified l50_master_panel + l50_sanity_20261208 strictly <= cutoff (zero fwd_*)."""
    m_path = L50_DIR / "l50_master_panel_2021_2026.parquet"
    s_path = L50_DIR / "l50_sanity_20261208.parquet"
    cols = [c for c in pq.ParquetFile(m_path).schema_arrow.names if not c.startswith("fwd_")]
    assert not any(any(sub in c.lower() for sub in FORBIDDEN_SUBS) for c in cols), "Forbidden col"
    df_m = pd.read_parquet(m_path, columns=cols, filters=[("date", "<=", cutoff)])
    if cutoff > "2026-12-02":
        df_s = pd.read_parquet(s_path, columns=cols, filters=[("date", "<=", cutoff)])
        px_c = ref._get_px(cutoff)
        m3_c = s4a.build_m3_resid_pit(px_c, cutoff)
        rec_s = s4a.compute_l48_exact_and_wide_pol(df_s, m3_c)
        df_s = df_s.copy()
        df_s["sc_l48"] = rec_s["sc_l48_recon_clamped"]
        df_s["br_l48"] = rec_s["br_recon"]
        df_s["tr_l48"] = rec_s["tr_recon"]
        df_s["hd_l48"] = rec_s["hd_recon"]
        df_s["tie_l48"] = rec_s["tie_recon"]
        df = pd.concat([df_m, df_s], ignore_index=True)
        del df_s, rec_s, m3_c
    else:
        df = df_m
    del df_m
    df = df[df["date"].astype(str).str[:10] <= cutoff].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    assert not df["code6"].astype(str).map(_is_bj).any(), "ZERO .BJ VIOLATION"
    gc.collect()
    return df


def attach_semiannual_fund_hold(df: pd.DataFrame, cutoff: str) -> tuple[np.ndarray, np.ndarray]:
    """Attach strictly PIT semi-annual (06/12) hold_pct_float_full & hold_mv_full_yi <= cutoff."""
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "hold_pct_float", "hold_mv"],
    )
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rd"] = fh["report_date"].astype(str).str[:10]
    fh = fh[(fh["av"] <= cutoff) & (fh["rd"].str[5:7].isin(["06", "12"]))].sort_values(["c6", "av", "rd"], kind="mergesort")
    fh["av_d"] = pd.to_datetime(fh["av"]).astype("int64")
    sd_ns = pd.to_datetime(df["date"].astype(str).str[:10]).to_numpy(dtype="int64")
    c6_arr = df["code6"].astype(str).str.zfill(6).to_numpy()
    by_c: dict[str, np.ndarray] = {}
    for i, c in enumerate(c6_arr):
        by_c.setdefault(c, []).append(i)
    by_c = {k: np.asarray(v, dtype=np.int32) for k, v in by_c.items()}

    M = len(df)
    hp_full = np.zeros(M, dtype=np.float32)
    hm_full = np.zeros(M, dtype=np.float32)
    for cs, g in fh.groupby("c6", sort=False):
        r_idx = by_c.get(str(cs))
        if r_idx is None:
            continue
        av_d = g["av_d"].to_numpy(np.int64)
        hp = pd.to_numeric(g["hold_pct_float"], errors="coerce").fillna(0.0).to_numpy(np.float32)
        hm = (pd.to_numeric(g["hold_mv"], errors="coerce").fillna(0.0) / 1e8).to_numpy(np.float32)
        pos = np.searchsorted(av_d, sd_ns[r_idx], side="right") - 1
        ok = pos >= 0
        hp_full[r_idx[ok]] = hp[pos[ok]]
        hm_full[r_idx[ok]] = hm[pos[ok]]
    return hp_full, hm_full


def build_all_w1b_inputs(df: pd.DataFrame, px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Assemble strictly causal L5.3, semi-annual hold_pct_float, T2_L2PB_V2, and L5.1 wideband inputs <= cutoff."""
    w04 = _load_mod("w04_w1b", RD064_DIR / "04_wave_elo_strategy_backtest.py")
    rd065 = _load_mod("rd065_w1b", RD065_DIR / "02_beta_gated_t2_l2pb_v2.py")

    m2_d = s4a.build_m2_seesaw_pit(px, cutoff)
    m3_d = s4a.build_m3_resid_pit(px, cutoff)
    b52 = exp_lib.build_exact_l52_base(df, px, cutoff) if False else None  # noqa: E701
    # Use precomputed m2_d/m3_d inside build_l51_base for speed
    base51 = core.build_l51_base(df, px, cutoff, m2_daily=m2_d, m3_mat=m3_d)
    br = base51["br"]
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    new_pb = np.where((dma20 >= -0.03) & (dma20 <= 0.08), 15.0, 0.0)
    sc_pre_l52 = np.where((br == "PB") & (base51["sc_pre_npol"] > -1e8), base51["sc_pre_npol"] - old_pb + new_pb, base51["sc_pre_npol"])
    sc_l52 = np.where((sc_pre_l52 >= 95.0) & base51["c6_mask"], -1e9, sc_pre_l52)
    sc_l52 = s4a._apply_npol_ge2(df, sc_l52, br)

    fine = df["fine_sub_buw"].fillna(0.5).to_numpy(np.float64)
    b2 = df["b2_bad"].fillna(0).to_numpy(np.float64)
    adj_f = np.where((br != "POL") & (br != "ROT") & (br != "NONE"), 10.0 * (fine - 0.5) * 2.0, 0.0)
    w4a_adj = np.where(b2 == 1, np.minimum(adj_f, 0.0), adj_f)
    t4 = df["t2_dual_t4"].fillna(50.0).to_numpy(np.float64)
    t4_sg = np.round(np.interp(t4, [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0]), 2)
    t4_pb = np.round(np.interp(t4, [15.0, 40.0, 60.0, 80.0], [-10.0, 2.0, 10.0, 16.0]), 2)
    t4_sgpb = np.where(br == "SG", t4_sg, np.where(br == "PB", t4_pb, 0.0))

    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    orig_top1, *_ = ref._pick_and_sort_pool(
        df, sc_l52, base51["hd"], None, None, -2.0, 4.5, 95.0,
        base51["tr"], base51["tie"], base51["veto"], i1_cut,
    )
    b52 = {**base51, "sc_pre_l52": sc_pre_l52, "sc_l52": sc_l52, "w4a_adj": w4a_adj, "t4_sgpb": t4_sgpb, "orig_top1": orig_top1, "i1_cut": i1_cut}

    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"], filters=[("trade_date", "<=", cutoff)],
    ).drop_duplicates("trade_date")
    amt_map = dict(zip(mr["trade_date"].astype(str).str[:10], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce")))
    elo_d, awh_d, _ = w04.load_pit_upstream(cutoff)
    ta_d = w04.build_track_a_features(df, elo_d, awh_d, amt_map)
    veto_d = (ta_d["mkt"] >= 13000.0) & (ta_d["miss_s"] >= 2.0)
    sc53 = exp_lib.apply_l52_variant(df, b52, veto_mask=veto_d, branch_target="NONPOL", mode="non_bumping")

    mm_pit = pd.read_parquet(
        DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "stock_ml_rank", "l1_id", "l2_id", "core_tier"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    mm_pit = mm_pit[(mm_pit["as_of_date"].astype(str).str[:10] <= cutoff) & (mm_pit["stock_ml_rank"] == 1)].drop_duplicates(["as_of_date", "code6"])
    mm_pit["asof_ns"] = pd.to_datetime(mm_pit["as_of_date"]).astype("int64")
    mm_pit = mm_pit.sort_values(["asof_ns", "code6"])
    dk = pd.DataFrame({"_i": np.arange(len(df), dtype=np.int32), "dt_ns": pd.to_datetime(df["date"]).astype("int64"), "code6": df["code6"].astype(str).str.zfill(6)}).sort_values(["dt_ns", "code6"])
    al = pd.merge_asof(dk, mm_pit[["asof_ns", "code6", "l1_id", "l2_id", "core_tier"]], left_on="dt_ns", right_on="asof_ns", by="code6", direction="backward").sort_values("_i").reset_index(drop=True)
    ct_arr = al["core_tier"].fillna("NONE").astype(str).to_numpy()
    is_t4 = ct_arr == "T4_边缘观察"
    sc_hyb = np.where((br == "POL") & (sc53 >= 95.0), np.maximum(sc53 + np.where(is_t4, -10.0, 0.0), 95.01), sc53)

    hp_full, hm_full = attach_semiannual_fund_hold(df, cutoff)

    # T2_L2PB_V2 inputs
    mm_82 = s2.align_82track_pit(df, cutoff)
    ds_str = df["date"].astype(str).str[:10].to_numpy()
    mkt_amt_t1 = np.array([amt_map.get(d, np.nan) for d in ds_str], dtype=np.float64)
    br_sig = s2.build_branch_signals(df, mm_82, mkt_amt_t1)
    awh_s = awh_d[["date", "code6", "is_financial"]].drop_duplicates(["date", "code6"]).copy()
    df_k = pd.DataFrame({"date": ds_str, "code6": df["code6"].astype(str).str.zfill(6)})
    is_fin = df_k.merge(awh_s, on=["date", "code6"], how="left")["is_financial"].fillna(0).to_numpy() == 1
    mkt_c = rd065.compute_causal_mkt_features(df, px, i1_cut)

    return {
        "b52": b52, "m3": m3_d, "ta_d": ta_d, "veto_d": veto_d,
        "sc52": sc_l52, "sc53": sc53, "sc53_pol_hyb": sc_hyb,
        "core_tier": ct_arr, "is_t4": is_t4, "l2_id": al["l2_id"].fillna("NONE").astype(str).to_numpy(),
        "hold_pct_float_full": hp_full, "hold_mv_full_yi": hm_full,
        "mm_82": mm_82, "br_sig": br_sig, "mkt_amt_t1": mkt_amt_t1, "is_fin": is_fin,
        "amt_map": amt_map, **mkt_c,
    }


def verify_truncation_2024(df_all: pd.DataFrame, bun_full: dict[str, Any]) -> dict[str, Any]:
    """Assert 2024-12-31 physical truncation zero-drift across L5.3, hold_pct_float, and T2_L2PB_V2."""
    m24 = df_all["date"].astype(str).str[:10].to_numpy() <= TRUNC_CUT
    df_tr = df_all.loc[m24].reset_index(drop=True)
    px_tr = ref._get_px(TRUNC_CUT)
    bun_tr = build_all_w1b_inputs(df_tr, px_tr, TRUNC_CUT)

    def _md(a: np.ndarray, b: np.ndarray) -> float:
        va = np.where(np.isfinite(a) & (a > -1e8), a, -999.0)
        vb = np.where(np.isfinite(b) & (b > -1e8), b, -999.0)
        return float(np.max(np.abs(va - vb)))

    checks = {
        "sc53_pol_hyb": _md(bun_full["sc53_pol_hyb"][m24], bun_tr["sc53_pol_hyb"]),
        "hold_pct_float_full": _md(bun_full["hold_pct_float_full"][m24], bun_tr["hold_pct_float_full"]),
        "sc_l2pb": _md(bun_full["br_sig"]["sc_l2pb"][m24], bun_tr["br_sig"]["sc_l2pb"]),
        "l2pb_elig_flips": float(np.sum(bun_full["br_sig"]["l2pb_elig"][m24] != bun_tr["br_sig"]["l2pb_elig"])),
        "ew_abv20_row": _md(bun_full["ew_abv20_row"][m24], bun_tr["ew_abv20_row"]),
        "miss_s": _md(bun_full["ta_d"]["miss_s"][m24], bun_tr["ta_d"]["miss_s"]),
    }
    max_d = max(checks.values())
    assert max_d == 0.0, f"TRUNCATION_2024 DRIFT: {checks}"
    print(f"[TRUNC_2024_PASS] max_diff={max_d:.1e} rows_2024={int(m24.sum())}", flush=True)
    return checks


def _trace_trade_custom(
    px: dict[str, Any], m: int, ent_t: int, i1: int, cfg: dict[str, Any], cb: float, cs: float,
    px_in_override: float | None = None,
) -> tuple[int, np.ndarray, float]:
    """Causal execution trace from T+1 open (`ao[ent_t, m]`) supporting custom exit trees."""
    ht, ao, ah, al, ac_ff = px["ht"], px["ao"], px["ah"], px["al"], px["ac_ff"]
    amt_m, is_zt, sell_o = px["amt_yi"], px["is_zt"], px["sellable_open"]
    px_in = float(ao[ent_t, m]) if px_in_override is None else float(px_in_override)
    hb = int(cfg.get("hb", 10))
    zt_ext = int(cfg.get("zt_ext", 3))
    use_harv = bool(cfg.get("use_harv", True))
    harv_age = int(cfg.get("harv_age", 4))
    harv_pk = float(cfg.get("harv_pk", 0.20))
    harv_dd = float(cfg.get("harv_dd", 0.09))
    use_ma5 = bool(cfg.get("use_ma5", True))
    ma5_mult = float(cfg.get("ma5_mult", 0.998))
    blowoff = str(cfg.get("blowoff", "none"))
    bo_pk = float(cfg.get("bo_pk", 0.08))
    bo_avm = float(cfg.get("bo_avm", 2.0))
    stop_loss = cfg.get("stop_loss", None)
    exit_at_close = bool(cfg.get("exit_at_close", False))

    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1, px_in
    for d in range(ent_t, i1 + 1):
        if pending and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        prev_ac_day = float(ac_ff[d - 1, m]) if (d >= 1 and np.isfinite(ac_ff[d - 1, m]) and ac_ff[d - 1, m] > 0) else last_ac
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + cb))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        age = d - ent_t + 1
        if d == i1 or (exit_at_close and age >= hb):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break
        if not pending:
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            zt_d = bool(is_zt[d, m])
            if stop_loss is not None and (not zt_d) and age >= 2 and cr <= float(stop_loss):
                pending = True
                continue
            if not (zt_d and age < hb + zt_ext):
                if age >= hb:
                    pending = True
                    continue
                if use_harv and (not zt_d) and age >= harv_age and pk >= harv_pk and cr < pk - harv_dd:
                    if not use_ma5:
                        pending = True
                        continue
                    win = ac_ff[max(0, d - 4) : d + 1, m]
                    fin = np.isfinite(win) & (win > 0)
                    m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                    if cur_ac < m5 * ma5_mult:
                        pending = True
                        continue
                if blowoff != "none" and (not zt_d) and age >= 2 and pk >= bo_pk and ht[d, m]:
                    op_d, hi_d, lo_d = float(ao[d, m]), float(ah[d, m]), float(al[d, m])
                    amt_w = amt_m[max(0, d - 19) : d + 1, m].astype(np.float64)
                    ma20_a = float(np.mean(amt_w[amt_w > 0])) if np.any(amt_w > 0) else 0.05
                    avm_d = float(amt_m[d, m]) / max(ma20_a, 0.05)
                    if avm_d >= bo_avm and np.isfinite(op_d) and op_d > 0 and hi_d > lo_d:
                        shad_r = (hi_d - max(op_d, cur_ac)) / max(hi_d - lo_d, 1e-6)
                        shad_pct = (hi_d - max(op_d, cur_ac)) / max(op_d, 1e-6)
                        ret1_d = cur_ac / max(prev_ac_day, 1e-6) - 1.0
                        is_sh = (shad_r >= 0.45) and (shad_pct >= 0.03)
                        is_yn = (cur_ac < op_d) and (ret1_d <= -0.025)
                        if (blowoff == "shad" and is_sh) or (blowoff == "yin" and is_yn) or (blowoff == "both" and (is_sh or is_yn)):
                            pending = True
    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def _direct_ex_topk_mult(rets: np.ndarray, k: int) -> float:
    """Direct ExTopK compounding multiplier without re-running slot allocation."""
    if len(rets) <= k:
        return 1.0
    return float(np.prod(np.sort(1.0 + rets)[:-k]))


def _direct_ew_ex_topk(tr_map: dict[int, tuple[int, np.ndarray, float, int]], i1_cut: int, k: int) -> np.ndarray:
    """Direct EW daily return vector after stripping top-k trades by net_r without re-running."""
    if len(tr_map) <= k:
        return np.zeros(i1_cut + 1, dtype=np.float64)
    drop_ets = {et for et, _ in sorted(tr_map.items(), key=lambda kv: kv[1][2], reverse=True)[:k]}
    day_r: list[list[float]] = [[] for _ in range(i1_cut + 1)]
    for et, (_, dr_t, _, _) in tr_map.items():
        if et in drop_ets:
            continue
        for si, rv in enumerate(dr_t):
            if et + si <= i1_cut:
                day_r[et + si].append(float(rv))
    return np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)


def _direct_kslot_ex_topk(
    slot_dr: np.ndarray, tdf: pd.DataFrame, i0: int, i1_cut: int, k: int,
) -> float:
    """Direct K-slot multiplier after zeroing top-k trades in slot_dr without re-running."""
    if tdf.empty or len(tdf) <= k:
        return 1.0
    sdr = slot_dr.copy()
    top_rows = tdf.sort_values("ret", ascending=False).head(k)
    for r in top_rows.itertuples(index=False):
        s_k = int(r.slot_k)
        t_lo = max(int(r.et) - i0, 0)
        t_hi = min(int(r.ex_t) - i0 + 1, sdr.shape[1])
        sdr[s_k, t_lo:t_hi] = 0.0
    return round(float(np.prod(1.0 + np.mean(sdr, axis=0))), 2)


def _eval_kslot_custom(
    px: dict[str, Any], pool_by_ent: dict[int, list[int]], sig_ti: np.ndarray, jj: np.ndarray,
    veto_mask: np.ndarray | None, exit_cfgs: list[dict[str, Any]] | dict[str, Any],
    i0: int, i1_cut: int, K: int, rt_bps: float,
    trace_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
    dates = px["dates"]
    cb, cs = calc_fee_rates(rt_bps)
    T_w = i1_cut - i0 + 1
    slot_dr = np.zeros((K, T_w), dtype=np.float64)
    slot_act = np.zeros((K, T_w), dtype=bool)
    busy_until = [-1] * K
    held_j = [-1] * K
    trades: list[dict[str, Any]] = []
    for t in range(i0, i1_cut):
        ds_t = str(dates[t])
        if ref.CUTOFF_924_LO <= ds_t <= ref.CUTOFF_924_HI:
            continue
        free_s = [k for k in range(K) if t > busy_until[k]]
        if not free_s or t not in pool_by_ent:
            continue
        cur_held = {held_j[k] for k in range(K) if busy_until[k] >= t and held_j[k] >= 0}
        chosen = -1
        for rid in pool_by_ent[t]:
            if veto_mask is not None and bool(veto_mask[rid]):
                continue
            if int(sig_ti[rid]) < i0:
                continue
            if int(jj[rid]) not in cur_held:
                chosen = int(rid)
                break
        if chosen < 0:
            continue
        ck = (t, chosen, float(rt_bps))
        if ck not in trace_cache:
            cfg = exit_cfgs(chosen) if callable(exit_cfgs) else (exit_cfgs[chosen] if isinstance(exit_cfgs, list) else exit_cfgs)
            trace_cache[ck] = _trace_trade_custom(px, int(jj[chosen]), t, i1_cut, cfg, cb, cs)
        ex_t, d_rets, net_r = trace_cache[ck]
        k0 = free_s[0]
        dur = min(len(d_rets), i1_cut - t + 1)
        slot_dr[k0, t - i0 : t - i0 + dur] = d_rets[:dur]
        slot_act[k0, t - i0 : t - i0 + dur] = True
        busy_until[k0] = int(ex_t)
        held_j[k0] = int(jj[chosen])
        trades.append({"et": t, "ex_t": int(ex_t), "slot_k": k0, "entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r), "rid": chosen})
    return np.mean(slot_dr, axis=0), np.any(slot_act, axis=0).astype(np.float64), pd.DataFrame(trades), slot_dr


def _win_stats(
    dates: np.ndarray, dr: np.ndarray, hf: np.ndarray, c300: np.ndarray, tdf: pd.DataFrame, lo: str, hi: str,
) -> dict[str, Any]:
    sm = ref._slice_metrics(dates, dr, hf, c300, tdf, lo, hi)
    if not tdf.empty:
        ed = tdf["entry_date"].astype(str)
        sub = tdf[(ed >= lo) & (ed <= hi) & ~((ed >= ref.CUTOFF_924_LO) & (ed <= ref.CUTOFF_924_HI))]
        rets = sub["ret"].to_numpy(np.float64) if len(sub) else np.array([], dtype=np.float64)
    else:
        rets = np.array([], dtype=np.float64)
    return {
        **sm,
        "mean_pct": round(float(np.mean(rets) * 100.0), 2) if len(rets) else 0.0,
        "med_pct": round(float(np.median(rets) * 100.0), 2) if len(rets) else 0.0,
        "ex3_mult": round(_direct_ex_topk_mult(rets, 3), 2),
        "ex5_mult": round(_direct_ex_topk_mult(rets, 5), 2),
        "ex3_mean_pct": round(float(np.sort(rets)[:-3].mean() * 100.0), 2) if len(rets) > 3 else 0.0,
        "ex5_mean_pct": round(float(np.sort(rets)[:-5].mean() * 100.0), 2) if len(rets) > 5 else 0.0,
    }


def eval_strategy_d15(
    table: str, spec: str, df: pd.DataFrame, px: dict[str, Any],
    sc: np.ndarray, hd: np.ndarray, tr: np.ndarray, tie: np.ndarray, veto: np.ndarray | None,
    exit_cfgs: list[dict[str, Any]] | dict[str, Any] | None = None,
    end_date: str = FULL_END, bps_list: tuple[float, ...] = (80.0, 120.0, 150.0, 200.0),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Full D15 evaluation across EW, 2Slot, Act_1S and 80/120/150/200 bps with direct ExTop3/ExTop5."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    d_sub, c_sub = dates[: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    top1, pool, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)
    if exit_cfgs is None:
        exit_cfgs = lambda r, hv=hd_v: {"hb": int(hv[r])}

    row: dict[str, Any] = {"Table": table, "Spec": spec, "nSigDays": len(top1)}
    art: dict[str, Any] = {"top1": top1, "pool": pool, "trades_by_bps": {}}
    tcache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] = {}

    for bps in bps_list:
        bi = int(bps)
        cb, cs = calc_fee_rates(bps)
        day_r: list[list[float]] = [[] for _ in range(i1_cut + 1)]
        tr_map: dict[int, tuple[int, np.ndarray, float, int]] = {}
        ew_recs: list[dict[str, Any]] = []
        for et, r0 in sorted(top1.items()):
            if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
                continue
            cfg = exit_cfgs(r0) if callable(exit_cfgs) else (exit_cfgs[r0] if isinstance(exit_cfgs, list) else exit_cfgs)
            ex_t, dr_t, net_r = _trace_trade_custom(px, int(jj[r0]), et, i1_cut, cfg, cb, cs)
            tcache[(et, r0, float(bps))] = (ex_t, dr_t, net_r)
            tr_map[et] = (ex_t, dr_t, net_r, int(sig_ti[r0]))
            for si, rv in enumerate(dr_t):
                if et + si <= i1_cut:
                    day_r[et + si].append(float(rv))
            ew_recs.append({"et": et, "rid": r0, "m": int(jj[r0]), "sig_date": str(dates[int(sig_ti[r0])]), "entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r), "code6": str(df["code6"].iat[r0]), "name": str(df["name"].iat[r0])})

        p_ew = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
        hf_ew = np.array([1.0 if x else 0.0 for x in day_r], dtype=np.float64)
        tdf_ew = pd.DataFrame(ew_recs)
        dr_2s, hf_2s, tdf_2s, sdr_2s = _eval_kslot_custom(px, pool, sig_ti, jj, veto, exit_cfgs, i0_full, i1_cut, 2, bps, tcache)
        dr_1s, hf_1s, tdf_1s, _ = _eval_kslot_custom(px, pool, sig_ti, jj, veto, exit_cfgs, i0_full, i1_cut, 1, bps, tcache)
        p_ew_ex3 = _direct_ew_ex_topk(tr_map, i1_cut, 3)
        p_ew_ex5 = _direct_ew_ex_topk(tr_map, i1_cut, 5)
        ew_ex3_fu = ref._slice_metrics(d_sub, p_ew_ex3, hf_ew, c_sub, pd.DataFrame(), IS_LO, FULL_END)["mult"]
        ew_ex5_fu = ref._slice_metrics(d_sub, p_ew_ex5, hf_ew, c_sub, pd.DataFrame(), IS_LO, FULL_END)["mult"]
        s2_ex3_fu = _direct_kslot_ex_topk(sdr_2s, tdf_2s, i0_full, i1_cut, 3)
        s2_ex5_fu = _direct_kslot_ex_topk(sdr_2s, tdf_2s, i0_full, i1_cut, 5)
        if bi == 80:
            art["p80_ew"] = p_ew
            art["tr80_ew"] = tr_map
            art["tdf80_ew"] = tdf_ew
            art["dr80_1s"] = dr_1s
            art["tdf80_1s"] = tdf_1s
            row["FULL_EW80_Ex3_daily"] = ew_ex3_fu
            row["FULL_EW80_Ex5_daily"] = ew_ex5_fu

        for w_nm, w_lo, w_hi in WINDOWS:
            m_ew = _win_stats(d_sub, p_ew, hf_ew, c_sub, tdf_ew, w_lo, w_hi)
            m_2s = _win_stats(d_sub, dr_2s, hf_2s, c_sub, tdf_2s, w_lo, w_hi)
            m_1s = _win_stats(d_sub, dr_1s, hf_1s, c_sub, tdf_1s, w_lo, w_hi)
            if w_nm == "FULL":
                m_ew["ex3_mult"], m_ew["ex5_mult"] = ew_ex3_fu, ew_ex5_fu
                m_2s["ex3_mult"], m_2s["ex5_mult"] = s2_ex3_fu, s2_ex5_fu
            for tag, md in [("EW", m_ew), ("2S", m_2s), ("1S", m_1s)]:
                row[f"{w_nm}_{tag}{bi}"] = md["mult"]
                row[f"{w_nm}_{tag}{bi}_Ex300"] = md["ex300_pct"]
                if bi in (80, 120) or w_nm == "FULL":
                    row[f"{w_nm}_{tag}{bi}_n"] = md["n"]
                    row[f"{w_nm}_{tag}{bi}_WR"] = md["wr_pct"]
                    row[f"{w_nm}_{tag}{bi}_Mean"] = md["mean_pct"]
                    row[f"{w_nm}_{tag}{bi}_Ex3"] = md["ex3_mult"]
                    row[f"{w_nm}_{tag}{bi}_Ex5"] = md["ex5_mult"]
                    row[f"{w_nm}_{tag}{bi}_MDD"] = md["mdd_pct"]
                    if w_nm == "FULL":
                        row[f"{w_nm}_{tag}{bi}_Med"] = md["med_pct"]
                        row[f"{w_nm}_{tag}{bi}_PLR"] = md["pnl_ratio"]
                        row[f"{w_nm}_{tag}{bi}_Ex3Mean"] = md["ex3_mean_pct"]
                        row[f"{w_nm}_{tag}{bi}_Ex5Mean"] = md["ex5_mean_pct"]
    return row, art


def build_exit_tree_specs(default_hb: int = 10) -> list[tuple[str, dict[str, Any]]]:
    """Unified exit tree variations for fixed-buy paired delta-r testing."""
    return [
        (f"E0_BASE_{default_hb}D", {"hb": default_hb, "zt_ext": 3, "use_harv": True}),
        ("E_HB8_E0", {"hb": 8, "zt_ext": 3, "use_harv": True}),
        ("E_HB10_E0", {"hb": 10, "zt_ext": 3, "use_harv": True}),
        ("E_HB12_E0", {"hb": 12, "zt_ext": 3, "use_harv": True}),
        ("E_HB15_E0", {"hb": 15, "zt_ext": 3, "use_harv": True}),
        ("E_HB20_E0", {"hb": 20, "zt_ext": 3, "use_harv": True}),
        ("E_HB25_E0", {"hb": 25, "zt_ext": 3, "use_harv": True}),
        ("E_TIME10_NOZT", {"hb": 10, "zt_ext": 0, "use_harv": False}),
        ("E_TIME15_ZT3", {"hb": 15, "zt_ext": 3, "use_harv": False}),
        ("E_TIME20_ZT3", {"hb": 20, "zt_ext": 3, "use_harv": False}),
        ("E_HB10_ZT0", {"hb": 10, "zt_ext": 0, "use_harv": True}),
        ("E_HB10_ZT5", {"hb": 10, "zt_ext": 5, "use_harv": True}),
        ("E_HB10_ZT_UNLIM", {"hb": 10, "zt_ext": 99, "use_harv": True}),
        ("E_HB15_ZT5", {"hb": 15, "zt_ext": 5, "use_harv": True}),
        ("E_BO_SHAD_10D", {"hb": 10, "zt_ext": 3, "use_harv": True, "blowoff": "shad", "bo_pk": 0.08, "bo_avm": 2.0}),
        ("E_BO_YIN_10D", {"hb": 10, "zt_ext": 3, "use_harv": True, "blowoff": "yin", "bo_pk": 0.08, "bo_avm": 2.0}),
        ("E_BO_BOTH_10D", {"hb": 10, "zt_ext": 3, "use_harv": True, "blowoff": "both", "bo_pk": 0.10, "bo_avm": 2.0}),
        ("E_BO_BOTH_15D", {"hb": 15, "zt_ext": 3, "use_harv": True, "blowoff": "both", "bo_pk": 0.10, "bo_avm": 2.0}),
        ("E_TRAIL_12_6_MA5", {"hb": 10, "zt_ext": 3, "use_harv": True, "harv_age": 3, "harv_pk": 0.12, "harv_dd": 0.06, "use_ma5": True}),
        ("E_TRAIL_15_8_MA5", {"hb": 10, "zt_ext": 3, "use_harv": True, "harv_age": 3, "harv_pk": 0.15, "harv_dd": 0.08, "use_ma5": True}),
        ("E_TRAIL_15_8_NOMA5", {"hb": 10, "zt_ext": 3, "use_harv": True, "harv_age": 3, "harv_pk": 0.15, "harv_dd": 0.08, "use_ma5": False}),
        ("E_TRAIL_20_9_NOMA5", {"hb": 10, "zt_ext": 3, "use_harv": True, "harv_age": 4, "harv_pk": 0.20, "harv_dd": 0.09, "use_ma5": False}),
        ("E_HB15_TRAIL_15_8", {"hb": 15, "zt_ext": 3, "use_harv": True, "harv_age": 3, "harv_pk": 0.15, "harv_dd": 0.08, "use_ma5": True}),
        ("E_STOP_M7_CTRL", {"hb": 10, "zt_ext": 3, "use_harv": True, "stop_loss": -0.07}),
    ]


def eval_paired_exit_mirror(
    table: str, df: pd.DataFrame, px: dict[str, Any],
    sc: np.ndarray, hd: np.ndarray, tr: np.ndarray, tie: np.ndarray, veto: np.ndarray | None,
    target_mask: np.ndarray | None, exit_specs: list[tuple[str, dict[str, Any]]],
    end_date: str = FULL_END,
) -> list[dict[str, Any]]:
    """Lock exact buy orders and compute trade-by-trade paired delta-r vs E0 baseline."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    top1, pool, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)
    base_name, base_cfg = exit_specs[0]
    cb80, cs80 = calc_fee_rates(80.0)
    cb120, cs120 = calc_fee_rates(120.0)

    ets = [et for et in sorted(top1) if not (ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI)]
    sig_ds = np.array([str(dates[int(sig_ti[top1[et]])]) for et in ets], dtype=object)

    def _cfg_for_row(r0: int, cfg_t: dict[str, Any]) -> dict[str, Any]:
        if target_mask is None or bool(target_mask[r0]):
            return cfg_t
        return {"hb": int(hd_v[r0]), "zt_ext": 3, "use_harv": True}

    base_r80 = np.array([_trace_trade_custom(px, int(jj[top1[et]]), et, i1_cut, _cfg_for_row(top1[et], base_cfg), cb80, cs80)[2] for et in ets], dtype=np.float64)
    base_r120 = np.array([_trace_trade_custom(px, int(jj[top1[et]]), et, i1_cut, _cfg_for_row(top1[et], base_cfg), cb120, cs120)[2] for et in ets], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for ex_nm, ex_cfg in exit_specs:
        exit_cfgs = lambda r, c=ex_cfg: _cfg_for_row(r, c)
        d15_r, _ = eval_strategy_d15(table, ex_nm, df, px, sc, hd, tr, tie, veto, exit_cfgs=exit_cfgs, end_date=end_date, bps_list=(80.0, 120.0))
        new_r80 = np.array([_trace_trade_custom(px, int(jj[top1[et]]), et, i1_cut, exit_cfgs(top1[et]), cb80, cs80)[2] for et in ets], dtype=np.float64)
        new_r120 = np.array([_trace_trade_custom(px, int(jj[top1[et]]), et, i1_cut, exit_cfgs(top1[et]), cb120, cs120)[2] for et in ets], dtype=np.float64)
        d80 = (new_r80 - base_r80) * 100.0
        d120 = (new_r120 - base_r120) * 100.0
        chg = np.abs(d80) > 1e-6
        m_is = sig_ds <= IS_HI
        m_vl = (sig_ds >= VAL_LO) & (sig_ds <= VAL_HI)
        m_dv = sig_ds <= DEV_CUT
        m_26 = sig_ds >= OOS26_LO

        def _dmean(arr: np.ndarray, msk: np.ndarray) -> float:
            return round(float(arr[msk].mean()), 3) if msk.any() else 0.0

        def _exmax1(arr: np.ndarray, msk: np.ndarray) -> float:
            sub = arr[msk]
            return round(float(np.sort(sub)[:-1].mean()), 3) if len(sub) > 1 else 0.0

        rows.append({
            **d15_r,
            "nChanged": int(chg.sum()),
            "ChgWinPct": round(float((d80[chg] > 0).mean() * 100.0), 1) if chg.any() else 0.0,
            "dIS_80pp": _dmean(d80, m_is),
            "dVAL_80pp": _dmean(d80, m_vl),
            "dDEV25_80pp": _dmean(d80, m_dv),
            "dDEV25_ExMax1_80pp": _exmax1(d80, m_dv),
            "dOOS26_80pp": _dmean(d80, m_26),
            "dFULL_80pp": _dmean(d80, np.ones(len(d80), dtype=bool)),
            "dFULL_ExMax1_80pp": _exmax1(d80, np.ones(len(d80), dtype=bool)),
            "dFULL_120pp": _dmean(d120, np.ones(len(d120), dtype=bool)),
        })
    return rows


def _slice_trade_table(tdf: pd.DataFrame, col: str, bins: list[tuple[str, Any, Any]], table: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if tdf.empty:
        return rows
    for lbl, lo, hi in bins:
        if isinstance(lo, set):
            sub = tdf[tdf[col].isin(lo)]
        else:
            v = pd.to_numeric(tdf[col], errors="coerce")
            sub = tdf[(v >= lo) & (v < hi)]
        rets = sub["ret"].to_numpy(np.float64) * 100.0
        n = len(rets)
        dev_r = sub[sub["sig_date"] <= DEV_CUT]["ret"].to_numpy(np.float64) * 100.0
        o26_r = sub[sub["sig_date"] >= OOS26_LO]["ret"].to_numpy(np.float64) * 100.0
        rows.append({
            "Table": table, "Spec": lbl, "nTrades": n,
            "WR_80": round(float((rets > 0).mean() * 100.0), 1) if n else 0.0,
            "Mean_80": round(float(rets.mean()), 2) if n else 0.0,
            "Med_80": round(float(np.median(rets)), 2) if n else 0.0,
            "Ex3_Mean_80": round(float(np.sort(rets)[:-3].mean()), 2) if n > 3 else 0.0,
            "DEV25_n": int(len(dev_r)),
            "DEV25_WR": round(float((dev_r > 0).mean() * 100.0), 1) if len(dev_r) else 0.0,
            "DEV25_Mean": round(float(dev_r.mean()), 2) if len(dev_r) else 0.0,
            "OOS26_n": int(len(o26_r)),
            "OOS26_WR": round(float((o26_r > 0).mean() * 100.0), 1) if len(o26_r) else 0.0,
            "OOS26_Mean": round(float(o26_r.mean()), 2) if len(o26_r) else 0.0,
        })
    return rows


def _attach_trade_attrs(tdf: pd.DataFrame, df: pd.DataFrame, bun: dict[str, Any]) -> pd.DataFrame:
    if tdf.empty:
        return tdf
    rids = tdf["rid"].to_numpy(np.int32)
    out = tdf.copy()
    out["year"] = out["sig_date"].str[:4]
    out["mkt_yi"] = bun["mkt_amt_t1"][rids]
    out["hold_pct_float"] = bun["hold_pct_float_full"][rids]
    out["gap_pct"] = df["t1_open_gap_pct"].to_numpy(np.float64)[rids]
    out["real_turn"] = df["real_turn"].to_numpy(np.float64)[rids]
    out["avm20"] = bun["b52"]["avm20"][rids]
    out["prev_avm20"] = bun["b52"]["prev_avm20"][rids]
    out["miss_s"] = bun["ta_d"]["miss_s"][rids]
    out["core_tier"] = bun["core_tier"][rids]
    out["is_20cm"] = df["is_20cm"].to_numpy(np.int32)[rids]
    out["dist_ma20"] = df["dist_ma20"].to_numpy(np.float64)[rids]
    out["hn_clean"] = df["hn_clean"].to_numpy(np.float64)[rids]
    return out


def run_sg_audit(df: pd.DataFrame, px: dict[str, Any], bun: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Module A: L5.3 SG slices, within-branch LOO ablation, entry cleaning, paired exit tree."""
    b52 = bun["b52"]
    br = b52["br"]
    sc53 = bun["sc53_pol_hyb"]
    hd, tr, tie, veto = b52["hd"], b52["tr"], b52["tie"], b52["veto"]
    is_sg = br == "SG"
    sc_sg = np.where(is_sg, sc53, -1e9)

    rows: list[dict[str, Any]] = []
    # 1. Baselines: L5.3 full & SG standalone
    r_l53, art_l53 = eval_strategy_d15("BASELINE", "L53_FULL", df, px, sc53, hd, tr, tie, veto)
    r_sg, art_sg = eval_strategy_d15("SG_CORE", "SG_STANDALONE", df, px, sc_sg, hd, tr, tie, veto)
    rows.extend([r_l53, r_sg])

    # 2. Diagnostic slices on SG standalone Top-1 trades
    tdf_sg = _attach_trade_attrs(art_sg["tdf80_ew"], df, bun)
    rows.extend(_slice_trade_table(tdf_sg, "year", [(f"YR_{y}", {y}, None) for y in ["2021", "2022", "2023", "2024", "2025", "2026"]], "SG_SLICE_YEAR"))
    rows.extend(_slice_trade_table(tdf_sg, "mkt_yi", [("TO_LT13T", 0, 13000), ("TO_13_17T", 13000, 17000), ("TO_17_20T", 17000, 20000), ("TO_GE20T", 20000, 1e12)], "SG_SLICE_TURNOVER"))
    rows.extend(_slice_trade_table(tdf_sg, "hold_pct_float", [("HPF_LT5", -1, 5.0), ("HPF_5_15", 5.0, 15.0), ("HPF_GE15", 15.0, 999.0)], "SG_SLICE_HPF"))
    rows.extend(_slice_trade_table(tdf_sg, "gap_pct", [("GAP_NEG", -2.01, 0.0), ("GAP_0_2", 0.0, 2.0), ("GAP_2_45", 2.0, 4.51)], "SG_SLICE_GAP"))
    rows.extend(_slice_trade_table(tdf_sg, "real_turn", [("TURN_LT10", 0, 10.0), ("TURN_10_16", 10.0, 16.0), ("TURN_GE16", 16.0, 100.0)], "SG_SLICE_RTURN"))
    rows.extend(_slice_trade_table(tdf_sg, "miss_s", [("ELO_MISS0", 0, 0.5), ("ELO_MISS1", 0.5, 1.5), ("ELO_MISS_GE2", 1.5, 99)], "SG_SLICE_ELO"))
    rows.extend(_slice_trade_table(tdf_sg, "core_tier", [("TIER_T1", {"T1_双硬核核心"}, None), ("TIER_T2", {"T2_中军与新切活票"}, None), ("TIER_T34N", {"T3_弱共振慢票", "T4_边缘观察", "NONE"}, None)], "SG_SLICE_TIER"))
    return rows, {"art_l53": art_l53, "art_sg": art_sg}


def run_sg_loo_and_cleaning(df: pd.DataFrame, px: dict[str, Any], bun: dict[str, Any]) -> list[dict[str, Any]]:
    """SG within-branch LOO ablation, entry cleaning (DEV25->OOS26), and paired exit tree."""
    b52 = bun["b52"]
    br, hd, tr, tie, veto = b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"]
    sc53, sc52 = bun["sc53_pol_hyb"], bun["sc52"]
    is_sg = br == "SG"
    sc_sg = np.where(is_sg, sc53, -1e9)
    rows: list[dict[str, Any]] = []

    dates = df["date"].astype(str).to_numpy()
    z_win = dates >= "2025-05-15"
    b_gap = df["brok_gap"].to_numpy(np.float64)
    b_orgs = df["brok_orgs_90d"].to_numpy(np.float64)
    pm_nh = df["pm_nh"].to_numpy(np.float64)
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    z_c30 = df["zsxq_cnt30"].to_numpy(np.float64)
    is20 = df["is_20cm"].to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].to_numpy(np.float64)
    lasa5 = df["lhb_lasa_5d"].to_numpy(np.float64)
    inst1 = df["lhb_inst_1d"].to_numpy(np.float64)
    inst10 = df["lhb_inst_10d"].to_numpy(np.float64)
    demine = (
        s4a._pwl(lasa, [0, 7, 14, 24, 40], [0, 0, -5, -15, -26])
        + s4a._pwl(lasa5, [0, 12, 22, 35], [0, 0, -3, -8])
        + df["climax_mine"].to_numpy(np.float64) * -9.0
        + df["t2_any_brk"].to_numpy(np.float64) * -3.5
        + s4a._pwl(df["pol_crack_5d"].to_numpy(np.float64), [0, 1, 3], [0, -3, -7])
    )
    inst_b = s4a._pwl(inst1, [0, 0.02, 0.06, 0.12], [0, 4, 9, 14]) + s4a._pwl(inst10, [0, 0.05, 0.15, 0.30], [0, 3, 6, 9])
    pm_bon = np.where(pm_nh >= 2.0, 4.0, np.where(pm_nh >= 1.0, 2.5, 0.0))
    cr_pen = np.clip((fc_full - 350.0) / 200.0, 0.0, 1.0) * (pm_nh == 0.0)

    # Restore non-bumping veto mask on SG for clean LOO
    sg_l53_veto = is_sg & (sc52 >= 95.0) & (sc53 < -1e8)
    sc_sg_pre_c6 = np.where(is_sg & (b52["sc_pre_l52"] > -1e8) & (~sg_l53_veto), b52["sc_pre_l52"], -1e9)
    loo_specs = [
        ("SG_LOO_NO_VOL1D", np.where(is_sg & b52["c6_mask"] & (~sg_l53_veto), b52["sc_pre_l52"], sc_sg)),
        ("SG_LOO_NO_L53_MISS2", np.where(is_sg, sc52, -1e9)),
        ("SG_LOO_NO_W4A", np.where(is_sg & (sc_sg > -1e8), sc_sg - b52["w4a_adj"], -1e9)),
        ("SG_LOO_NO_T4_SGPB", np.where(is_sg & (sc_sg > -1e8), sc_sg - b52["t4_sgpb"], -1e9)),
        ("SG_LOO_NO_BROK_WARM", np.where(is_sg & (sc_sg > -1e8), sc_sg - np.where((b_gap <= 30.0) | (b_orgs >= 2.0), 3.0, 0.0), -1e9)),
        ("SG_LOO_NO_PM_BON", np.where(is_sg & (sc_sg > -1e8), sc_sg - pm_bon, -1e9)),
        ("SG_LOO_NO_CROWD350", np.where((sc_sg_pre_c6 > -1e8) & (~b52["c6_mask"]), sc_sg_pre_c6 + 3.5 * cr_pen, -1e9)),
        ("SG_LOO_NO_ZSXQ_HOT25", np.where(is_sg & (sc_sg > -1e8), sc_sg - np.where(z_win & (z_c30 > 25.0), 2.0, 0.0), -1e9)),
        ("SG_LOO_NO_IS20_15", np.where(is_sg & (sc_sg > -1e8), sc_sg - is20 * 15.0, -1e9)),
        ("SG_LOO_NO_DEMINE", np.where((sc_sg_pre_c6 > -1e8) & (~b52["c6_mask"]), sc_sg_pre_c6 - demine, -1e9)),
        ("SG_LOO_NO_INST_BON", np.where(is_sg & (sc_sg > -1e8), sc_sg - inst_b * 0.6, -1e9)),
    ]
    for nm, sc_v in loo_specs:
        r_sa, _ = eval_strategy_d15("SG_LOO_STANDALONE", nm, df, px, sc_v, hd, tr, tie, veto)
        rows.append(r_sa)
        sc_full_v = np.where(is_sg, sc_v, sc53)
        r_fl, _ = eval_strategy_d15("SG_LOO_IN_L53", f"L53_{nm}", df, px, sc_full_v, hd, tr, tie, veto)
        rows.append(r_fl)

    # Entry cleaning candidates on SG (DEV25 calibrated -> OOS26 check)
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    rt = df["real_turn"].to_numpy(np.float64)
    avm = bun["b52"]["avm20"]
    up_sh = df["upper_shadow"].fillna(0.0).to_numpy(np.float64)
    climax = df["climax_mine"].fillna(0.0).to_numpy(np.float64)
    hpf = bun["hold_pct_float_full"]
    ta = bun["ta_d"]
    ct = bun["core_tier"]

    clean_specs = [
        ("SG_CLN_GAP_LE35", is_sg & (gap <= 3.5), 0.0),
        ("SG_CLN_GAP_LE30", is_sg & (gap <= 3.0), 0.0),
        ("SG_CLN_RTURN_LE18", is_sg & (rt <= 18.0), 0.0),
        ("SG_CLN_AVM_LE22", is_sg & (avm <= 2.2), 0.0),
        ("SG_CLN_NO_SHAD_CLX", is_sg & (climax == 0) & (up_sh <= 0.45), 0.0),
        ("SG_CLN_HPF_LT15", is_sg & (hpf < 15.0), 0.0),
        ("SG_CLN_HPF_GE5", is_sg & (hpf >= 5.0), 0.0),
        ("SG_CLN_ELO_T12", is_sg & np.isin(ct, ["T1_双硬核核心", "T2_中军与新切活票"]), 0.0),
        ("SG_CLN_NO_T4NONE", is_sg & (~np.isin(ct, ["T4_边缘观察", "NONE"])), 0.0),
        ("SG_CLN_ELO_ACT", is_sg & (ta["miss_s"] < 2.0) & (~ta["defect"]) & (ta["lead_c"] >= 1.0), 0.0),
        ("SG_RR_ELO_W4", is_sg, 4.0 * ta["u_elo"]),
        ("SG_RR_HPF_YOUZI", is_sg, np.where(hpf < 10.0, 2.5, -2.5)),
    ]
    for nm, keep_m, d_sc in clean_specs:
        d_arr = d_sc if isinstance(d_sc, np.ndarray) else np.zeros(len(df), dtype=np.float64)
        sc_c = np.where(keep_m & (sc_sg >= 95.0), np.maximum(sc_sg + d_arr, 95.01), -1e9)
        r_sa, _ = eval_strategy_d15("SG_CLEAN_STANDALONE", nm, df, px, sc_c, hd, tr, tie, veto)
        rows.append(r_sa)
        sc_fl = np.where(is_sg, sc_c, sc53)
        r_fl, _ = eval_strategy_d15("SG_CLEAN_IN_L53", f"L53_{nm}", df, px, sc_fl, hd, tr, tie, veto)
        rows.append(r_fl)

    # Fixed-buy paired exit tree on SG standalone AND on SG inside L5.3
    ex_specs = build_exit_tree_specs(default_hb=10)
    rows.extend(eval_paired_exit_mirror("SG_EXIT_PAIRED_SA", df, px, sc_sg, hd, tr, tie, veto, None, ex_specs))
    rows.extend(eval_paired_exit_mirror("SG_EXIT_PAIRED_L53", df, px, sc53, hd, tr, tie, veto, is_sg, ex_specs))
    return rows


def run_5m_union_audit(df: pd.DataFrame, px: dict[str, Any], bun: dict[str, Any]) -> list[dict[str, Any]]:
    """5m union (all_strategies_5m_complete_pit | wave2_astock2_5m_pit) audit strictly on has_5m subsets."""
    cols5 = ["c6", "date", "open", "high", "low", "close", "volume", "amount", "hhmm_int"]
    p1 = pd.read_parquet(DATA_DIR / "wave2_astock2_5m_pit.parquet", columns=cols5)
    p2 = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet", columns=cols5)
    u5 = pd.concat([p1, p2], ignore_index=True)
    del p1, p2
    u5["date"] = u5["date"].astype(str).str[:10]
    u5["c6"] = u5["c6"].astype(str).str.zfill(6)
    u5 = u5[u5["date"] <= FULL_END].drop_duplicates(["date", "c6", "hhmm_int"], keep="first")

    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, FULL_END, side="right")) - 1
    b52 = bun["b52"]
    sc53, br, hd, tr, tie, veto = bun["sc53_pol_hyb"], b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"]
    cb80, cs80 = calc_fee_rates(80.0)

    # Collect target dates/codes for SG and PB Top-1 trades
    need_keys: set[tuple[str, str]] = set()
    branch_trades: dict[str, list[dict[str, Any]]] = {}
    for b_nm in ("SG", "PB"):
        sc_b = np.where(br == b_nm, sc53, -1e9)
        top1, _, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(df, sc_b, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)
        tlist = []
        for et, r0 in sorted(top1.items()):
            if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
                continue
            c6 = str(df["code6"].iat[r0]).zfill(6)
            m = int(jj[r0])
            ex_t, _, net80 = _trace_trade_custom(px, m, et, i1_cut, {"hb": int(hd_v[r0])}, cb80, cs80)
            tlist.append({"et": et, "ex_t": ex_t, "r0": r0, "m": m, "c6": c6, "sig_date": str(dates[int(sig_ti[r0])]), "ent_date": str(dates[et]), "ex_date": str(dates[min(ex_t, i1_cut)]), "ret80": net80, "hb": int(hd_v[r0])})
            for d in range(et, min(ex_t + 1, i1_cut + 1)):
                need_keys.add((str(dates[d]), c6))
        branch_trades[b_nm] = tlist

    pair_mask = [k in need_keys for k in zip(u5["date"].tolist(), u5["c6"].tolist())]
    u_sub = u5.loc[pair_mask].sort_values(["date", "c6", "hhmm_int"], kind="mergesort").reset_index(drop=True)
    del u5

    bars_dict: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for (dk, ck), grp in u_sub.groupby(["date", "c6"], sort=False):
        if len(grp) != 48:
            continue
        am = grp["amount"].to_numpy(np.float64)
        vl = grp["volume"].to_numpy(np.float64)
        cl = grp["close"].to_numpy(np.float64)
        ca, cv = np.cumsum(am), np.cumsum(vl)
        bars_dict[(dk, ck)] = {
            "open": grp["open"].to_numpy(np.float64), "high": grp["high"].to_numpy(np.float64),
            "low": grp["low"].to_numpy(np.float64), "close": cl, "vwap": np.where(cv > 0, ca / np.maximum(cv, 1.0), cl),
        }

    # Pre-close from stock_flow_chip_pit for entry-day limit checks
    sf = pd.read_parquet(DATA_DIR / "feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "pre_close"], filters=[("date", "<=", FULL_END)])
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["c6"] = sf["code6"].astype(str).str.zfill(6)
    sf_m = [k in need_keys for k in zip(sf["date"].tolist(), sf["c6"].tolist())]
    pc_map = dict(zip(zip(sf.loc[sf_m, "date"], sf.loc[sf_m, "c6"]), sf.loc[sf_m, "pre_close"].astype(np.float64)))

    rows: list[dict[str, Any]] = []
    for b_nm, tlist in branch_trades.items():
        n_tot = len(tlist)
        ent_cov = sum(1 for t in tlist if (t["ent_date"], t["c6"]) in bars_dict)
        t2_cov = sum(1 for t in tlist if (str(dates[min(t["et"] + 1, i1_cut)]), t["c6"]) in bars_dict)
        ex_cov = sum(1 for t in tlist if (t["ex_date"], t["c6"]) in bars_dict)
        full_cov = sum(1 for t in tlist if all((str(dates[d]), t["c6"]) in bars_dict for d in range(t["et"], t["ex_t"] + 1)))
        rows.append({"Table": "5M_COVERAGE", "Spec": f"{b_nm}_TOP1_COV", "nTrades": n_tot, "EntDay_5m": ent_cov, "T2_5m": t2_cov, "ExitDay_5m": ex_cov, "FullHold_5m": full_cov})

        # Same-cohort T+1 5m entry timing & T+1 weak bailout on has_5m(ent_date) == True
        sub_t = [t for t in tlist if (t["ent_date"], t["c6"]) in bars_dict and (t["ent_date"], t["c6"]) in pc_map]
        if not sub_t:
            continue
        for mode in ("BASE_0925", "5M_0940", "5M_0935_RED2GRN_FB", "5M_1450", "5M_T1_WEAK_BAIL_T2O"):
            dr_list, chg_list = [], []
            for t in sub_t:
                bar = bars_dict[(t["ent_date"], t["c6"])]
                ao_ent = float(px["ao"][t["et"], t["m"]])
                qr = ao_ent / max(float(bar["open"][0]), 1e-6)
                pc_raw = float(pc_map[(t["ent_date"], t["c6"])])
                lim_r = 1.20 if int(df["is_20cm"].iat[t["r0"]]) == 1 else 1.10
                lim_px = float(np.floor(pc_raw * lim_r * 100.0 + 0.5 + 1e-9) / 100.0)
                px_in, filled = ao_ent, True
                cfg_use = {"hb": t["hb"]}
                if mode == "5M_0940":
                    op_n, lo_n = float(bar["open"][2]), float(bar["low"][2])
                    if op_n >= lim_px - 0.01 and lo_n >= lim_px - 0.01:
                        filled = False
                    else:
                        px_in = op_n * qr
                elif mode == "5M_0935_RED2GRN_FB":
                    ok0 = (bar["close"][0] >= bar["open"][0]) and (bar["close"][0] > pc_raw)
                    bi = 1 if ok0 else 45
                    op_n, lo_n = float(bar["open"][bi]), float(bar["low"][bi])
                    if op_n >= lim_px - 0.01 and lo_n >= lim_px - 0.01:
                        filled = False
                    else:
                        px_in = op_n * qr
                elif mode == "5M_1450":
                    op_n, lo_n = float(bar["open"][45]), float(bar["low"][45])
                    if op_n >= lim_px - 0.01 and lo_n >= lim_px - 0.01:
                        filled = False
                    else:
                        px_in = op_n * qr
                elif mode == "5M_T1_WEAK_BAIL_T2O":
                    cl44, vw44, op0 = float(bar["close"][44]), float(bar["vwap"][44]), float(bar["open"][0])
                    if (cl44 < vw44) and (cl44 < op0) and (cl44 / pc_raw - 1.0 < -0.02):
                        cfg_use = {"hb": 1, "zt_ext": 0, "use_harv": False}

                _, _, net_base = _trace_trade_custom(px, t["m"], t["et"], i1_cut, {"hb": t["hb"]}, cb80, cs80)
                if not filled:
                    net_new = 0.0
                else:
                    _, _, net_new = _trace_trade_custom(px, t["m"], t["et"], i1_cut, cfg_use, cb80, cs80, px_in_override=px_in)
                d_pp = (net_new - net_base) * 100.0
                dr_list.append(net_new * 100.0)
                chg_list.append(d_pp)
            da = np.asarray(chg_list, dtype=np.float64)
            ra = np.asarray(dr_list, dtype=np.float64)
            chg_m = np.abs(da) > 1e-6
            rows.append({
                "Table": "5M_SAME_COHORT", "Spec": f"{b_nm}_{mode}", "nTrades": len(sub_t),
                "nChanged": int(chg_m.sum()),
                "WR_80": round(float((ra > 0).mean() * 100.0), 1),
                "Mean_80": round(float(ra.mean()), 2),
                "dFULL_80pp": round(float(da.mean()), 3),
                "ChgWinPct": round(float((da[chg_m] > 0).mean() * 100.0), 1) if chg_m.any() else 0.0,
            })
    return rows


def _compute_custom_pb_raw(
    df: pd.DataFrame, dma20_lo: float = -0.015, dma20_hi: float = 0.20,
    avm_lo: float = 0.45, avm_hi: float = 1.15, hr30_min: float = 1.50,
    r60_min: float = 0.45, rk20_min: float = 0.88, fc_min: float = 5.0,
    ret_hi: float = 0.045, offset_delta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute raw PB eligibility & score from df columns for clean capture-widening tests."""
    m_safe = s4a._safe_mask(df)
    abps = df["abps"].to_numpy(np.float64)
    fc = df["fund_cnt"].to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].to_numpy(np.float64)
    lasa5 = df["lhb_lasa_5d"].to_numpy(np.float64)
    safe_l48 = m_safe & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    r20, r60, ret = df["ret20"].to_numpy(np.float64), df["ret60"].to_numpy(np.float64), df["ret1"].to_numpy(np.float64)
    dma20, dd20, hr30 = df["dist_ma20"].to_numpy(np.float64), df["dd20"].to_numpy(np.float64), df["hr30"].to_numpy(np.float64)
    avm20, rturn, is20 = df["amt_vs_ma20"].to_numpy(np.float64), df["real_turn"].to_numpy(np.float64), df["is_20cm"].to_numpy(np.float64)
    sw2_r20 = df["sw2_r20"].to_numpy(np.float64)
    ext_zt, t4 = df["t2_bsub_ext_zt_sh"].to_numpy(np.float64), df["t2_dual_t4"].to_numpy(np.float64)
    inst1, inst10 = df["lhb_inst_1d"].to_numpy(np.float64), df["lhb_inst_10d"].to_numpy(np.float64)
    demine = (
        s4a._pwl(lasa, [0, 7, 14, 24, 40], [0, 0, -5, -15, -26])
        + s4a._pwl(lasa5, [0, 12, 22, 35], [0, 0, -3, -8])
        + df["climax_mine"].to_numpy(np.float64) * -9.0 + df["t2_any_brk"].to_numpy(np.float64) * -3.5
        + s4a._pwl(df["pol_crack_5d"].to_numpy(np.float64), [0, 1, 3], [0, -3, -7])
    )
    inst_b = s4a._pwl(inst1, [0, 0.02, 0.06, 0.12], [0, 4, 9, 14]) + s4a._pwl(inst10, [0, 0.05, 0.15, 0.30], [0, 3, 6, 9])
    pb_elig = (
        safe_l48 & (abps >= 4.2) & (df["ma20_gt_ma60"].to_numpy(np.float64) == 1)
        & (df["intra_sw2_rk_r20"].to_numpy(np.float64) >= rk20_min) & (hr30 >= hr30_min)
        & (r60 >= r60_min) & (r20 >= 0.08) & (sw2_r20 >= 0.025)
        & (ret <= ret_hi) & (ret >= -0.05) & (df["is_zt"].to_numpy(np.float64) == 0)
        & (dma20 >= dma20_lo) & (dma20 <= dma20_hi) & (avm20 >= avm_lo) & (avm20 <= avm_hi)
        & (rturn <= 24.0) & (fc >= fc_min)
    )
    sc_raw = np.where(
        pb_elig,
        s4a._pwl(abps, [4.2, 9, 18, 30], [8, 16, 14, 6]) + s4a._pwl(avm20, [0.45, 0.72, 1.0, 1.15], [18, 14, 6, 0])
        + s4a._pwl(sw2_r20, [0.025, 0.10, 0.22], [6, 15, 20]) + s4a._pwl(rturn, [3, 10, 18, 24], [8, 4, -4, -10])
        + s4a._pwl(dma20, [-0.015, 0.04, 0.12, 0.20], [14, 16, 8, 0]) + s4a._pwl(-dd20, [0.05, 0.14, 0.24], [8, 15, 18])
        + s4a._pwl(ext_zt, [0, 0.04, 0.10], [0, 8, 14]) + s4a._pwl(t4, [15, 40, 60, 80], [-10, 2, 10, 16])
        + is20 * 16 + inst_b * 0.5 + demine - 12.0 + offset_delta,
        -1e9,
    )
    return pb_elig, sc_raw


def _score_wide_pb(df: pd.DataFrame, bun: dict[str, Any], pb_elig: np.ndarray, sc_pb_raw: np.ndarray, band_lo: float = -0.03, band_hi: float = 0.08, hn_max: float = 10.0) -> np.ndarray:
    """Apply L4.8 resonance, W4A, L48 attention, L5.0, L5.1 VOL1D, L5.2 band, and L5.3 veto to custom PB."""
    dates = df["date"].astype(str).to_numpy()
    b52 = bun["b52"]
    t4, sw_r20, b180 = df["t2_dual_t4"].to_numpy(np.float64), df["sw2_pct_r20"].to_numpy(np.float64), df["brk_180d"].to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].to_numpy(np.float64)
    inst1, inst10, fyl = df["lhb_inst_1d"].to_numpy(np.float64), df["lhb_inst_10d"].to_numpy(np.float64), df["fund_yoy_log"].to_numpy(np.float64)
    dim2 = ((t4 >= 58.0) | (sw_r20 >= 0.80)).astype(np.int16)
    dim3 = ((b180 >= 0.92) | (sc_pb_raw >= 86.0)).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((inst1 >= 0.02) | (inst10 >= 0.05) | (fyl >= 0.30))).astype(np.int16)
    rc = dim2 + dim3 + dim4
    sc_n = np.where(pb_elig, sc_pb_raw + np.where((sc_pb_raw >= 92.0) & (rc >= 3), 6.0, np.where((sc_pb_raw >= 92.0) & (rc == 2), 3.0, 0.0)), -1e9)
    fine, b2 = df["fine_sub_buw"].fillna(0.5).to_numpy(np.float64), df["b2_bad"].fillna(0).to_numpy(np.float64)
    adj_f = np.where(b2 == 1, np.minimum(10.0 * (fine - 0.5) * 2.0, 0.0), 10.0 * (fine - 0.5) * 2.0)
    sc_n = np.where(sc_n >= 95.0, sc_n + adj_f, sc_n)
    sil = (dates >= "2025-05-15") & ((df["zsxq_gap"].to_numpy(np.float64) > 14.0) | (df["zsxq_cnt30"].to_numpy(np.float64) < 3.0))
    b_cnt, b_gap, b_orgs = df["brok_cnt_90d"].to_numpy(np.float64), df["brok_gap"].to_numpy(np.float64), df["brok_orgs_90d"].to_numpy(np.float64)
    pm_nh, lhb60, z_c30 = df["pm_nh"].to_numpy(np.float64), df["lhb_inst_cnt60"].to_numpy(np.float64), df["zsxq_cnt30"].to_numpy(np.float64)
    pm_bon = np.where(pm_nh >= 2.0, 4.0, np.where(pm_nh >= 1.0, 2.5, 0.0))
    dl = np.where(sil, -5.0, 0.0) + np.where(lhb60 >= 1.0, 3.0, 0.0) + np.where((b_gap <= 30.0) | (b_orgs >= 2.0), 3.0, 0.0) + np.where(b_cnt == 0.0, -3.0, 0.0) + pm_bon
    sc_p = np.where(sc_n >= 95.0, sc_n + dl, sc_n)
    sc_p = np.where((dates >= "2025-05-15") & (sc_p >= 95.0) & (z_c30 > 25.0), sc_p + 2.0, sc_p)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    new_pb = np.where((dma20 >= band_lo) & (dma20 <= band_hi), 15.0, 0.0)
    sc_p = np.where(sc_p > -1e8, sc_p - old_pb + new_pb, -1e9)
    avm_c, avm_p = b52["avm20"], b52["prev_avm20"]
    c6 = np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    hn_v = df["hn_clean"].to_numpy(np.float64)
    sc_p = np.where((sc_p >= 95.0) & (c6 | (np.isfinite(hn_v) & (hn_v >= hn_max)) | bun["veto_d"]), -1e9, sc_p)
    return sc_p


def run_pb_audit(df: pd.DataFrame, px: dict[str, Any], bun: dict[str, Any]) -> list[dict[str, Any]]:
    """Module B: L5.3 PB DMA20 band stability, LOO ablation, clean widening, and paired exit tree."""
    b52 = bun["b52"]
    br, hd, tr, tie, veto = b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"]
    sc53, sc52 = bun["sc53_pol_hyb"], bun["sc52"]
    is_pb = br == "PB"
    sc_pb = np.where(is_pb, sc53, -1e9)
    rows: list[dict[str, Any]] = []

    r_pb, art_pb = eval_strategy_d15("PB_CORE", "PB_STANDALONE", df, px, sc_pb, hd, tr, tie, veto)
    rows.append(r_pb)
    tdf_pb = _attach_trade_attrs(art_pb["tdf80_ew"], df, bun)
    rows.extend(_slice_trade_table(tdf_pb, "year", [(f"YR_{y}", {y}, None) for y in ["2021", "2022", "2023", "2024", "2025", "2026"]], "PB_SLICE_YEAR"))
    rows.extend(_slice_trade_table(tdf_pb, "dist_ma20", [("DMA_M3_0", -0.031, 0.0), ("DMA_0_4", 0.0, 0.04), ("DMA_4_8", 0.04, 0.081)], "PB_SLICE_DMA20"))
    rows.extend(_slice_trade_table(tdf_pb, "hold_pct_float", [("HPF_LT5", -1, 5.0), ("HPF_GE5", 5.0, 999.0)], "PB_SLICE_HPF"))

    # Old L5.1 PWL vs L5.2/L5.3 [-3%, +8%] band
    pb_l53_veto = is_pb & (sc52 >= 95.0) & (sc53 < -1e8)
    sc_pb_old_pwl = np.where(is_pb & (b52["sc_pre_npol"] >= 95.0) & (~b52["c6_mask"]) & (~pb_l53_veto), b52["sc_pre_npol"], -1e9)
    rows.append(eval_strategy_d15("PB_BAND_CMP", "PB_OLD_L51_PWL", df, px, sc_pb_old_pwl, hd, tr, tie, veto)[0])
    rows.append(eval_strategy_d15("PB_BAND_CMP", "L53_WITH_PB_OLD_PWL", df, px, np.where(is_pb, sc_pb_old_pwl, sc53), hd, tr, tie, veto)[0])

    # Within-branch LOO on PB
    b_cnt = df["brok_cnt_90d"].to_numpy(np.float64)
    b_gap, b_orgs = df["brok_gap"].to_numpy(np.float64), df["brok_orgs_90d"].to_numpy(np.float64)
    lhb60, is20 = df["lhb_inst_cnt60"].to_numpy(np.float64), df["is_20cm"].to_numpy(np.float64)
    sc_pb_prec6 = np.where(is_pb & (b52["sc_pre_l52"] > -1e8) & (~pb_l53_veto), b52["sc_pre_l52"], -1e9)
    pb_loo = [
        ("PB_LOO_NO_VOL1D", np.where(is_pb & b52["c6_mask"] & (~pb_l53_veto), b52["sc_pre_l52"], sc_pb)),
        ("PB_LOO_NO_L53_MISS2", np.where(is_pb, sc52, -1e9)),
        ("PB_LOO_NO_W4A", np.where(is_pb & (sc_pb > -1e8), sc_pb - b52["w4a_adj"], -1e9)),
        ("PB_LOO_NO_T4_SGPB", np.where(is_pb & (sc_pb > -1e8), sc_pb - b52["t4_sgpb"], -1e9)),
        ("PB_LOO_NO_LHB60", np.where(is_pb & (sc_pb > -1e8), sc_pb - np.where(lhb60 >= 1.0, 3.0, 0.0), -1e9)),
        ("PB_LOO_NO_BROK_WARM", np.where(is_pb & (sc_pb > -1e8), sc_pb - np.where((b_gap <= 30.0) | (b_orgs >= 2.0), 3.0, 0.0), -1e9)),
        ("PB_LOO_NO_IS20_16", np.where(is_pb & (sc_pb > -1e8), sc_pb - is20 * 16.0, -1e9)),
    ]
    for nm, sc_v in pb_loo:
        rows.append(eval_strategy_d15("PB_LOO_STANDALONE", nm, df, px, sc_v, hd, tr, tie, veto)[0])
        rows.append(eval_strategy_d15("PB_LOO_IN_L53", f"L53_{nm}", df, px, np.where(is_pb, sc_v, sc53), hd, tr, tie, veto)[0])

    # Clean capture widening candidates (keep existing L5.3 PB rows intact, add newly captured clean PB)
    wide_cfgs = [
        ("PB_W1_DMA_M4_P10", dict(dma20_lo=-0.04, dma20_hi=0.20), -0.04, 0.10, 10.0),
        ("PB_W2_AVM_040_125", dict(avm_lo=0.40, avm_hi=1.25), -0.03, 0.08, 10.0),
        ("PB_W3_R60_30_HR135", dict(r60_min=0.30, hr30_min=1.35), -0.03, 0.08, 10.0),
        ("PB_W4_NO_FC5", dict(fc_min=0.0), -0.03, 0.08, 10.0),
        ("PB_W5_OFF_P3", dict(offset_delta=3.0), -0.03, 0.08, 10.0),
        ("PB_W6_RET_P6", dict(ret_hi=0.06), -0.03, 0.08, 10.0),
        ("PB_W7_COMBO_CLEAN", dict(dma20_lo=-0.035, avm_lo=0.40, avm_hi=1.25, r60_min=0.35, hr30_min=1.40, rk20_min=0.85, offset_delta=2.0), -0.035, 0.10, 10.0),
    ]
    hd_pb_w = np.where((br == "NONE") | (br == "ROT"), 10, hd).astype(np.int16)
    tr_pb_w = np.where((br == "NONE") | (br == "ROT"), 1, tr).astype(np.int32)
    for nm, kw, blo, bhi, hnm in wide_cfgs:
        pe, sr = _compute_custom_pb_raw(df, **kw)
        sw = _score_wide_pb(df, bun, pe, sr, band_lo=blo, band_hi=bhi, hn_max=hnm)
        # Standalone widened PB (all PB rows from L5.3 + newly captured rows)
        sc_sa = np.where(sc_pb >= 95.0, sc_pb, np.where(sw >= 95.0, sw, -1e9))
        rows.append(eval_strategy_d15("PB_WIDE_STANDALONE", nm, df, px, sc_sa, np.full(len(df), 10, dtype=np.int16), np.ones(len(df), dtype=np.int32), tie, None)[0])
        # Inside L5.3 (if existing L5.3 has score >= 95 keep it, else allow widened PB to fill empty/lower score slots)
        sc_fl = np.where(sc53 >= 95.0, sc53, np.where(sw >= 95.0, sw, -1e9))
        rows.append(eval_strategy_d15("PB_WIDE_IN_L53", f"L53_{nm}", df, px, sc_fl, hd_pb_w, tr_pb_w, tie, None)[0])

    # Fixed-buy paired exit tree on PB standalone AND on PB inside L5.3
    ex_specs = build_exit_tree_specs(default_hb=10)
    rows.extend(eval_paired_exit_mirror("PB_EXIT_PAIRED_SA", df, px, sc_pb, hd, tr, tie, veto, None, ex_specs))
    rows.extend(eval_paired_exit_mirror("PB_EXIT_PAIRED_L53", df, px, sc53, hd, tr, tie, veto, is_pb, ex_specs))
    return rows


def run_t2_l2pb_v2_audit(df: pd.DataFrame, px: dict[str, Any], bun: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Module C: RD062/065 T2_L2PB_V2 on unified 2021..2026-12-08 mother panel + L5.3 integration & MC50."""
    b52, ta = bun["b52"], bun["ta_d"]
    br_sig = bun["br_sig"]
    sc0, tie_t2 = br_sig["sc_l2pb"], br_sig["tie"]
    base_elig = br_sig["l2pb_elig"]
    amt = bun["mkt_amt_t1"]
    nofin = ~bun["is_fin"]
    elo_act = (ta["miss_s"] < 2.0) & (~ta["defect"]) & (ta["lead_c"] >= 1.0)
    dd6 = df["ew_dd20"].fillna(0.0).to_numpy(np.float64) > -0.06
    dd6r5 = dd6 | (df["ew_r5"].fillna(0.0).to_numpy(np.float64) >= 0.0)
    abv35 = bun["ew_abv20_row"] >= 0.35

    m17 = base_elig & (amt >= 17000.0)
    m17nf = m17 & nofin
    hd5 = np.full(len(df), 5, dtype=np.int16)
    tr2 = np.full(len(df), 2, dtype=np.int32)

    specs = [
        ("T2_L2PB_BASE_17T_5D", m17),
        ("T2_V2_NOFIN_17T_5D", m17nf),
        ("T2_V2_DD6_17T_5D", m17nf & dd6),
        ("T2_V2_DD6R5_17T_5D", m17nf & dd6r5),
        ("T2_V2_DD6R5_ELO_17T_5D", m17nf & dd6r5 & elo_act),
        ("T2_V2_CORE_BETA_ELO", m17nf & elo_act & abv35),
    ]
    rows: list[dict[str, Any]] = []
    art_map: dict[str, Any] = {}
    for nm, msk in specs:
        r, art = eval_strategy_d15("T2_L2PB_V2", nm, df, px, np.where(msk, sc0, -1e9), hd5, tr2, tie_t2, None)
        rows.append(r)
        art_map[nm] = art

    # Overlap vs L5.3 (ALL / SG / PB) & empty-day filler test
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, FULL_END, side="right")) - 1
    sc53 = bun["sc53_pol_hyb"]
    l53_top1, _, _, _, _, _, _ = ref._pick_and_sort_pool(df, sc53, b52["hd"], None, None, -2.0, 4.5, 95.0, b52["tr"], b52["tie"], b52["veto"], i1_cut)
    l53_ets = set(l53_top1.keys())
    sg_ets = {et for et, r0 in l53_top1.items() if b52["br"][r0] == "SG"}
    pb_ets = {et for et, r0 in l53_top1.items() if b52["br"][r0] == "PB"}
    t2_top1 = art_map["T2_V2_DD6R5_17T_5D"]["top1"]
    t2_ets = set(t2_top1.keys())
    ov_l53 = len(t2_ets & l53_ets)
    ov_sg = len(t2_ets & sg_ets)
    ov_pb = len(t2_ets & pb_ets)
    same_code = sum(1 for et in (t2_ets & l53_ets) if str(df["code6"].iat[t2_top1[et]]) == str(df["code6"].iat[l53_top1[et]]))
    rows.append({
        "Table": "T2_L53_OVERLAP", "Spec": "T2_V2_DD6R5_VS_L53",
        "nSigDays": len(t2_ets), "nL53_Days": len(l53_ets),
        "Ov_L53_Days": ov_l53, "Ov_L53_Pct": round(ov_l53 / max(len(t2_ets), 1) * 100.0, 1),
        "Ov_SG_Days": ov_sg, "Ov_PB_Days": ov_pb, "Ov_SameTicker_Days": same_code,
        "Empty_L53_Days_Filled": len(t2_ets - l53_ets),
    })

    # T2_V2_DD6R5 strictly on L5.3 empty days, AND combined L5.3 + T2_V2_DD6R5 (priority L5.3 > T2_V2)
    ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
    l53_day_has = np.isin(ent_ti, list(l53_ets))
    m_dd6r5 = m17nf & dd6r5
    sc_t2_empty = np.where(m_dd6r5 & (~l53_day_has), sc0, -1e9)
    rows.append(eval_strategy_d15("T2_L53_INTEG", "T2_V2_DD6R5_EMPTY_ONLY", df, px, sc_t2_empty, hd5, tr2, tie_t2, None)[0])

    sc_comb_fill = np.where(sc53 >= 95.0, sc53, np.where(m_dd6r5, sc0, -1e9))
    hd_comb = np.where(sc53 >= 95.0, b52["hd"], 5).astype(np.int16)
    tr_comb = np.where(sc53 >= 95.0, b52["tr"] + 1, 0).astype(np.int32)
    tie_comb = np.where(sc53 >= 95.0, b52["tie"], tie_t2)
    rows.append(eval_strategy_d15("T2_L53_INTEG", "L53_PLUS_T2_V2_FILLER", df, px, sc_comb_fill, hd_comb, tr_comb, tie_comb, b52["veto"])[0])

    # In-core competition (T2_V2 enters tier 1 alongside SG/PB/US)
    tr_incore = np.where(sc53 >= 95.0, b52["tr"], 1).astype(np.int32)
    rows.append(eval_strategy_d15("T2_L53_INTEG", "L53_PLUS_T2_V2_INCORE", df, px, sc_comb_fill, hd_comb, tr_incore, tie_comb, b52["veto"])[0])

    # Fixed-buy paired exit tree on T2_V2_DD6R5_17T_5D
    t2_exits = [
        ("T2_E0_5D_TRAIL", {"hb": 5, "zt_ext": 3, "use_harv": True}),
        ("T2_CLOSE_5D", {"hb": 5, "exit_at_close": True}),
        ("T2_HB3_TRAIL", {"hb": 3, "zt_ext": 3, "use_harv": True}),
        ("T2_HB4_TRAIL", {"hb": 4, "zt_ext": 3, "use_harv": True}),
        ("T2_HB7_TRAIL", {"hb": 7, "zt_ext": 3, "use_harv": True}),
        ("T2_HB8_TRAIL", {"hb": 8, "zt_ext": 3, "use_harv": True}),
        ("T2_HB10_TRAIL", {"hb": 10, "zt_ext": 3, "use_harv": True}),
        ("T2_BO_BOTH_5D", {"hb": 5, "zt_ext": 3, "use_harv": True, "blowoff": "both", "bo_pk": 0.06, "bo_avm": 2.0}),
        ("T2_TRAIL_10_5_8D", {"hb": 8, "zt_ext": 3, "use_harv": True, "harv_age": 3, "harv_pk": 0.10, "harv_dd": 0.05, "use_ma5": False}),
    ]
    rows.extend(eval_paired_exit_mirror("T2_EXIT_PAIRED", df, px, np.where(m_dd6r5, sc0, -1e9), hd5, tr2, tie_t2, None, None, t2_exits))
    return rows, {"m_dd6r5": m_dd6r5, "sc0": sc0, "tie": tie_t2}


def run_l51_wideband_audit(df: pd.DataFrame, px: dict[str, Any], bun: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Module D: Strict 5Y + OOS26 audit of L5.1 Wideband Backup's 2 rules under L5.1 and L5.3."""
    b52 = bun["b52"]
    br, hd, tr, tie, veto = b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"]
    sc51, sc53 = b52["sc_l51"], bun["sc53_pol_hyb"]
    avm_c, avm_p = b52["avm20"], b52["prev_avm20"]
    hn_v = df["hn_clean"].to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = (df["buyable_t1o"].to_numpy() == 1) & np.isfinite(gap) & (gap >= -2.0) & (gap <= 4.5)

    # Rule 1: WIDE_PB_HN [10%, 15%) using exact L5.2 PB_DMA20 [-3%,+8%] and L5.1 old_pb
    pe_base, sr_base = _compute_custom_pb_raw(df)
    sc_pb_unvetoed_l52 = _score_wide_pb(df, bun, pe_base, sr_base, band_lo=-0.03, band_hi=0.08, hn_max=999.0)
    m_w_pbhn_l53 = pe_base & (sc53 < 95.0) & np.isfinite(hn_v) & (hn_v >= 10.0) & (hn_v < 15.0) & (sc_pb_unvetoed_l52 >= 105.0)
    sc_pbhn_eff = sc_pb_unvetoed_l52 - np.clip((hn_v - 5.0) * 2.0, 0.0, 30.0)
    m_w_pbhn_l53 = m_w_pbhn_l53 & (sc_pbhn_eff >= 95.0)

    # Rule 2: WIDE_VOL1D_PREV prev_avm in [1.35, 1.50)
    m_w_vprev_l51 = (b52["sc_pre_npol"] >= 95.0) & b52["c6_mask"] & np.isfinite(avm_p) & (avm_p >= 1.35)
    m_w_vprev_l53 = (b52["sc_pre_l52"] >= 95.0) & b52["c6_mask"] & np.isfinite(avm_p) & (avm_p >= 1.35) & (~bun["veto_d"])

    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, FULL_END, side="right")) - 1
    ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
    l51_has = np.isin(ent_ti, list(ref._pick_and_sort_pool(df, sc51, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)[0].keys()))
    l53_has = np.isin(ent_ti, list(ref._pick_and_sort_pool(df, sc53, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)[0].keys()))

    hd_wb = np.where(m_w_pbhn_l53, 10, hd).astype(np.int16)
    tr_wb = np.where(m_w_pbhn_l53, 1, tr).astype(np.int32)

    rows: list[dict[str, Any]] = []
    # Standalone & backup-only evaluations
    wb_variants = [
        ("WB_SA_PB_HN", np.where(m_w_pbhn_l53, sc_pbhn_eff, -1e9), np.full(len(df), 10, dtype=np.int16), np.ones(len(df), dtype=np.int32), None),
        ("WB_SA_VOL1D_PREV", np.where(m_w_vprev_l53, b52["sc_pre_l52"], -1e9), hd, tr, None),
        ("WB_SA_BOTH", np.where(m_w_pbhn_l53, sc_pbhn_eff, np.where(m_w_vprev_l53, b52["sc_pre_l52"], -1e9)), hd_wb, tr_wb, None),
        ("WB_ON_L53_EMPTY", np.where((~l53_has) & m_w_pbhn_l53, sc_pbhn_eff, np.where((~l53_has) & m_w_vprev_l53, b52["sc_pre_l52"], -1e9)), hd_wb, tr_wb, None),
        ("L51_BASE", sc51, hd, tr, veto),
        ("L51_PLUS_WB_BACKUP", np.where((~l51_has) & m_w_pbhn_l53, sc_pbhn_eff, np.where((~l51_has) & m_w_vprev_l51, b52["sc_pre_npol"], sc51)), hd_wb, tr_wb, veto),
        ("L53_PLUS_WB_BACKUP", np.where((~l53_has) & m_w_pbhn_l53, sc_pbhn_eff, np.where((~l53_has) & m_w_vprev_l53, b52["sc_pre_l52"], sc53)), hd_wb, tr_wb, veto),
    ]
    for nm, sc_v, h_v, t_v, v_v in wb_variants:
        rows.append(eval_strategy_d15("L51_WIDEBAND", nm, df, px, sc_v, h_v, t_v, tie, v_v)[0])

    # Exact trade log of all standalone buyable wideband hits (to inspect every single trade!)
    cb80, cs80 = calc_fee_rates(80.0)
    cb120, cs120 = calc_fee_rates(120.0)
    trade_logs: list[dict[str, Any]] = []
    for r_i in np.flatnonzero((m_w_pbhn_l53 | m_w_vprev_l53) & buy_ok):
        et = int(df["sig_ti"].iat[r_i]) + 1
        if et >= i1_cut:
            continue
        m = int(df["j"].iat[r_i])
        _, _, r80 = _trace_trade_custom(px, m, et, i1_cut, {"hb": 10}, cb80, cs80)
        _, _, r120 = _trace_trade_custom(px, m, et, i1_cut, {"hb": 10}, cb120, cs120)
        trade_logs.append({
            "rule": "WIDE_PB_HN" if m_w_pbhn_l53[r_i] else "WIDE_VOL1D_PREV",
            "sig_date": str(df["date"].iat[r_i]), "ent_date": str(dates[et]),
            "code6": str(df["code6"].iat[r_i]), "name": str(df["name"].iat[r_i]),
            "br": str(br[r_i]), "l53_day_empty": bool(not l53_has[r_i]),
            "ret80_pct": round(r80 * 100.0, 2), "ret120_pct": round(r120 * 100.0, 2),
        })
    return rows, trade_logs


def _slice_inc924(dates: np.ndarray, dr: np.ndarray, c300: np.ndarray, lo: str, hi: str) -> float:
    m = (dates >= lo) & (dates <= hi)
    idx = np.flatnonzero(m)
    return round(float(np.prod(1.0 + dr[idx])), 2) if len(idx) else 1.0


def run_mc50_joint_plateau(
    df: pd.DataFrame, px: dict[str, Any], bun: dict[str, Any], t2_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """50-run +-10% joint parameter perturbation plateau (with & without 924 window) on core & passing candidates."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, FULL_END, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, OOS26_LO, side="left"))
    d_sub, c_sub = dates[: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    c300_fu = float(c_sub[i1_cut] / c_sub[max(i0_full - 1, 0)])
    c300_26 = float(c_sub[i1_cut] / c_sub[max(i0_o26 - 1, 0)])

    b52 = bun["b52"]
    br, hd, tr, tie, veto = b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"]
    sc53 = bun["sc53_pol_hyb"]
    cb80, cs80 = calc_fee_rates(80.0)
    rng = np.random.default_rng(20261214)

    def _run_50(spec_nm: str, build_fn: Any) -> dict[str, Any]:
        ew_fu, ew_26, s1_fu, ew_fu_inc924 = [], [], [], []
        for _ in range(50):
            sc_p, hd_p, cfg_p = build_fn(rng)
            top1, _, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(df, sc_p, hd_p, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)
            day_r: list[list[float]] = [[] for _ in range(i1_cut + 1)]
            tr80: dict[int, tuple[int, np.ndarray, float, int]] = {}
            for et, r0 in sorted(top1.items()):
                if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
                    continue
                cfg_r = cfg_p(r0) if callable(cfg_p) else (cfg_p[r0] if isinstance(cfg_p, list) else cfg_p)
                ex_t, dr_t, net_r = _trace_trade_custom(px, int(jj[r0]), et, i1_cut, cfg_r, cb80, cs80)
                tr80[et] = (ex_t, dr_t, net_r, int(sig_ti[r0]))
                for si, rv in enumerate(dr_t):
                    if et + si <= i1_cut:
                        day_r[et + si].append(float(rv))
            p_ew = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
            hf = np.ones(len(d_sub), dtype=np.float64)
            ew_fu.append(ref._slice_metrics(d_sub, p_ew, hf, c_sub, pd.DataFrame(), IS_LO, FULL_END)["mult"])
            ew_26.append(ref._slice_metrics(d_sub, p_ew, hf, c_sub, pd.DataFrame(), OOS26_LO, FULL_END)["mult"])
            ew_fu_inc924.append(_slice_inc924(d_sub, p_ew, c_sub, IS_LO, FULL_END))
            s1_fu.append(ref._replay_single_slot(tr80, d_sub, c_sub, i0_full, i1_cut, 0)["mult"])
        return {
            "Table": "MC50_JOINT_PLATEAU", "Spec": spec_nm,
            "EW80_FU_Med": round(float(np.median(ew_fu)), 2),
            "EW80_FU_P10": round(float(np.percentile(ew_fu, 10)), 2),
            "EW80_FU_Inc924_Med": round(float(np.median(ew_fu_inc924)), 2),
            "EW80_O26_Med": round(float(np.median(ew_26)), 2),
            "EW80_O26_P10": round(float(np.percentile(ew_26, 10)), 2),
            "1S80_FU_Med": round(float(np.median(s1_fu)), 2),
            "1S80_FU_P10": round(float(np.percentile(s1_fu, 10)), 2),
            "Beat300_FU_Pct": round(float(np.mean(np.asarray(ew_fu) > c300_fu) * 100.0), 1),
            "Beat300_O26_Pct": round(float(np.mean(np.asarray(ew_26) > c300_26) * 100.0), 1),
        }

    is_sg, is_pb = br == "SG", br == "PB"
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    avm_c, avm_p = b52["avm20"], b52["prev_avm20"]

    def _l53_perturb(rg: np.random.Generator, sg_hb: int = 10, pb_hb: int = 10, sg_bo: str = "none", sg_gap_hi: float = 4.5) -> tuple[np.ndarray, np.ndarray, Any]:
        sc_p, _ = core._build_perturbed_l5_pre(df, b52, rg)
        old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
        new_pb = np.where((dma20 >= -0.03 * rg.uniform(0.9, 1.1)) & (dma20 <= 0.08 * rg.uniform(0.9, 1.1)), 15.0 * rg.uniform(0.9, 1.1), 0.0)
        sc_p = np.where((br == "PB") & (sc_p > -1e8), sc_p - old_pb + new_pb, sc_p)
        c6_p = (br != "POL") & np.isfinite(avm_p) & (avm_p < 1.5 * rg.uniform(0.9, 1.1)) & (avm_c >= 1.8 * rg.uniform(0.9, 1.1))
        sc_p = np.where((sc_p >= 95.0) & c6_p, -1e9, sc_p)
        if sg_gap_hi < 4.5:
            gap_lim = sg_gap_hi * float(rg.uniform(0.9, 1.1))
            sc_p = np.where(is_sg & (df["t1_open_gap_pct"].to_numpy(np.float64) > gap_lim), -1e9, sc_p)
        sc_p = s4a._apply_npol_ge2(df, sc_p, br)
        veto_p = (bun["ta_d"]["mkt"] >= 13000.0 * rg.uniform(0.9, 1.1)) & (bun["ta_d"]["miss_s"] >= 2.0)
        ot1_p, *_ = ref._pick_and_sort_pool(df, sc_p, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)
        bad_ets = [et for et, r0 in ot1_p.items() if br[r0] not in ("POL", "ROT", "NONE") and veto_p[r0]]
        if bad_ets:
            ent_ti_arr = df["sig_ti"].to_numpy(np.int32) + 1
            sc_p = np.where(np.isin(ent_ti_arr, bad_ets), -1e9, sc_p)
        sc_p = np.where((br == "POL") & (sc_p >= 95.0) & bun["is_t4"], np.maximum(sc_p - 10.0 * rg.uniform(0.9, 1.1), 95.01), sc_p)
        sg_h_val = int(round(sg_hb * rg.uniform(0.9, 1.1)))
        pb_h_val = int(round(pb_hb * rg.uniform(0.9, 1.1)))
        hb_p = np.where(is_sg, sg_h_val, np.where(is_pb, pb_h_val, hd)).astype(np.int16)
        cfgs = lambda r, hp=hb_p, bo=sg_bo: {"hb": int(hp[r]), "zt_ext": 3, "use_harv": True, "blowoff": bo if is_sg[r] else "none"}
        return sc_p, hb_p, cfgs

    def _sg_perturb(rg: np.random.Generator, sg_hb: int = 10, sg_bo: str = "none", sg_gap_hi: float = 4.5) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        sc_p, hb_p, _ = _l53_perturb(rg, sg_hb=sg_hb, sg_bo=sg_bo, sg_gap_hi=sg_gap_hi)
        return np.where(is_sg, sc_p, -1e9), hb_p, {"hb": int(round(sg_hb * rg.uniform(0.9, 1.1))), "zt_ext": 3, "use_harv": True, "blowoff": sg_bo}

    def _pb_perturb(rg: np.random.Generator, pb_hb: int = 10) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        sc_p, hb_p, _ = _l53_perturb(rg, pb_hb=pb_hb)
        return np.where(is_pb, sc_p, -1e9), hb_p, {"hb": int(round(pb_hb * rg.uniform(0.9, 1.1))), "zt_ext": 3, "use_harv": True}

    def _t2_perturb(rg: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        m_p = s2._perturb_l2pb_mask(df, bun["mm_82"], bun["mkt_amt_t1"], 17000.0, rg)
        dd_p = -0.06 * float(rg.uniform(0.9, 1.1))
        r5_p = float(rg.uniform(-0.005, 0.005))
        m_p = m_p & (~bun["is_fin"]) & ((df["ew_dd20"].fillna(0.0).to_numpy(np.float64) > dd_p) | (df["ew_r5"].fillna(0.0).to_numpy(np.float64) >= r5_p))
        return np.where(m_p, t2_info["sc0"], -1e9), np.full(len(df), 5, dtype=np.int16), {"hb": 5, "zt_ext": 3, "use_harv": True}

    return [
        _run_50("MC50_L53_BASE", lambda rg: _l53_perturb(rg, 10, 10, "none")),
        _run_50("MC50_L53_PB_HB15", lambda rg: _l53_perturb(rg, 10, 15, "none")),
        _run_50("MC50_SG_BASE", lambda rg: _sg_perturb(rg, 10, "none")),
        _run_50("MC50_SG_GAP_LE35", lambda rg: _sg_perturb(rg, 10, "none", 3.5)),
        _run_50("MC50_SG_HB15", lambda rg: _sg_perturb(rg, 15, "none")),
        _run_50("MC50_PB_BASE", lambda rg: _pb_perturb(rg, 10)),
        _run_50("MC50_PB_HB15", lambda rg: _pb_perturb(rg, 15)),
        _run_50("MC50_T2_V2_DD6R5", _t2_perturb),
    ]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_mother_panel(FULL_END)
    px = ref._get_px(FULL_END)
    bun = build_all_w1b_inputs(df, px, FULL_END)

    trunc_chk = verify_truncation_2024(df, bun)

    all_rows: list[dict[str, Any]] = []
    sg_rows, _ = run_sg_audit(df, px, bun)
    all_rows.extend(sg_rows)
    print(f"[SG_BASE_DONE] rows={len(sg_rows)} t={time.time()-t0:.1f}s", flush=True)

    sg_loo_rows = run_sg_loo_and_cleaning(df, px, bun)
    all_rows.extend(sg_loo_rows)
    print(f"[SG_LOO_CLEAN_EXIT_DONE] rows={len(sg_loo_rows)} t={time.time()-t0:.1f}s", flush=True)

    pb_rows = run_pb_audit(df, px, bun)
    all_rows.extend(pb_rows)
    print(f"[PB_AUDIT_DONE] rows={len(pb_rows)} t={time.time()-t0:.1f}s", flush=True)

    m5_rows = run_5m_union_audit(df, px, bun)
    all_rows.extend(m5_rows)
    print(f"[5M_UNION_DONE] rows={len(m5_rows)} t={time.time()-t0:.1f}s", flush=True)

    t2_rows, t2_info = run_t2_l2pb_v2_audit(df, px, bun)
    all_rows.extend(t2_rows)
    print(f"[T2_L2PB_V2_DONE] rows={len(t2_rows)} t={time.time()-t0:.1f}s", flush=True)

    wb_rows, wb_logs = run_l51_wideband_audit(df, px, bun)
    all_rows.extend(wb_rows)
    print(f"[L51_WIDEBAND_DONE] rows={len(wb_rows)} wb_trades={len(wb_logs)} t={time.time()-t0:.1f}s", flush=True)

    mc_rows = run_mc50_joint_plateau(df, px, bun, t2_info)
    all_rows.extend(mc_rows)
    print(f"[MC50_PLATEAU_DONE] rows={len(mc_rows)} t={time.time()-t0:.1f}s", flush=True)

    res_df = pd.DataFrame(all_rows)
    csv_path = OUT_DIR / "w1b_sg_pb_results.csv"
    res_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    extras = {
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb,
        "truncation_2024": trunc_chk,
        "wideband_trade_logs": wb_logs,
        "n_result_rows": len(res_df),
    }
    Path("/tmp/w1b_summary_extras.json").write_text(json.dumps(extras, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[W1B_ALL_DONE] csv={csv_path} rows={len(res_df)} rss={rss_mb}MB elapsed={extras['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
