#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_gate0_causal_abn.py — Gate 0: Zero-drift 4-index causal space_10d100 & space_30d200 replication + SFC audit."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
BENCH_MAP = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}


def compute_causal_abn_spaces_df(df_in: pd.DataFrame, cal: list[str], idx_raw: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Exact vectorized+loop causal replication of s44_rules_engine._calc_abn_and_px93_from_arrays."""
    df = df_in.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    n_all = len(df)
    d2i = {d: i for i, d in enumerate(cal)}
    imaps = {p2: np.array([float(idx_raw[sym].get(d, 0.0)) for d in cal], dtype=np.float64) for p2, sym in BENCH_MAP.items()}

    mi_all = np.array([d2i[d] for d in df["date"].to_numpy()], dtype=np.int32)
    c6_arr = df["code6"].to_numpy()
    p2_arr = df["code6"].str[:2].to_numpy()
    ac_all = df["adj_close"].fillna(0.0).to_numpy(dtype=np.float64)
    ld_all = df["listed_days"].fillna(0.0).to_numpy(dtype=np.float64)

    same_stk = np.zeros(n_all, dtype=bool)
    same_stk[1:] = c6_arr[1:] == c6_arr[:-1]

    idx_step = np.ones(n_all, dtype=np.float64)
    for p2, iarr in imaps.items():
        m = (p2_arr == p2) & same_stk & (mi_all >= 1)
        vc = iarr[mi_all[m]]
        vp = iarr[mi_all[m] - 1]
        idx_step[m] = np.where((vc > 0.0) & (vp > 0.0), vc / vp, 1.0)

    min10 = np.full(n_all, np.inf, dtype=np.float64)
    for k in range(1, 11):
        m = np.zeros(n_all, dtype=bool)
        m[k:] = c6_arr[k:] == c6_arr[:-k]
        sh = np.roll(ac_all, k)
        min10 = np.minimum(min10, np.where(m & (sh > 0.0), sh, np.inf))

    min30 = np.full(n_all, np.inf, dtype=np.float64)
    for k in range(1, 31):
        m = np.zeros(n_all, dtype=bool)
        m[k:] = c6_arr[k:] == c6_arr[:-k]
        sh = np.roll(ac_all, k)
        min30 = np.minimum(min30, np.where(m & (sh > 0.0), sh, np.inf))

    cand10 = (ac_all >= 1.45 * min10) & (min10 < np.inf)
    cand30 = (ac_all >= 2.25 * min30) & (min30 < np.inf)
    mi_gap = np.zeros(n_all, dtype=bool)
    mi_gap[1:] = same_stk[1:] & ((mi_all[1:] - mi_all[:-1]) > 1)
    bad_px = (ld_all <= 5.0) | (ac_all <= 0.0)
    bad_prev = np.zeros(n_all, dtype=bool)
    bad_prev[1:] = ac_all[:-1] <= 0.0
    need_chk = cand10 | cand30 | mi_gap | bad_px | bad_prev

    chg = np.flatnonzero(~same_stk)
    starts, ends = chg, np.append(chg[1:], n_all)

    chain_all = np.ones(n_all, dtype=np.float64)
    f10_post = np.zeros(n_all, dtype=np.int32)
    f30_post = np.zeros(n_all, dtype=np.int32)
    trig10_all = np.zeros(n_all, dtype=bool)
    trig30_all = np.zeros(n_all, dtype=bool)
    v10_all = np.full(n_all, np.nan, dtype=np.float64)
    v30_all = np.full(n_all, np.nan, dtype=np.float64)
    bad_row_all = np.zeros(n_all, dtype=bool)

    for st, en in zip(starts, ends):
        n = en - st
        if n < 2:
            f10_post[st:en] = st
            f30_post[st:en] = st
            continue
        ch = np.cumprod(idx_step[st:en])
        chain_all[st:en] = ch
        ac = ac_all[st:en]
        ld = ld_all[st:en]
        mi = mi_all[st:en]
        chk = need_chk[st:en]
        c10 = cand10[st:en]
        c30 = cand30[st:en]
        f10 = 0
        f30 = 0
        f10_post[st] = st
        f30_post[st] = st
        for t in range(1, n):
            if not chk[t]:
                f10_post[st + t] = st + f10
                f30_post[st + t] = st + f30
                continue
            if ld[t] <= 5.0 or ac[t] <= 0.0 or ac[t - 1] <= 0.0:
                f10 = t
                f30 = t
                f10_post[st + t] = st + f10
                f30_post[st + t] = st + f30
                bad_row_all[st + t] = True
                continue
            if mi[t] - mi[t - 1] > 1:
                if t - 1 > f10:
                    f10 = t - 1
                if t - 1 > f30:
                    f30 = t - 1
            lo10 = f10 if f10 > t - 10 else t - 10
            if lo10 <= t - 1 and c10[t]:
                v10 = float(np.max((ac[t] / ac[lo10:t] - ch[t] / ch[lo10:t]) * 100.0))
                if v10 >= 100.0:
                    trig10_all[st + t] = True
                    v10_all[st + t] = v10
                    f10 = t
            lo30 = f30 if f30 > t - 30 else t - 30
            if lo30 <= t - 1 and c30[t]:
                v30 = float(np.max((ac[t] / ac[lo30:t] - ch[t] / ch[lo30:t]) * 100.0))
                if v30 >= 200.0:
                    trig30_all[st + t] = True
                    v30_all[st + t] = v30
                    f30 = t
            f10_post[st + t] = st + f10
            f30_post[st + t] = st + f30

    idx_vec = np.arange(n_all, dtype=np.int32)
    sp10 = np.full(n_all, np.inf, dtype=np.float64)
    for k in range(0, 10):
        b_idx = idx_vec - k
        valid = (b_idx >= f10_post) & (~bad_row_all) & same_stk & (ac_all > 0.0)
        b_safe = np.maximum(b_idx, 0)
        ac_b = np.where(valid, ac_all[b_safe], 1.0)
        ch_b = np.where(valid, chain_all[b_safe], 1.0)
        cand_sp = np.where(valid & (ac_b > 0.0) & (ch_b > 0.0), (ac_b / np.maximum(ac_all, 1e-12) * (1.0 + chain_all / ch_b) - 1.0) * 100.0, np.inf)
        sp10 = np.minimum(sp10, cand_sp)
    sp10 = np.where(trig10_all, 100.0 - v10_all, sp10)
    sp10 = np.where((~same_stk) | bad_row_all | (~np.isfinite(sp10)), 100.0, sp10)

    sp30 = np.full(n_all, np.inf, dtype=np.float64)
    for k in range(0, 30):
        b_idx = idx_vec - k
        valid = (b_idx >= f30_post) & (~bad_row_all) & same_stk & (ac_all > 0.0)
        b_safe = np.maximum(b_idx, 0)
        ac_b = np.where(valid, ac_all[b_safe], 1.0)
        ch_b = np.where(valid, chain_all[b_safe], 1.0)
        cand_sp = np.where(valid & (ac_b > 0.0) & (ch_b > 0.0), (ac_b / np.maximum(ac_all, 1e-12) * (2.0 + chain_all / ch_b) - 1.0) * 100.0, np.inf)
        sp30 = np.minimum(sp30, cand_sp)
    sp30 = np.where(trig30_all, 200.0 - v30_all, sp30)
    sp30 = np.where((~same_stk) | bad_row_all | (~np.isfinite(sp30)), 200.0, sp30)

    out = pd.DataFrame({
        "date": df["date"].to_numpy(),
        "code6": c6_arr,
        "sp10": sp10,
        "sp30": sp30,
        "trig10": trig10_all,
        "trig30": trig30_all,
    })
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))

    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "mkt", "listed_days", "adj_close"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    cal = sorted(sfc["date"].unique().tolist())
    as_of_date = cal[-1]
    sfc = sfc[sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].drop(columns=["mkt"]).copy()
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    print(f"[Gate0] Loaded SFC_PQ 60/00/30/68 rows={len(sfc):,} cal={cal[0]}..{as_of_date} ({len(cal)} days) in {time.time()-t0:.1f}s", flush=True)
    abn_full = compute_causal_abn_spaces_df(sfc, cal, idx_raw)

    # 1. Physical truncation check <= 2024-12-31
    sfc_cut = sfc[sfc["date"] <= "2024-12-31"].reset_index(drop=True)
    cal_cut = [d for d in cal if d <= "2024-12-31"]
    abn_cut = compute_causal_abn_spaces_df(sfc_cut, cal_cut, idx_raw)
    m_le24 = abn_full["date"] <= "2024-12-31"
    diff_trunc10 = float(np.max(np.abs(abn_full.loc[m_le24, "sp10"].to_numpy() - abn_cut["sp10"].to_numpy())))
    diff_trunc30 = float(np.max(np.abs(abn_full.loc[m_le24, "sp30"].to_numpy() - abn_cut["sp30"].to_numpy())))
    del sfc_cut, abn_cut
    gc.collect()

    # 2. Direct parity against s44_rules_engine.compute_abn_spaces_with_reset on 20 random recent + 10 edge rows
    sys.path.insert(0, str(SIM / "scripts"))
    import s44_rules_engine as sre  # noqa: E402

    rec_pool = abn_full[(abn_full["date"] >= "2025-01-01") & (abn_full["sp10"] < 99.0)]
    samp_rand = rec_pool.sample(20, random_state=20261215)
    samp_edge = abn_full[(abn_full["date"] >= "2025-01-01") & (abn_full["trig10"] | ((abn_full["sp10"] > 0) & (abn_full["sp10"] <= 10.0)))].sample(10, random_state=42)
    spot_df = pd.concat([samp_rand, samp_edge], ignore_index=True).drop_duplicates(["date", "code6"])

    spot_rows = []
    max_diff10_rnd, max_diff30_rnd = 0.0, 0.0
    max_diff10_raw, max_diff30_raw = 0.0, 0.0
    for r in spot_df.itertuples(index=False):
        res = sre.compute_abn_spaces_with_reset(r.code6, r.date)
        d10_rnd = abs(round(float(r.sp10), 2) - float(res["space_10d100"]))
        d30_rnd = abs(round(float(r.sp30), 2) - float(res["space_30d200"]))
        d10_raw = abs(float(r.sp10) - float(res["space_10d100"]))
        d30_raw = abs(float(r.sp30) - float(res["space_30d200"]))
        max_diff10_rnd = max(max_diff10_rnd, d10_rnd)
        max_diff30_rnd = max(max_diff30_rnd, d30_rnd)
        max_diff10_raw = max(max_diff10_raw, d10_raw)
        max_diff30_raw = max(max_diff30_raw, d30_raw)
        spot_rows.append({
            "sig_date": r.date, "code6": r.code6,
            "vec_sp10": round(float(r.sp10), 6), "sre_sp10": float(res["space_10d100"]), "diff10_rnd": round(d10_rnd, 8),
            "vec_sp30": round(float(r.sp30), 6), "sre_sp30": float(res["space_30d200"]), "diff30_rnd": round(d30_rnd, 8),
            "vec_trig10": bool(r.trig10), "sre_trig10": bool(res["trig10_on_sig"]),
        })
    pd.DataFrame(spot_rows).to_csv(OUT_DIR / "gate0_spotcheck_30.csv", index=False)

    # 3. Coverage check
    sub_cov = sfc[sfc["date"] >= "2021-02-01"].merge(abn_full[["date", "code6", "sp10", "sp30"]], on=["date", "code6"], how="left")
    m21 = sub_cov["date"] < "2025-01-01"
    m25 = sub_cov["date"] >= "2025-01-01"
    cov21 = float(sub_cov.loc[m21, "sp10"].notna().mean() * 100.0)
    cov25 = float(sub_cov.loc[m25, "sp10"].notna().mean() * 100.0)
    del sub_cov, sfc
    gc.collect()

    out_pq = OUT_DIR / "sfc_abn_spaces_2021_2026.parquet"
    abn_full.to_parquet(out_pq, index=False)

    gate0_res = {
        "gate": "Gate0_PIT",
        "data_as_of_date": as_of_date,
        "n_rows": int(len(abn_full)),
        "cov_21_24_pct": round(cov21, 4),
        "cov_25_26_pct": round(cov25, 4),
        "trunc_20241231_max_diff_sp10": diff_trunc10,
        "trunc_20241231_max_diff_sp30": diff_trunc30,
        "sre_parity_n": len(spot_rows),
        "sre_max_diff_sp10_rounded": round(max_diff10_rnd, 8),
        "sre_max_diff_sp30_rounded": round(max_diff30_rnd, 8),
        "sre_max_diff_sp10_vs_2dp": round(max_diff10_raw, 6),
        "sre_max_diff_sp30_vs_2dp": round(max_diff30_raw, 6),
        "pass": bool((cov21 >= 95.0) and (cov25 >= 95.0) and (diff_trunc10 <= 1e-6) and (diff_trunc30 <= 1e-6) and (max_diff10_rnd <= 1e-6) and (max_diff30_rnd <= 1e-6)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "gate0_audit.json").write_text(json.dumps(gate0_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Gate0 DONE]", json.dumps(gate0_res, ensure_ascii=False), flush=True)
    assert gate0_res["pass"], f"Gate 0 FAILED: {gate0_res}"


if __name__ == "__main__":
    main()
