#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_mother_pool.py — Build strictly causal 10cm streak>=2 mother pool + OHLC/abn cache & PIT checks."""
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
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_prewave as lp  # noqa: E402


def _build_market_maps(cal: list[str]) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, Any]]]:
    cols = ["date", "code6", "mkt", "is_st", "listed_days", "high", "pre_close", "ret", "amt_yi", "is_zt", "is_dt", "streak"]
    df = pq.read_table(lp.SFC_PQ, columns=cols).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    shsz = df[df["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    day_amt = (shsz.groupby("date")["amt_yi"].sum() / 10000.0).sort_index()
    mkt_t_map = day_amt.to_dict()
    ma20 = day_amt.rolling(20, min_periods=5).mean()
    mkt_ratio_map = (day_amt / ma20.replace(0.0, np.nan)).fillna(1.0).to_dict()

    # Causal mkt_ice_3d_max matching s44_rules_engine
    shsz = shsz.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    lim_raw = np.where(shsz["code6"].str.startswith(("300", "301", "688", "689")), 0.20, 0.10)
    zt_px = np.round(shsz["pre_close"].astype(float) * (1.0 + lim_raw), 2)
    hit_zt = (~shsz["is_st"].astype(bool)) & (shsz["listed_days"] > 5) & (shsz["high"].astype(float) >= zt_px - 0.011) & (
        (shsz["high"].astype(float) / shsz["pre_close"].astype(float).clip(lower=1e-6) - 1.0) >= (lim_raw - 0.006)
    )
    same_prev = shsz["code6"] == shsz["code6"].shift(1)
    shsz["prev_lb"] = np.where(same_prev, shsz["streak"].shift(1).fillna(0) >= 2, False)
    shsz["up_flag"] = shsz["ret"].fillna(0.0) > 0.0
    dm = shsz.groupby("date").agg(mkt_n=("code6", "count"), mkt_zt=("is_zt", "sum"), mkt_dt=("is_dt", "sum"), mkt_up=("up_flag", "sum")).sort_index()
    dm["mkt_up_ratio"] = dm["mkt_up"] / dm["mkt_n"].clip(lower=1)
    dm["mkt_prev_lb_prem"] = shsz[shsz["prev_lb"]].groupby("date")["ret"].mean()
    ice_flag = (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= dm["mkt_zt"]) | (dm["mkt_prev_lb_prem"].fillna(0.0) < -0.015)
    st_arr, cur = [], 0
    for f in ice_flag.fillna(False).astype(bool):
        cur = cur + 1 if f else 0
        st_arr.append(cur)
    dm["ice_3d_max"] = pd.Series(st_arr, index=dm.index).rolling(3, min_periods=1).max().astype(int)
    dm["adv_pct"] = dm["mkt_up_ratio"] * 100.0
    mkt_extra = {d: {"mkt_zt": int(r.mkt_zt), "mkt_dt": int(r.mkt_dt), "adv_pct": round(float(r.adv_pct), 2), "ice_3d_max": int(r.ice_3d_max)} for d, r in dm.iterrows()}
    del df, shsz
    gc.collect()
    return mkt_t_map, mkt_ratio_map, mkt_extra


def _extract_causal_events(
    df_10: pd.DataFrame, cal: list[str], imaps: dict[str, np.ndarray],
    mkt_t_map: dict[str, float], mkt_ratio_map: dict[str, float], mkt_extra: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    d2i = {d: i for i, d in enumerate(cal)}
    rows: list[dict[str, Any]] = []
    abn_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for c6, grp in df_10.groupby("code6", sort=False):
        n = len(grp)
        if n < 15:
            continue
        dts = grp["date"].tolist()
        names = grp["name"].tolist()
        is_st = grp["is_st"].fillna(False).to_numpy(bool)
        ld = grp["listed_days"].fillna(0).to_numpy(np.float64)
        ac = grp["adj_close"].fillna(0.0).to_numpy(np.float64)
        amt = grp["amt_yi"].fillna(0.0).to_numpy(np.float64)
        turn = grp["turn_pct"].fillna(0.0).to_numpy(np.float64)
        rfm = grp["real_free_mcap_yi"].fillna(0.0).to_numpy(np.float64)
        is_zt = grp["is_zt"].fillna(False).to_numpy(bool)
        is_yz = grp["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = grp["is_dt"].fillna(False).to_numpy(bool)
        stk = grp["streak"].fillna(0).to_numpy(np.int32)
        op_r = grp["open_ret"].fillna(0.0).to_numpy(np.float64)
        ret = grp["ret"].fillna(0.0).to_numpy(np.float64)
        rlet = grp["reg_letter_10d"].fillna(0).to_numpy(np.int16)
        rrisk = grp["reg_risk_10d"].fillna(0).to_numpy(np.int16)
        rhalt = grp["halt_10d"].fillna(0).to_numpy(np.int16)
        zdjk = grp["zdjk_active"].fillna(False).to_numpy(bool)
        tox = grp["tox_90d"].fillna(False).to_numpy(bool)
        mi = np.array([d2i[d] for d in dts], dtype=np.int32)

        cand_idx = np.where((stk >= 2) & is_zt & (~is_st) & (ld > 20))[0]
        if len(cand_idx) == 0:
            continue
        sp10, sp30, t10, t30, f10_a, f30_a, sp10_f3d = lp.compute_abn_full_series(dts, ac, ld, mi, imaps[str(c6)[:2]])
        abn_arrays[str(c6)] = (sp10, sp30, t10, t30, f10_a, f30_a)
        for t in cand_idx:
            sd = dts[t]
            if sd < "2021-01-20" or t >= n - 1:
                continue
            k = int(stk[t])
            s = t - k + 1
            if s < 12 or is_st[s:t + 1].any() or stk[s] != 1:
                continue
            pw = lp.classify_prewave_causal(s, is_zt, is_st, stk, ac, amt)
            if t >= 1 and is_zt[t] and pw is not None:
                me = mkt_extra.get(sd, {})
                t1_dt = dts[t + 1]
                rows.append({
                    "sig_date": sd, "t1_date": t1_dt, "code6": str(c6), "name": str(names[t]),
                    "mkt": str(grp["mkt"].iloc[t]), "streak": k,
                    "t_amt_yi": float(amt[t]), "t_turn_pct": float(turn[t]), "t_rfm_yi": float(rfm[t]),
                    "t_is_yizi": bool(is_yz[t]), "t_reg_letter": int(rlet[t]), "t_reg_risk": int(rrisk[t]),
                    "t_halt": int(rhalt[t]), "t_zdjk_sfc": bool(zdjk[t]), "t_tox_90d": bool(tox[t]),
                    "sp10_t": round(float(sp10[t]), 4), "sp30_t": round(float(sp30[t]), 4),
                    "trig10_t": bool(t10[t]), "trig30_t": bool(t30[t]),
                    "win_rel_3d": round(float(sp10_f3d[t] - sp10[t]), 4),
                    "mkt_t": round(float(mkt_t_map.get(sd, np.nan)), 4),
                    "mkt_ratio_20d": round(float(mkt_ratio_map.get(sd, 1.0)), 4),
                    "mkt_zt": int(me.get("mkt_zt", 0)), "mkt_dt": int(me.get("mkt_dt", 0)),
                    "mkt_adv_pct": float(me.get("adv_pct", 50.0)), "mkt_ice_3d": int(me.get("ice_3d_max", 0)),
                    "t1_is_st": bool(is_st[t + 1]), "t1_amt_yi": float(amt[t + 1]), "t1_turn_pct": float(turn[t + 1]),
                    "t1_open_ret": float(op_r[t + 1]), "t1_ret": float(ret[t + 1]),
                    "t1_is_zt": bool(is_zt[t + 1]), "t1_is_dt": bool(is_dt[t + 1]), "t1_is_yizi": bool(is_yz[t + 1]),
                    "t1_sp10": round(float(sp10[t + 1]), 4), "t1_sp30": round(float(sp30[t + 1]), 4),
                    "t1_trig10": bool(t10[t + 1]), "t1_trig30": bool(t30[t + 1]),
                    "t1_reg_letter": int(rlet[t + 1]), "t1_zdjk_sfc": bool(zdjk[t + 1]),
                    **pw,
                })
    return pd.DataFrame(rows), abn_arrays


def main() -> None:
    t0 = time.time()
    lp.OUT_DIR.mkdir(parents=True, exist_ok=True)
    lp.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bms, c3_px, _, _ = lp.load_indices()
    cal = sorted(c3_px.keys())
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal], dtype=np.float64) for k in ("60", "00", "30", "68")}
    mkt_t_map, mkt_ratio_map, mkt_extra = _build_market_maps(cal)

    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "is_zt", "is_yizi", "is_dt", "streak", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    df10 = pq.read_table(lp.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10"])]).to_pandas()
    df10["date"] = df10["date"].astype(str).str[:10]
    df10["code6"] = df10["code6"].astype(str).str.zfill(6)
    df10 = df10[df10["code6"].str[:2].isin(["60", "00"])].drop_duplicates(["code6", "date"], keep="last")
    df10 = df10.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    sfc_max_dt = str(df10["date"].max())
    print(f"[step0] Loaded 10cm SFC_PQ rows={len(df10):,} max_date={sfc_max_dt} in {time.time()-t0:.1f}s", flush=True)

    pool, abn_arrays = _extract_causal_events(df10, cal, imaps, mkt_t_map, mkt_ratio_map, mkt_extra)
    next_cal = {cal[i - 1]: cal[i] for i in range(1, len(cal))}
    pool["t1_is_next_td"] = pool["t1_date"] == pool["sig_date"].map(next_cal)
    pool["t1_c_gt_o"] = False
    # Enrich t1_c_gt_o and CNINFO + ZDJK strict PIT checks
    zdjk_fn = lp.load_zdjk_checker()
    cn_map = lp.cninfo_reg_10d_batch(set(pool["sig_date"]), set(pool["code6"]))
    ohlc_lu = df10.set_index(["code6", "date"])[["open", "close"]].to_dict("index")

    c_gt_o, cn_let, cn_hlt, zd_t, zd_t1 = [], [], [], [], []
    for r in pool.itertuples(index=False):
        oc = ohlc_lu.get((r.code6, r.t1_date), {})
        c_gt_o.append(bool(oc.get("close", 0.0) > oc.get("open", 0.0) > 0.0))
        cn = cn_map.get((r.sig_date, r.code6), {})
        cn_let.append(max(int(r.t_reg_letter), int(cn.get("reg_letter_10d", 0))))
        cn_hlt.append(max(int(r.t_halt), int(cn.get("halt_10d", 0))))
        zd_t.append(bool(r.t_zdjk_sfc or zdjk_fn(r.sig_date, r.t1_date, r.code6)))
        zd_t1.append(bool(r.t1_zdjk_sfc or zdjk_fn(r.sig_date, r.t1_date, r.code6)))
    pool["t1_c_gt_o"] = c_gt_o
    pool["t_reg_letter_pit"] = cn_let
    pool["t_halt_pit"] = cn_hlt
    pool["t_zdjk_pit"] = zd_t
    pool["t1_zdjk_pit"] = zd_t1
    pool["a14_t_ok"] = (~pool["t_zdjk_pit"]) & (pool["t_reg_letter_pit"] == 0) & (pool["t_halt_pit"] == 0) & (~pool["t_tox_90d"]) & (pool["sp10_t"] > 0.0) & (pool["sp30_t"] > 18.0)
    pool["a14_t1_ok"] = (~pool["t1_zdjk_pit"]) & (pool["t_reg_letter_pit"] == 0) & (pool["t1_reg_letter"] == 0) & (pool["t_halt_pit"] == 0) & (~pool["t_tox_90d"]) & (pool["t1_sp10"] > 0.0) & (pool["t1_sp30"] > 18.0)
    pool.to_parquet(lp.CACHE_DIR / "prewave_mother_pool.parquet", index=False)

    # Save OHLC + causal f10/f30/sp10/sp30 for candidate codes only (fast simulation cache)
    cand_codes = set(pool["code6"].unique())
    cand_df = df10[df10["code6"].isin(cand_codes)].copy().reset_index(drop=True)
    sp10_col, sp30_col, f10_col, f30_col = [], [], [], []
    for c6, g in cand_df.groupby("code6", sort=False):
        s10, s30, _, _, f10_a, f30_a = abn_arrays[str(c6)]
        assert len(g) == len(s10)
        sp10_col.append(s10); sp30_col.append(s30); f10_col.append(f10_a); f30_col.append(f30_a)
    cand_df["sp10"] = np.concatenate(sp10_col)
    cand_df["sp30"] = np.concatenate(sp30_col)
    cand_df["f10_idx"] = np.concatenate(f10_col)
    cand_df["f30_idx"] = np.concatenate(f30_col)
    cand_df.to_parquet(lp.CACHE_DIR / "prewave_cand_ohlc.parquet", index=False)

    # Physical truncation <= 2024-12-31 check (re-run causal extraction on data <= 2024-12-31)
    df10_cut = df10[df10["date"] <= "2024-12-31"].reset_index(drop=True)
    cal_cut = [d for d in cal if d <= "2024-12-31"]
    imaps_cut = {k: imaps[k][:len(cal_cut)] for k in imaps}
    mkt_t_cut = {d: v for d, v in mkt_t_map.items() if d <= "2024-12-31"}
    mkt_r_cut = {d: v for d, v in mkt_ratio_map.items() if d <= "2024-12-31"}
    mkt_e_cut = {d: v for d, v in mkt_extra.items() if d <= "2024-12-31"}
    pool_cut, _ = _extract_causal_events(df10_cut, cal_cut, imaps_cut, mkt_t_cut, mkt_r_cut, mkt_e_cut)
    del df10, df10_cut, cand_df
    gc.collect()

    sub_full = pool[pool["t1_date"] <= "2024-12-31"].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    sub_cut = pool_cut.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(sub_full) == len(sub_cut), f"Trunc len mismatch: {len(sub_full)} vs {len(sub_cut)}"
    max_trunc_drift = float(max(
        np.max(np.abs(sub_full["sp10_t"].to_numpy() - sub_cut["sp10_t"].to_numpy())),
        np.max(np.abs(sub_full["sp30_t"].to_numpy() - sub_cut["sp30_t"].to_numpy())),
        np.max(np.abs(sub_full["mkt_t"].to_numpy() - sub_cut["mkt_t"].to_numpy())),
    ))
    assert (sub_full["wave_class"].to_numpy() == sub_cut["wave_class"].to_numpy()).all()
    assert max_trunc_drift <= 1e-6, f"Truncation drift too large: {max_trunc_drift}"

    # Parity check against s44_rules_engine on 15 PreWave near-abn samples
    sys.path.insert(0, str(lp.SIM / "scripts"))
    import s44_rules_engine as sre  # noqa: E402
    pw_chk = pool[(pool["wave_class"] == "PreWave_1_8d") & (pool["sp10_t"] <= 15.0) & (pool["sig_date"] >= "2024-01-01")].head(15)
    max_sre_diff = 0.0
    for r in pw_chk.itertuples(index=False):
        ref = sre.compute_abn_spaces_with_reset(r.code6, r.sig_date)
        d10 = abs(round(r.sp10_t, 2) - float(ref["space_10d100"]))
        d30 = abs(round(r.sp30_t, 2) - float(ref["space_30d200"]))
        max_sre_diff = max(max_sre_diff, d10, d30)
        assert d10 <= 0.011 and d30 <= 0.011 and (r.trig10_t == ref["trig10_on_sig"]), f"SRE parity fail {r.code6} {r.sig_date}: {d10}, {d30}"

    audit = {
        "data_as_of_date": sfc_max_dt,
        "total_10cm_stk_ge2": int(len(pool)),
        "prewave_1_8d_ge2": int((pool["wave_class"] == "PreWave_1_8d").sum()),
        "prewave_1_2b_3_5b_near12_a14": int(((pool["wave_class"] == "PreWave_1_8d") & pool["pre_stk"].isin([1, 2]) & pool["streak"].between(3, 5) & (pool["sp10_t"] > 0) & (pool["sp10_t"] <= 12.0) & pool["a14_t_ok"]).sum()),
        "truncation_drift_20241231": max_trunc_drift,
        "sre_parity_max_diff": round(max_sre_diff, 6),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (lp.OUT_DIR / "step0_pit_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[step0 DONE]", json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
