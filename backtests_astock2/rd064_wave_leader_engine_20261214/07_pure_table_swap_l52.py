import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import importlib.util
import bisect
from collections import defaultdict
import gc
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
MAINLINE_PQ = DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet"
ELO_PQ = OUT_DIR / "stock_wave_elo_pit_5y.parquet"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
L51_DIR = ROOT / "sim-portfolio/l51_factor_lab"
RD061_DIR = ROOT / "sim-portfolio/backtests_astock2/rd061_tgb_theme_cross_audit_20261213"
RD064_DIR = OUT_DIR
L47_ATT1 = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
L47_W2 = ROOT / "sim-portfolio/backtests_astock2/l47_missed_wave2_sub_zsxq_5m_20261204"
L46_POL = ROOT / "sim-portfolio/backtests_astock2/l46_pol_rerank_and_t2_branch_entry_20261204"
L46_FIN = ROOT / "sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204"
W10_DIR = ROOT / "sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203"
SCRIPTS_DIR = ROOT / "sim-portfolio/scripts"
RES_CACHE = ROOT / "sim-portfolio/backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"

for _p in (L50_DIR, L51_DIR, RD061_DIR, L47_ATT1, SEESAW_DIR, L47_W2, L46_POL, L46_FIN, W10_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import l51_lab_core as core  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import l52_tgb_bridge as brg  # noqa: E402
_apl_spec = importlib.util.spec_from_file_location("l47_attn_pit_lib", str(L47_ATT1 / "attention_pit_lib.py"))
apl = importlib.util.module_from_spec(_apl_spec)
_apl_spec.loader.exec_module(apl)
import run_block1_l47_joint as rb1  # noqa: E402
import l47_common as c2  # noqa: E402
import stage2_schemes as s2s  # noqa: E402
import step2_stage2_merged_l47 as s2m  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
from l43_common import B1_SPEC, compute_daily_max_nonclx_sc, compute_row_sw2_flags, prepare_l41_extras, score_l41_scheme  # noqa: E402
from l44_common import _row_pct_rank  # noqa: E402
from l46_w1_common import build_row_maps  # noqa: E402
from w10_common import load_parquet_sharded, CACHE_DIR as W10_CACHE  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402
import update_mainline_reflexivity_table2 as umrt2  # noqa: E402

L52_FULL_END = "2026-12-02"
TRUNC24 = "2024-12-31"
L52_PARITY = {
    "nDays": 254, "EW_FU_30": 121.99, "EW_FU_80": 80.28,
    "EW_FU_120": 57.46, "2S_FU_30": 69.54,
    "Act1S_FU_30": 552.88, "Act1S_Ex3": 190.54, "OOS26_1S_30": 4.85,
}
L1_TO_US_SEC = {
    "ML_OVERSEAS_AI_COMPUTE": "AI硬件/光模块",
    "ML_DOMESTIC_AI_HUAWEI": "半导体设备芯片", "ML_MEMORY_DOMESTIC_IC": "半导体设备芯片", "ML_SEMI_EQUIP_MAT_PACK": "半导体设备芯片",
    "ML_DEEPSEEK_AI_APP": "算力租赁/AI云", "ML_QUANTUM_CYBERSEC": "算力租赁/AI云",
    "ML_HUMANOID_ROBOT": "机器人/智驾", "ML_AUTO_EV_AD": "机器人/智驾",
    "ML_COMMERCIAL_SPACE": "商业航天/军工", "ML_LOW_ALTITUDE_EVTOL": "商业航天/军工", "ML_DEFENSE_MILITARY": "商业航天/军工",
    "ML_INNOVATIVE_PHARMA_CXO": "医药/创新药", "ML_MEDTECH_AI_BCI": "医药/创新药",
    "ML_GOLD_PRECIOUS": "有色黄金", "ML_COPPER_ALUMINUM": "有色黄金", "ML_RAREEARTH_MINOR_METAL": "有色黄金",
    "ML_CONSUMER_ELEC_AI_EDGE": "消费电子/XR",
    "ML_NUCLEAR_FUSION": "电力/核电电网", "ML_SOLAR_WIND": "电力/核电电网",
    "ML_STORAGE_GRID_EXPORT": "电力/核电电网", "ML_SOLID_LITHIUM_BATTERY": "电力/核电电网",
}


def build_stock_base_mats(px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly PIT <= cutoff (T, N) stock matrices matching L5.2 & Table-2 formulas."""
    t0 = time.time()
    cal = px["dates"]
    T = int(np.searchsorted(cal, cutoff, side="right"))
    cal = cal[:T]
    N = int(px["N"])
    d2i = {str(d): i for i, d in enumerate(cal)}
    c2m = px["c2m"]
    ht, is_st = px["ht"][:T], px["is_st"][:T]
    ao, ah, al, ac, pac = px["ao"][:T], px["ah"][:T], px["al"][:T], px["ac_ff"][:T], px["pac"][:T]
    amt_yi = px["amt_yi"][:T].astype(np.float64)
    is_20 = px["board_id"] >= 2
    lim_vec = np.where(is_20, 0.20, 0.10)[None, :].astype(np.float64)

    ret1_m = np.full((T, N), np.nan, dtype=np.float32)
    ret20_m = np.full((T, N), np.nan, dtype=np.float32)
    list_ok = np.zeros((T, N), dtype=bool)
    is_early_seal = np.zeros((T, N), dtype=bool)
    is_consec_zt = np.zeros((T, N), dtype=bool)
    lhb_inst_net_yi = np.zeros((T, N), dtype=np.float64)
    mg_net_yi = np.zeros((T, N), dtype=np.float64)
    mg_avail = np.zeros(T, dtype=bool)
    reg_5d_mat = np.zeros((T, N), dtype=np.int32)
    sf_cols = ["date", "code6", "listed_days", "ret", "ret_20d", "is_zt", "first_seal_hhmm", "streak", "lhb_inst_net_yi", "rzjme_yi", "reg_risk_10d"]
    sf = pd.read_parquet(FS_DIR / "stock_flow_chip_pit.parquet", columns=sf_cols, filters=[("date", "<=", cutoff)])
    sf["ds"] = sf["date"].astype(str).str[:10]
    sf = sf[(sf["ds"] >= "2021-01-04") & (sf["ds"] <= cutoff)].copy()
    sf["ti"] = sf["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
    sf["jj"] = sf["code6"].astype(str).str.zfill(6).map(c2m).fillna(-1).to_numpy(np.int32)
    sf = sf[(sf["ti"] >= 0) & (sf["jj"] >= 0)]
    ti, jj = sf["ti"].to_numpy(np.int32), sf["jj"].to_numpy(np.int32)
    ret1_m[ti, jj] = pd.to_numeric(sf["ret"], errors="coerce").to_numpy(np.float32)
    ret20_m[ti, jj] = pd.to_numeric(sf["ret_20d"], errors="coerce").to_numpy(np.float32)
    list_ok[ti, jj] = sf["listed_days"].fillna(0).to_numpy(np.float32) >= 20.0
    is_early_seal[ti, jj] = sf["first_seal_hhmm"].astype(str).le("10:00").to_numpy() & sf["is_zt"].fillna(False).to_numpy(bool)
    is_consec_zt[ti, jj] = sf["streak"].fillna(0).to_numpy(np.int16) >= 2
    lhb_inst_net_yi[ti, jj] = sf["lhb_inst_net_yi"].fillna(0.0).to_numpy(np.float64)
    rz = pd.to_numeric(sf["rzjme_yi"], errors="coerce").to_numpy(np.float64)
    ok_rz = np.isfinite(rz)
    mg_net_yi[ti[ok_rz], jj[ok_rz]] = rz[ok_rz]
    mg_avail[np.unique(ti[ok_rz])] = True
    reg_5d_mat[ti, jj] = sf["reg_risk_10d"].fillna(0).to_numpy(np.int32)
    del sf, rz

    # Volume MA5 strictly <= cutoff (preload 2020-12-15 for Jan 2021 warmup)
    t2m = px["t2m"]
    vol_all = np.zeros((T + 20, N), dtype=np.float64)
    pre_cal = []
    for pq_p in (DATA_DIR / "cn_hk_price_db/a_daily.parquet", DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"):
        if not pq_p.exists():
            continue
        ad = ds.dataset(pq_p).scanner(
            columns=["date", "ticker", "volume"],
            filter=(ds.field("date") >= pd.Timestamp("2020-12-01")) & (ds.field("date") <= pd.Timestamp(cutoff)),
        ).to_table().to_pandas()
        ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
        ad["jj"] = ad["ticker"].astype(str).map(t2m).fillna(-1).to_numpy(np.int32)
        ad = ad[ad["jj"] >= 0]
        if not pre_cal:
            pre_cal = sorted({d for d in ad["ds"].unique() if d < "2021-01-04"})[-20:]
        pd_map = {d: idx for idx, d in enumerate(pre_cal)}
        n_pre = len(pre_cal)
        p_ti = ad["ds"].map(lambda d: pd_map[d] if d in pd_map else (n_pre + d2i[d] if d in d2i else -1)).to_numpy(np.int32)
        ok_a = (p_ti >= 0) & (ad["volume"].fillna(0).to_numpy(np.float64) > 0)
        vol_all[p_ti[ok_a], ad["jj"].to_numpy(np.int32)[ok_a]] = ad["volume"].to_numpy(np.float64)[ok_a]
    n_pre = len(pre_cal)
    v_ht = vol_all > 0
    cs_v = np.cumsum(vol_all, axis=0)
    cs_c = np.cumsum(v_ht.astype(np.int32), axis=0)
    vol = vol_all[n_pre : n_pre + T]
    vol_ma5 = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        idx = n_pre + t
        if idx >= 1:
            lo = max(0, idx - 6)
            vc = cs_c[idx - 1] - (cs_c[lo] if idx >= 6 else 0)
            vs = cs_v[idx - 1] - (cs_v[lo] if idx >= 6 else 0.0)
            m = vc >= 3
            vol_ma5[t, m] = vs[m] / vc[m]
    del vol_all, cs_v, cs_c

    # Open returns, ZT, spread mats, and stock-level IR/Broker counts (all <= cutoff)
    with np.errstate(divide="ignore", invalid="ignore"):
        op_pct = np.where(ht & (~is_st) & np.isfinite(ao) & (ao > 0) & np.isfinite(pac) & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float64)
        r20_ac = np.full((T, N), np.nan, dtype=np.float32)
        ac_c = np.where(ht & (ac > 0), ac, np.nan)
        r20_ac[20:] = ac_c[20:] / np.maximum(ac_c[:-20], 1e-6) - 1.0
    valid_px = ht & (~is_st) & list_ok & np.isfinite(ret1_m)
    r1_f = np.nan_to_num(ret1_m, nan=0.0).astype(np.float64)
    mkt_amt_yi = np.maximum(np.where(ht & (~is_st), amt_yi, 0.0).sum(axis=1), 100.0)
    abps_m = (amt_yi / mkt_amt_yi[:, None] * 1e4).astype(np.float32)
    vp_cnt = valid_px.sum(axis=1)
    mkt_ew_1d = np.where(vp_cnt > 0, np.where(valid_px, r1_f, 0.0).sum(axis=1) / np.maximum(vp_cnt, 1), 0.0)
    is_zt = px["is_zt"][:T] & (~is_st)
    is_yizi_up = is_zt & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & np.isfinite(op_pct) & (op_pct >= lim_vec - 0.004)
    tot_amt_mat = np.where(ht & (~is_st), amt_yi, 0.0)
    zt_amt_mat = np.where(is_zt, tot_amt_mat, 0.0)
    up_amt_mat = np.where(valid_px & (r1_f >= 0.02) & np.isfinite(vol_ma5) & (vol > vol_ma5), amt_yi, 0.0)
    dn_amt_mat = np.where(valid_px & (r1_f <= -0.02) & np.isfinite(vol_ma5) & (vol > vol_ma5), amt_yi, 0.0)
    rup_amt_mat = np.where(valid_px & ((r1_f - mkt_ew_1d[:, None]) >= 0.015) & np.isfinite(vol_ma5) & (vol > vol_ma5), amt_yi, 0.0)
    rdn_amt_mat = np.where(valid_px & ((r1_f - mkt_ew_1d[:, None]) <= -0.015) & np.isfinite(vol_ma5) & (vol > vol_ma5), amt_yi, 0.0)
    is_big_up = valid_px & (amt_yi >= 15.0) & (r1_f >= 0.03)
    is_big_dn = valid_px & (amt_yi >= 15.0) & (r1_f <= -0.03)
    is_20_elastic = ht & (~is_st) & is_20[None, :] & ((r1_f >= 0.10) | is_zt)
    is_inst_buy = lhb_inst_net_yi > 0.0
    is_beacon_08 = is_20[None, :] & is_zt & (lhb_inst_net_yi >= 0.8)
    is_beacon_05 = is_20[None, :] & is_zt & (lhb_inst_net_yi >= 0.5)
    strong_any = (valid_px & (r1_f >= 0.05) & np.isfinite(vol_ma5) & (vol >= 1.3 * vol_ma5)) | is_zt
    cs_st = np.cumsum(strong_any.astype(np.int32), axis=0)
    strong_5d = np.zeros((T, N), dtype=np.int32)
    for t in range(T):
        strong_5d[t] = cs_st[t] - (cs_st[t - 5] if t >= 5 else 0)
    was_sp = np.zeros((T, N), dtype=bool)
    was_sp[5:] = strong_any[:-5]
    is_new_strong_5d = (strong_5d > 0) & (~was_sp)
    ew_r1_mkt = np.array([float(np.mean(r1_f[t, ht[t] & (~is_st[t])])) if (ht[t] & (~is_st[t])).any() else 0.0 for t in range(T)], dtype=np.float32)

    # Stock-level IR QA (mode=ro) & Broker Reports (strictly <= cutoff)
    cal_l = [str(d) for d in cal]
    ir_stk = np.zeros((T, N), dtype=np.float32)
    con_ir = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_ir_qa_5y_pit.db'}?mode=ro", uri=True)
    for sc, pdt in con_ir.execute("SELECT sec_code, pub_datetime_cst FROM ir_qa WHERE substr(pub_datetime_cst, 1, 10) >= '2020-12-20' AND substr(pub_datetime_cst, 1, 10) <= ?", (cutoff,)):
        j = c2m.get(str(sc or "").zfill(6))
        if j is None:
            continue
        ps = str(pdt or "")
        dp, tp = ps[:10], ps[11:19] or "00:00:00"
        pl = bisect.bisect_left(cal_l, dp)
        pr = bisect.bisect_right(cal_l, dp)
        ei = pl if (pl < T and cal_l[pl] == dp and tp < "15:00:00") else pr
        if 0 <= ei < T:
            ir_stk[ei, j] += 1.0
    con_ir.close()

    br_stk = np.zeros((T, N), dtype=np.float32)
    bk_df = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code"], filters=[("publish_date", "<=", cutoff)])
    bk_df["ds"] = bk_df["publish_date"].astype(str).str[:10]
    bk_df = bk_df[bk_df["ds"] >= "2020-12-20"]
    bk_df["jj"] = bk_df["code"].astype(str).str[:6].str.zfill(6).map(c2m).fillna(-1).to_numpy(np.int32)
    bk_df = bk_df[bk_df["jj"] >= 0]
    for pdt, jv in zip(bk_df["ds"], bk_df["jj"]):
        ei = bisect.bisect_left(cal_l, pdt)
        if 0 <= ei < T:
            br_stk[ei, int(jv)] += 1.0
    del bk_df

    # US sector daily returns (< cutoff)
    import theme_engine_v1_pit as te  # noqa: E402
    us_tks = sorted({t for lst in te.US_SECTOR_BASKETS.values() for t in lst})
    us_df = ds.dataset(DATA_DIR / "us_price_db/all_daily.parquet").scanner(
        columns=["date", "ticker", "adj_close"],
        filter=ds.field("ticker").isin(us_tks) & (ds.field("date") >= pd.Timestamp("2020-12-01")) & (ds.field("date") <= pd.Timestamp(cutoff)),
    ).to_table().to_pandas()
    us_df["dt"] = pd.to_datetime(us_df["date"]).dt.strftime("%Y-%m-%d")
    us_df = us_df[us_df["dt"] < cutoff].sort_values(["ticker", "dt"])
    us_df["ret"] = us_df.groupby("ticker")["adj_close"].pct_change()
    us_sec_daily = {sec: {str(k): float(v) for k, v in us_df[us_df["ticker"].isin(lst)].dropna(subset=["ret"]).groupby("dt")["ret"].mean().to_dict().items()} for sec, lst in te.US_SECTOR_BASKETS.items()}
    us_dates = sorted({d for mp in us_sec_daily.values() for d in mp})

    print(f"[StockBaseMats] Built (T={T}, N={N}) in {time.time()-t0:.2f}s (cutoff={cutoff})")
    return {
        "T": T, "N": N, "cal": cal, "cal_l": cal_l, "d2i": d2i, "c2m": c2m,
        "ht": ht, "is_st": is_st, "valid_px": valid_px, "is_20": is_20,
        "ret1_m": np.nan_to_num(ret1_m, nan=0.0).astype(np.float32), "ret20_m": np.nan_to_num(ret20_m, nan=0.0).astype(np.float32),
        "r20_ac": r20_ac, "abps_m": abps_m, "ew_r1_mkt": ew_r1_mkt, "mkt_amt_yi": mkt_amt_yi, "mkt_ew_1d": mkt_ew_1d,
        "op_pct": op_pct, "op_zt": (ht & (~is_st) & np.isfinite(op_pct) & np.where(is_20[None, :], op_pct >= 0.195, op_pct >= 0.096)),
        "zt_clean": ht & (~is_st) & is_zt,
        "tot_amt": tot_amt_mat, "zt_amt": zt_amt_mat, "mkt_zt_amt": zt_amt_mat.sum(axis=1),
        "up_amt": up_amt_mat, "dn_amt": dn_amt_mat, "rup_amt": rup_amt_mat, "rdn_amt": rdn_amt_mat,
        "big_up": is_big_up, "big_dn": is_big_dn, "is_zt": is_zt, "el20": is_20_elastic,
        "early_seal": is_early_seal, "consec_zt": is_consec_zt, "inst_buy": is_inst_buy, "lhb_inst_net": lhb_inst_net_yi,
        "bcn08": is_beacon_08, "bcn05": is_beacon_05, "mg_net": mg_net_yi, "mg_avail": mg_avail,
        "reg_5d": reg_5d_mat, "new_strong_5d": is_new_strong_5d, "ir_stk": ir_stk, "br_stk": br_stk,
        "us_sec_daily": us_sec_daily, "us_dates": us_dates,
    }


def build_pit_track_maps(mats: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly PIT backward-lookup (as_of_date < sig_date <= cutoff) 82 L2, 32 L1 & Wave-Elo active masks."""
    T, N, cal, c2m = mats["T"], mats["N"], mats["cal"], mats["c2m"]
    pit = pd.read_parquet(MAINLINE_PQ, columns=["as_of_date", "code6", "l1_id", "l1_name", "l2_id", "l2_name", "stock_ml_rank", "core_tier"])
    pit["code6"] = pit["code6"].astype(str).str.zfill(6)
    pit = pit[~pit["code6"].str.startswith(("4", "8", "92"))]
    pit = pit[(pit["as_of_date"].astype(str) <= cutoff) & (pit["stock_ml_rank"] <= 2)].copy()
    pit["jj"] = pit["code6"].map(c2m).fillna(-1).to_numpy(np.int32)
    pit = pit[pit["jj"] >= 0].copy()

    l2_ids = sorted(pit["l2_id"].unique().tolist())
    l1_ids = sorted(pit["l1_id"].unique().tolist())
    l2_to_k = {x: i for i, x in enumerate(l2_ids)}
    l1_to_k = {x: i for i, x in enumerate(l1_ids)}
    pit["k2"] = pit["l2_id"].map(l2_to_k).to_numpy(np.int16)
    pit["k1"] = pit["l1_id"].map(l1_to_k).to_numpy(np.int16)

    l2_pri = np.full((T, N), -1, dtype=np.int16)
    l1_pri = np.full((T, N), -1, dtype=np.int16)
    l2_mlo = np.zeros((T, N), dtype=np.uint64)
    l2_mhi = np.zeros((T, N), dtype=np.uint64)
    l1_mask = np.zeros((T, N), dtype=np.uint64)
    tier_map = {"T1_双硬核核心": 1, "T2_中军与新切活票": 2, "T3_弱共振慢票": 3, "T4_边缘观察": 4}
    pit["t_num"] = pit["core_tier"].map(tier_map).fillna(3).to_numpy(np.int8)
    ml_tier = np.full((T, N), 3, dtype=np.int8)

    snaps = sorted(pit["as_of_date"].unique().tolist())
    cal_str = [str(d) for d in cal]
    for si, t_m in enumerate(snaps):
        t_next = snaps[si + 1] if si + 1 < len(snaps) else "9999-99-99"
        d_idxs = [i for i, d in enumerate(cal_str) if t_m < d <= t_next]
        if not d_idxs:
            continue
        i0, i1 = d_idxs[0], d_idxs[-1] + 1
        sub = pit[pit["as_of_date"] == t_m]
        s1 = sub[sub["stock_ml_rank"] == 1]
        j1 = s1["jj"].to_numpy(np.int32)
        l2_pri[i0:i1, j1] = s1["k2"].to_numpy(np.int16)[:, None].T
        l1_pri[i0:i1, j1] = s1["k1"].to_numpy(np.int16)[:, None].T
        ml_tier[i0:i1, j1] = s1["t_num"].to_numpy(np.int8)[:, None].T
        for r in sub.itertuples(index=False):
            k2v, k1v, jv = int(r.k2), int(r.k1), int(r.jj)
            l1_mask[i0:i1, jv] |= np.uint64(1) << np.uint64(k1v)
            if k2v < 64:
                l2_mlo[i0:i1, jv] |= np.uint64(1) << np.uint64(k2v)
            else:
                l2_mhi[i0:i1, jv] |= np.uint64(1) << np.uint64(k2v - 64)

    # Strictly PIT Wave-Elo active-member masks (as_of_date < sig_date <= cutoff)
    elo = pd.read_parquet(ELO_PQ, columns=["as_of_date", "code6", "core_tier", "miss_streak", "defected_flag"])
    elo["code6"] = elo["code6"].astype(str).str.zfill(6)
    elo = elo[(elo["as_of_date"].astype(str) <= cutoff) & (~elo["code6"].str.startswith(("4", "8", "92")))].copy()
    elo["jj"] = elo["code6"].map(c2m).fillna(-1).to_numpy(np.int32)
    elo = elo[elo["jj"] >= 0].sort_values(["as_of_date", "jj"], kind="mergesort").drop_duplicates(["as_of_date", "jj"], keep="last")
    elo["t_num"] = elo["core_tier"].map(tier_map).fillna(3).to_numpy(np.int8)
    elo["ms"] = elo["miss_streak"].fillna(0).to_numpy(np.int16)
    elo["df_f"] = elo["defected_flag"].fillna(False).to_numpy(bool)

    elo_tier = ml_tier.copy()
    elo_miss = np.zeros((T, N), dtype=np.int16)
    elo_def = np.zeros((T, N), dtype=bool)
    e_snaps = sorted(elo["as_of_date"].unique().tolist())
    e_grp = {dt: g for dt, g in elo.groupby("as_of_date", sort=False)}
    cur_t = np.full(N, 3, dtype=np.int8)
    cur_m = np.zeros(N, dtype=np.int16)
    cur_d = np.zeros(N, dtype=bool)
    e_ptr = 0
    for ti, d in enumerate(cal_str):
        while e_ptr < len(e_snaps) and e_snaps[e_ptr] < d:
            g = e_grp[e_snaps[e_ptr]]
            jg = g["jj"].to_numpy(np.int32)
            cur_t[jg] = g["t_num"].to_numpy(np.int8)
            cur_m[jg] = g["ms"].to_numpy(np.int16)
            cur_d[jg] = g["df_f"].to_numpy(bool)
            e_ptr += 1
        elo_tier[ti] = cur_t
        elo_miss[ti] = cur_m
        elo_def[ti] = cur_d

    return {
        "l2_ids": l2_ids, "l1_ids": l1_ids, "l2_to_k": l2_to_k, "l1_to_k": l1_to_k,
        "l2_pri": l2_pri, "l1_pri": l1_pri, "l2_mlo": l2_mlo, "l2_mhi": l2_mhi, "l1_mask": l1_mask,
        "active_ex_t4_m2": (elo_tier <= 3) & (elo_miss < 2),
        "active_t12_only": (elo_tier <= 2),
        "active_t12_clean": (elo_tier <= 2) & (elo_miss < 2) & (~elo_def),
    }


def _rank_pct_1d(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    if n < 2:
        return np.full(n, 0.5, dtype=np.float32)
    return pd.Series(arr).rank(pct=True).to_numpy(np.float32)


def compute_track_daily_matrices(
    mats: dict[str, Any],
    K: int,
    stock_k: np.ndarray | None = None,
    mask_lo: np.ndarray | None = None,
    mask_hi: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    us_secs: list[str | None] | None = None,
    unk_k: int = -1,
    fl_cnt: np.ndarray | None = None,
    fl_av: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact L5.2 & Table-2 daily matrices for ANY track membership table (single or multi-label)."""
    T, N = mats["T"], mats["N"]
    ht, is_st, valid_px = mats["ht"], mats["is_st"], mats["valid_px"]
    r1_m, r20_m, r20_ac = mats["ret1_m"], mats["ret20_m"], mats["r20_ac"]
    act_ok = np.ones((T, N), dtype=bool) if active_mask is None else active_mask

    # 1. Exact L5.2 dim3 daily sector return/dd120/pct_r20 + intra-sector ranks (l50_feature_builders.py)
    tr_r1 = np.zeros((T, K), dtype=np.float32)
    tr_n = np.zeros((T, K), dtype=np.int16)
    intra_r1 = np.full((T, N), 0.5, dtype=np.float32)
    intra_r20 = np.full((T, N), 0.5, dtype=np.float32)
    if stock_k is not None:
        for t in range(T):
            js_all = np.flatnonzero(ht[t] & (~is_st[t]))
            s_all = stock_k[t, js_all]
            va = (s_all >= 0) & (s_all < K)
            if va.any():
                sv_a = s_all[va]
                cnt_a = np.bincount(sv_a, minlength=K)
                for sid in np.flatnonzero(cnt_a >= 2):
                    ms = js_all[va][sv_a == sid]
                    intra_r1[t, ms] = _rank_pct_1d(r1_m[t, ms])
                    intra_r20[t, ms] = _rank_pct_1d(r20_m[t, ms])
            js_idx = np.flatnonzero(ht[t] & (~is_st[t]) & act_ok[t])
            s_idx = stock_k[t, js_idx]
            vi = (s_idx >= 0) & (s_idx < K)
            if vi.any():
                sv_i = s_idx[vi]
                cnt_i = np.bincount(sv_i, minlength=K)
                tr_n[t] = cnt_i
                tr_r1[t] = np.where(cnt_i > 0, np.bincount(sv_i, weights=r1_m[t, js_idx[vi]], minlength=K) / np.maximum(cnt_i, 1), 0.0)
    tr_r5 = pd.DataFrame(1.0 + tr_r1).rolling(5, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    tr_r20 = pd.DataFrame(1.0 + tr_r1).rolling(20, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    tr_idx = np.cumprod(1.0 + tr_r1.astype(np.float64), axis=0)
    tr_dd120 = (tr_idx / pd.DataFrame(tr_idx).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    tr_pct_r20 = np.full((T, K), 0.5, dtype=np.float32)
    for t in range(T):
        ok_k = np.flatnonzero((tr_n[t] >= 5) & (np.arange(K) != unk_k))
        if len(ok_k) >= 5:
            tr_pct_r20[t, ok_k] = _rank_pct_1d(tr_r20[t, ok_k])

    # 2. Exact Table-2 daily aggregation (update_mainline_reflexivity_table2.py)
    keys_f = ("amt_yi", "zt_amt_yi", "up_amt_yi", "dn_amt_yi", "rup_amt_yi", "rdn_amt_yi", "lhb_inst_net_yi", "mg_net_yi")
    keys_i = ("n_const", "big_up_cnt", "big_dn_cnt", "zt_cnt", "el20_cnt", "early_seal_cnt", "consec_zt_cnt", "lhb_inst_cnt", "beacon08_cnt", "beacon05_cnt", "reg_5d_cnt", "new_strong_5d")
    agg: dict[str, np.ndarray] = {k: np.zeros((T, K), dtype=np.float64) for k in keys_f}
    agg.update({k: np.zeros((T, K), dtype=np.int32) for k in keys_i})
    agg["ew_ret1"] = np.full((T, K), np.nan, dtype=np.float64)
    ir_cnt = np.zeros((T, K), dtype=np.float64)
    br_cnt = np.zeros((T, K), dtype=np.float64)
    sub_r20_buw = np.full((T, K), np.nan, dtype=np.float32)
    open_mean = np.zeros((T, K), dtype=np.float32)
    open_zt = np.zeros((T, K), dtype=np.float32)
    base_op_ok = ht & (~is_st) & np.isfinite(mats["op_pct"])
    r1_d = r1_m.astype(np.float64)

    if stock_k is not None:
        for t in range(T):
            w = stock_k[t]
            m_w = (w >= 0) & (w < K) & act_ok[t]
            if m_w.any():
                m_vp = m_w & valid_px[t]
                ws = w[m_vp]
                cnt = np.bincount(ws, minlength=K)
                agg["n_const"][t] = cnt
                for ak, mat in (
                    ("amt_yi", mats["tot_amt"]), ("zt_amt_yi", mats["zt_amt"]), ("up_amt_yi", mats["up_amt"]),
                    ("dn_amt_yi", mats["dn_amt"]), ("rup_amt_yi", mats["rup_amt"]), ("rdn_amt_yi", mats["rdn_amt"]),
                    ("lhb_inst_net_yi", mats["lhb_inst_net"]), ("big_up_cnt", mats["big_up"]), ("big_dn_cnt", mats["big_dn"]),
                    ("zt_cnt", mats["is_zt"]), ("el20_cnt", mats["el20"]), ("early_seal_cnt", mats["early_seal"]),
                    ("consec_zt_cnt", mats["consec_zt"]), ("lhb_inst_cnt", mats["inst_buy"]),
                    ("beacon08_cnt", mats["bcn08"]), ("beacon05_cnt", mats["bcn05"]),
                    ("reg_5d_cnt", mats["reg_5d"] > 0), ("new_strong_5d", mats["new_strong_5d"]),
                ):
                    agg[ak][t] = np.bincount(w[m_w], weights=mat[t, m_w], minlength=K)
                if mats["mg_avail"][t]:
                    agg["mg_net_yi"][t] = np.bincount(w[m_w], weights=mats["mg_net"][t, m_w], minlength=K)
                ir_cnt[t] = np.bincount(w[m_w], weights=mats["ir_stk"][t, m_w], minlength=K)
                br_cnt[t] = np.bincount(w[m_w], weights=mats["br_stk"][t, m_w], minlength=K)
                ok_c = cnt > 0
                agg["ew_ret1"][t, ok_c] = np.bincount(ws, weights=r1_d[t, m_vp], minlength=K)[ok_c] / cnt[ok_c]
                m20 = m_w & ht[t] & (~is_st[t]) & np.isfinite(r20_ac[t])
                if m20.any():
                    c20 = np.bincount(w[m20], minlength=K)
                    s20 = np.bincount(w[m20], weights=r20_ac[t, m20], minlength=K)
                    ok20 = c20 >= 3
                    sub_r20_buw[t, ok20] = s20[ok20] / c20[ok20]
            if t >= 1:
                wp = stock_k[t - 1]
                mv = (wp >= 0) & (wp < K) & (wp != unk_k) & base_op_ok[t] & act_ok[t - 1]
                if mv.any():
                    kv = wp[mv]
                    co = np.bincount(kv, minlength=K)
                    open_mean[t] = np.where(co >= 3, np.bincount(kv, weights=np.nan_to_num(mats["op_pct"][t, mv], nan=0.0), minlength=K) / np.maximum(co, 1), 0.0)
                    open_zt[t] = np.bincount(kv, weights=mats["op_zt"][t, mv].astype(np.float64), minlength=K)
    else:
        for si in range(K):
            mem_raw = ((mask_lo & (np.uint64(1) << np.uint64(si))) != 0) if si < 64 else ((mask_hi & (np.uint64(1) << np.uint64(si - 64))) != 0)
            mem = mem_raw & act_ok
            m_vp = mem & valid_px
            cnt = m_vp.sum(axis=1)
            agg["n_const"][:, si] = cnt
            for ak, mat in (
                ("amt_yi", mats["tot_amt"]), ("zt_amt_yi", mats["zt_amt"]), ("up_amt_yi", mats["up_amt"]),
                ("dn_amt_yi", mats["dn_amt"]), ("rup_amt_yi", mats["rup_amt"]), ("rdn_amt_yi", mats["rdn_amt"]),
                ("lhb_inst_net_yi", mats["lhb_inst_net"]),
            ):
                agg[ak][:, si] = (mat * mem).sum(axis=1)
            for ak, mat in (
                ("big_up_cnt", mats["big_up"]), ("big_dn_cnt", mats["big_dn"]), ("zt_cnt", mats["is_zt"]),
                ("el20_cnt", mats["el20"]), ("early_seal_cnt", mats["early_seal"]), ("consec_zt_cnt", mats["consec_zt"]),
                ("lhb_inst_cnt", mats["inst_buy"]), ("beacon08_cnt", mats["bcn08"]), ("beacon05_cnt", mats["bcn05"]),
                ("reg_5d_cnt", mats["reg_5d"] > 0), ("new_strong_5d", mats["new_strong_5d"]),
            ):
                agg[ak][:, si] = (mat & mem).sum(axis=1)
            agg["mg_net_yi"][:, si] = np.where(mats["mg_avail"], (mats["mg_net"] * mem).sum(axis=1), 0.0)
            ir_cnt[:, si] = (mats["ir_stk"] * mem).sum(axis=1)
            br_cnt[:, si] = (mats["br_stk"] * mem).sum(axis=1)
            ok_c = cnt > 0
            agg["ew_ret1"][ok_c, si] = np.where(m_vp, r1_d, 0.0).sum(axis=1)[ok_c] / cnt[ok_c]
            m20 = mem & ht & (~is_st) & np.isfinite(r20_ac)
            c20 = m20.sum(axis=1)
            ok20 = c20 >= 3
            sub_r20_buw[ok20, si] = np.where(m20[ok20], r20_ac[ok20], 0.0).sum(axis=1) / c20[ok20]
            ms_o = base_op_ok[1:] & mem[:-1]
            co = ms_o.sum(axis=1)
            open_mean[1:, si] = np.where(co >= 3, np.where(ms_o, np.nan_to_num(mats["op_pct"][1:], nan=0.0), 0.0).sum(axis=1) / np.maximum(co, 1), 0.0)
            open_zt[1:, si] = (ms_o & mats["op_zt"][1:]).sum(axis=1)

    # 3. Exact update_mainline_reflexivity_table2.py finalize_layer + score_panel_all_tracks
    all_true = np.ones(T, dtype=bool)
    amt = agg["amt_yi"]
    mkt_a = np.maximum(mats["mkt_amt_yi"][:, None], 1.0)
    amt_sh = amt / mkt_a
    amt_sh_1d_chg = np.zeros_like(amt_sh); amt_sh_1d_chg[1:] = amt_sh[1:] - amt_sh[:-1]
    amt_sh_2d = umrt2._rolling_mean(amt_sh, all_true, 2, 1)
    amt_sh_p5 = np.full_like(amt_sh, np.nan); amt_sh_p5[2:] = umrt2._rolling_mean(amt_sh, all_true, 5, 2)[:-2]
    amt_sh_2d_chg = np.where(np.isfinite(amt_sh_2d) & np.isfinite(amt_sh_p5), amt_sh_2d - amt_sh_p5, amt_sh_1d_chg)
    amt_20d_prior = np.full_like(amt, np.nan); amt_20d_prior[1:] = umrt2._rolling_mean(amt, all_true, 20, 5)[:-1]
    amt_surge_20d = np.where(amt_20d_prior > 0.1, amt / np.maximum(amt_20d_prior, 0.1), 1.0)
    sp_yi = agg["up_amt_yi"] - agg["dn_amt_yi"]
    sp_ratio = np.where(amt > 0.1, sp_yi / np.maximum(amt, 0.1), 0.0)
    sp_2d_yi = sp_yi.copy(); sp_2d_yi[1:] += sp_yi[:-1]
    amt_2d = amt.copy(); amt_2d[1:] += amt[:-1]
    sp_ratio_2d = np.where(amt_2d > 0.2, sp_2d_yi / np.maximum(amt_2d, 0.2), 0.0)
    rsp_yi = agg["rup_amt_yi"] - agg["rdn_amt_yi"]
    rsp_ratio = np.where(amt > 0.1, rsp_yi / np.maximum(amt, 0.1), 0.0)
    rsp_2d_yi = rsp_yi.copy(); rsp_2d_yi[1:] += rsp_yi[:-1]
    rsp_ratio_2d = np.where(amt_2d > 0.2, rsp_2d_yi / np.maximum(amt_2d, 0.2), 0.0)
    big_core_net = (agg["big_up_cnt"] - agg["big_dn_cnt"]).astype(np.int32)
    big_core_up_2d = agg["big_up_cnt"].copy(); big_core_up_2d[1:] += agg["big_up_cnt"][:-1]
    zt_2d = agg["zt_cnt"].copy(); zt_2d[1:] += agg["zt_cnt"][:-1]
    el20_2d = agg["el20_cnt"].copy(); el20_2d[1:] += agg["el20_cnt"][:-1]
    early_2d = agg["early_seal_cnt"].copy(); early_2d[1:] += agg["early_seal_cnt"][:-1]
    consec_2d = agg["consec_zt_cnt"].copy(); consec_2d[1:] += agg["consec_zt_cnt"][:-1]
    early_seal_ratio_2d = np.where(zt_2d > 0, early_2d / np.maximum(zt_2d, 1), 0.0)
    lhb_cnt_2d = agg["lhb_inst_cnt"].copy(); lhb_cnt_2d[1:] += agg["lhb_inst_cnt"][:-1]
    lhb_net_2d = agg["lhb_inst_net_yi"].copy(); lhb_net_2d[1:] += agg["lhb_inst_net_yi"][:-1]
    bcn08_2d = agg["beacon08_cnt"].copy(); bcn08_2d[1:] += agg["beacon08_cnt"][:-1]
    bcn05_2d = agg["beacon05_cnt"].copy(); bcn05_2d[1:] += agg["beacon05_cnt"][:-1]
    mg_av = mats["mg_avail"]
    mg_ratio = np.where(mg_av[:, None] & (amt > 0.5), agg["mg_net_yi"] / np.maximum(amt, 0.5), np.nan)
    mg_2d = umrt2._rolling_mean(mg_ratio, mg_av, 2, 1)
    mg_p10 = np.full_like(mg_ratio, np.nan); mg_p10[2:] = umrt2._rolling_mean(mg_ratio, mg_av, 10, 3)[:-2]
    margin_chg = np.where(np.isfinite(mg_2d) & np.isfinite(mg_p10), mg_2d - mg_p10, np.nan)
    ew1, mkt1 = agg["ew_ret1"], mats["mkt_ew_1d"]
    ex_1d = ew1 - mkt1[:, None]
    ex_2d = ex_1d.copy()
    ex_2d[1:] = np.where(np.isfinite(ew1[1:]), (1.0 + np.nan_to_num(ew1[:-1], nan=0.0)) * (1.0 + np.nan_to_num(ew1[1:], nan=0.0)) - (1.0 + mkt1[:-1, None]) * (1.0 + mkt1[1:, None]), np.nan)
    ew_c = np.nan_to_num(ew1, nan=0.0)
    ex_5d_p = np.zeros_like(ew_c); ex_10d_p = np.zeros_like(ew_c)
    for t in range(1, T):
        lo5, lo10 = max(0, t - 5), max(0, t - 10)
        ex_5d_p[t] = np.prod(1.0 + ew_c[lo5:t], axis=0) - np.prod(1.0 + mkt1[lo5:t, None], axis=0)
        ex_10d_p[t] = np.prod(1.0 + ew_c[lo10:t], axis=0) - np.prod(1.0 + mkt1[lo10:t, None], axis=0)
    ext_zt = np.maximum(mats["mkt_zt_amt"][:, None] - agg["zt_amt_yi"], 0.0) / mkt_a
    ir_5d = umrt2._rolling_mean(ir_cnt, all_true, 5, 1) * 5.0
    ir_z60 = umrt2._rolling_z60(ir_5d, all_true, min_periods=20, min_sd=0.3)
    br_day_ok = br_cnt.sum(axis=1) > 0
    br_sh = np.full((T, K), np.nan, dtype=np.float64)
    for ti in range(1, T):
        if br_day_ok[ti - 1]:
            lo = max(0, ti - 5)
            m_o = br_day_ok[lo:ti]
            if int(m_o.sum()) >= 3:
                rs = br_cnt[lo:ti][m_o].sum(axis=0)
                tot = float(rs.sum())
                br_sh[ti] = (rs / tot) if tot > 0 else 0.0
    br_av = np.any(np.isfinite(br_sh), axis=1)
    br_z60 = umrt2._rolling_z60(br_sh, br_av, min_periods=20, min_sd=1e-3)
    flow_2d = sp_ratio_2d * 0.5 + np.clip(amt_sh_2d_chg * 100.0, -2.0, 2.0) * 0.25 + np.clip(ex_2d * 10.0, -1.0, 1.0) * 0.25
    flow_10p = np.zeros_like(flow_2d)
    flow_10p[2:] = np.nan_to_num(umrt2._rolling_mean(sp_ratio, all_true, 10, 3)[:-2], nan=0.0) * 0.5
    rot_vel = flow_2d - flow_10p
    if fl_cnt is not None and fl_av is not None:
        fl_tot = np.maximum(fl_cnt.sum(axis=1, keepdims=True), 1.0)
        fl_sh1 = np.where(fl_av[:, None], fl_cnt / fl_tot, np.nan)
        fl_sh7 = umrt2._rolling_mean(fl_sh1, fl_av, 7, 3)
        fl_1d_z60 = umrt2._rolling_z60(fl_sh1, fl_av, min_periods=20, min_sd=3e-4)
        fl_7d_z60 = umrt2._rolling_z60(fl_sh7, fl_av, min_periods=20, min_sd=2e-4)
        fl_av_vec = fl_av.astype(np.int8)
    else:
        fl_1d_z60 = np.zeros((T, K), dtype=np.float64)
        fl_7d_z60 = np.zeros((T, K), dtype=np.float64)
        fl_av_vec = np.zeros(T, dtype=np.int8)
    cat_pulse = (np.nan_to_num(fl_1d_z60, nan=0.0) >= 0.70) | (np.nan_to_num(ir_z60, nan=0.0) >= 1.50)
    cat_waves_10d = np.zeros((T, K), dtype=np.int32)
    news_to_flow_spiral = np.zeros((T, K), dtype=np.float64)
    spiral_break_alert = np.zeros((T, K), dtype=np.int32)
    money_pos = (sp_ratio >= 0.12) & (np.nan_to_num(ex_1d, nan=0.0) >= 0.004)
    for t in range(T):
        lo10 = max(0, t - 9)
        for k in range(K):
            wc, lw, latest_w = 0, -999, -1
            for tt in range(lo10, t + 1):
                if cat_pulse[tt, k] and (tt - lw >= 2):
                    wc += 1; lw = tt; latest_w = tt
            cat_waves_10d[t, k] = wc
            if latest_w >= max(0, t - 4) and wc >= 1:
                had_pf = any(money_pos[tt, k] or zt_2d[tt, k] >= 2 for tt in range(lo10, max(lo10, latest_w)))
                psp = float(np.mean(sp_ratio[latest_w : t + 1, k]))
                pex = float(np.sum(np.nan_to_num(ex_1d[latest_w : t + 1, k], nan=0.0)))
                if psp > 0.08 and pex > 0.005 and amt_surge_20d[t, k] >= 0.95:
                    news_to_flow_spiral[t, k] = round((1.0 if had_pf else 0.5) + min(wc - 1, 2) * 0.5 + min(psp * 2.0, 1.0), 3)
            ext_b = (ex_5d_p[t, k] >= 0.05) or (ex_10d_p[t, k] >= 0.10) or (amt_20d_prior[t, k] >= 0.03 * mats["mkt_amt_yi"][t] and amt_surge_20d[t, k] >= 1.3)
            bld = ((sp_ratio[t, k] <= -0.12) and (np.nan_to_num(ex_1d[t, k], nan=0.0) <= -0.005) and (amt_surge_20d[t, k] >= 1.05)) or (agg["big_dn_cnt"][t, k] >= 2)
            if ext_b and bld:
                spiral_break_alert[t, k] = 1
    us_ret_mat = np.full((T, K), np.nan, dtype=np.float64)
    if us_secs is not None:
        u_dates, u_daily = mats["us_dates"], mats["us_sec_daily"]
        for t_i, d_s in enumerate(mats["cal_l"]):
            ix = bisect.bisect_left(u_dates, d_s) - 1
            if ix < 0 or (pd.Timestamp(d_s) - pd.Timestamp(u_dates[ix])).days > 4:
                continue
            udt = u_dates[ix]
            for ki, sec in enumerate(us_secs):
                if sec and udt in u_daily.get(sec, {}):
                    us_ret_mat[t_i, ki] = u_daily[sec][udt]
    us_dec = ((np.nan_to_num(us_ret_mat, nan=0.0) <= -0.015) & (np.nan_to_num(ex_2d, nan=0.0) >= 0.015) & (sp_ratio_2d > 0.05)).astype(np.int32)
    def _cs_rk(mat: np.ndarray) -> np.ndarray:
        rk = np.full_like(mat, 0.5, dtype=np.float64)
        for t in range(T):
            v = mat[t]; m = np.isfinite(v) & (agg["n_const"][t] >= 2)
            if m.sum() >= 3:
                rk[t, m] = pd.Series(np.round(v[m], 9)).rank(pct=True, method="average").to_numpy(np.float32)
        return rk
    df_sc = pd.DataFrame({
        "amt_share": amt_sh.ravel(), "amt_surge_20d": amt_surge_20d.ravel(),
        "F_amt_share_1d_chg": amt_sh_1d_chg.ravel(), "F_amt_share_2d_chg": amt_sh_2d_chg.ravel(),
        "F_up_dn_spread_ratio": sp_ratio.ravel(), "F_up_dn_spread_ratio_2d": sp_ratio_2d.ravel(),
        "F_rel_spread_ratio": rsp_ratio.ravel(), "F_rel_spread_ratio_2d": rsp_ratio_2d.ravel(),
        "F_big_core_up_2d": big_core_up_2d.ravel(), "F_big_core_net": big_core_net.ravel(),
        "F_zt_breadth_2d": zt_2d.ravel(), "F_20cm_elastic_cnt_2d": el20_2d.ravel(),
        "F_early_seal_ratio_2d": early_seal_ratio_2d.ravel(), "F_consec_zt_2d": consec_2d.ravel(),
        "F_lhb_inst_cnt_2d": lhb_cnt_2d.ravel(), "F_lhb_inst_net_2d_yi": lhb_net_2d.ravel(),
        "F_beacon_20cm_08_cnt_2d": bcn08_2d.ravel(), "F_beacon_20cm_05_cnt_2d": bcn05_2d.ravel(),
        "margin_avail_flag": np.repeat(mg_av.astype(np.int8), K), "F_margin_net_2d_chg": margin_chg.ravel(),
        "rk_amt_sh_2d_chg": _cs_rk(amt_sh_2d_chg).ravel(), "rk_spread_2d": _cs_rk(sp_ratio_2d).ravel(),
        "rk_rel_2d": _cs_rk(ex_2d).ravel(), "flash_avail_flag": np.repeat(fl_av_vec, K),
        "F_flash_1d_z60": fl_1d_z60.ravel(), "F_news_delta_7d": fl_7d_z60.ravel(),
        "F_ir_z60": ir_z60.ravel(), "F_broker_z60": br_z60.ravel(),
        "F_catalyst_waves_10d": cat_waves_10d.ravel(), "F_news_to_flow_spiral": news_to_flow_spiral.ravel(),
        "F_spiral_break_alert": spiral_break_alert.ravel(), "F_us_decouple_signal": us_dec.ravel(),
        "F_reg_suppression_5d": agg["reg_5d_cnt"].ravel(),
        "F_diffusion_relay_5d": np.where(agg["n_const"] > 0, agg["new_strong_5d"] / np.maximum(agg["n_const"], 1), 0.0).ravel(),
    })
    sc_out = umrt2.score_panel_all_tracks(df_sc)
    t4 = sc_out["score_track4_reflex"].to_numpy(np.float32).reshape(T, K)
    t2 = sc_out["score_track2_money"].to_numpy(np.float32).reshape(T, K)
    t1 = sc_out["score_track1_info"].to_numpy(np.float32).reshape(T, K)
    t4_prev = np.zeros_like(t4); t4_prev[1:] = t4[:-1]
    return {
        "K": K, "tr_r5": tr_r5, "tr_r20": tr_r20, "tr_dd120": tr_dd120, "tr_pct_r20": tr_pct_r20,
        "intra_r1": intra_r1, "intra_r20": intra_r20,
        "buw_rk20": pd.DataFrame(sub_r20_buw).rank(axis=1, pct=True).fillna(0.5).to_numpy(np.float32),
        "t4": t4, "t2": t2, "t1_info": t1, "nc": agg["n_const"].astype(np.float32),
        "sp2": sp_ratio_2d.astype(np.float32), "ext_zt": ext_zt.astype(np.float32),
        "brk": spiral_break_alert.astype(np.float32), "ex10": ex_10d_p.astype(np.float32),
        "amts": amt_surge_20d.astype(np.float32), "bcn": big_core_net.astype(np.float32),
        "open_mean": open_mean, "open_zt": open_zt,
        "op_rk": _row_pct_1d_mat(open_mean), "zt_rk": _row_pct_1d_mat(open_zt), "t4_rk": _row_pct_1d_mat(t4_prev),
    }


def _row_pct_1d_mat(mat: np.ndarray) -> np.ndarray:
    return _row_pct_rank(mat)


def build_orig_table_mats(mats: dict[str, Any], px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Load original SW2 (131) & SUB_THEME (60) maps & Table-2 matrices from mainline_reflexivity_pit."""
    T, N, d2i = mats["T"], mats["N"], mats["d2i"]
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz_t = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    T0, N0 = len(npz_t["cal"]), len(npz_t["codes"])
    sw2_list = [str(x) for x in npz_t["sw2_list"]]
    sub_ids = [str(x) for x in npz_t["sub_ids"]]
    sub_names = [str(x) for x in npz_t["sub_names"]]
    K2, KS = len(sw2_list), len(sub_ids)
    stock_sw2 = np.full((T, N), -1, dtype=np.int16)
    sub_mask = np.zeros((T, N), dtype=np.uint64)
    tc = min(T, T0)
    zc = [str(x).zfill(6) for x in npz_t["codes"]]
    c2j = {str(c).zfill(6): j for j, c in enumerate(px["codes"])}
    j_idx = np.array([c2j.get(c, -1) for c in zc], dtype=np.int32)
    ok_j = j_idx >= 0
    z_sw2 = npz_t["stock_sw2"][:tc][:, ok_j]
    z_sub = npz_t["sub_mask"][:tc][:, ok_j]
    stock_sw2[:tc, j_idx[ok_j]] = z_sw2
    sub_mask[:tc, j_idx[ok_j]] = z_sub
    if T > T0:
        stock_sw2[T0:, j_idx[ok_j]] = z_sw2[T0 - 1 : T0]
        sub_mask[T0:, j_idx[ok_j]] = z_sub[T0 - 1 : T0]
    npz_t.close()
    sw2_to_k = {s: i for i, s in enumerate(sw2_list)}
    sub_to_k = {s: i for i, s in enumerate(sub_ids)}
    unk_k = sw2_to_k.get("未知", -1)

    mr_cols = ["trade_date", "theme_layer", "theme_id", "theme_name", "n_const", "ex_10d_prior", "amt_surge_20d",
               "score_track1_info", "F_big_core_net", "F_spiral_break_alert", "score_track4_reflex", "score_track2_money",
               "F_up_dn_spread_ratio_2d", "ext_zt_amt_share"]
    mr = pd.read_parquet(FS_DIR / "mainline_reflexivity_pit.parquet", columns=mr_cols, filters=[("trade_date", "<=", cutoff)])
    def _fill(df_sub: pd.DataFrame, k_col: str, k_map: dict[str, int], K: int) -> dict[str, np.ndarray]:
        out = {c: np.zeros((T, K), dtype=np.float32) for c in ("t4", "t2", "nc", "sp2", "ext_zt", "brk", "ex10", "amts", "t1_info", "bcn")}
        out["amts"][:] = 1.0
        ti = df_sub["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        ki = df_sub[k_col].astype(str).map(k_map).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (ki >= 0)
        for src, dst, dv in [
            ("score_track4_reflex", "t4", 0.0), ("score_track2_money", "t2", 0.0), ("n_const", "nc", 0.0),
            ("F_up_dn_spread_ratio_2d", "sp2", 0.0), ("ext_zt_amt_share", "ext_zt", 0.0),
            ("F_spiral_break_alert", "brk", 0.0), ("ex_10d_prior", "ex10", 0.0),
            ("amt_surge_20d", "amts", 1.0), ("score_track1_info", "t1_info", 0.0), ("F_big_core_net", "bcn", 0.0),
        ]:
            out[dst][ti[ok], ki[ok]] = np.nan_to_num(df_sub[src].to_numpy(np.float32), nan=dv)[ok]
        return out
    sw2_mr = _fill(mr[mr["theme_layer"] == "SW2"], "theme_name", sw2_to_k, K2)
    sub_mr = _fill(mr[mr["theme_layer"] == "SUB_THEME"], "theme_id", sub_to_k, KS)
    return {
        "stock_sw2": stock_sw2, "sub_mask": sub_mask, "sw2_list": sw2_list, "sub_ids": sub_ids,
        "sub_names": sub_names, "K2": K2, "KS": KS, "unk_k": unk_k, "sw2_mr": sw2_mr, "sub_mr": sub_mr,
    }


def build_pit_flash_projections(mats: dict[str, Any], orig_tbl: dict[str, Any], tmaps: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Load strictly PIT <= cutoff flash_cnt (SW2/SUB) & project causally onto 82 L2 / 32 L1 via PIT stock overlap."""
    T, d2i = mats["T"], mats["d2i"]
    K2_o, KS_o = orig_tbl["K2"], orig_tbl["KS"]
    fl_av = np.zeros(T, dtype=bool)
    fl_sw2 = np.zeros((T, K2_o), dtype=np.float64)
    fl_sub = np.zeros((T, KS_o), dtype=np.float64)
    sw2_to_k = {s: i for i, s in enumerate(orig_tbl["sw2_list"])}
    subn_to_k = {s: i for i, s in enumerate(orig_tbl["sub_names"])}
    h = pd.read_parquet(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet",
                        columns=["trade_date", "theme_layer", "theme_name", "flash_avail_flag", "flash_cnt"],
                        filters=[("trade_date", "<=", cutoff)])
    h["ds"] = h["trade_date"].astype(str).str[:10]
    for r in h[(h["flash_avail_flag"] == 1) & (h["ds"] <= "2026-11-11")].itertuples(index=False):
        ti = d2i.get(r.ds)
        if ti is None:
            continue
        fl_av[ti] = True
        v = float(r.flash_cnt or 0.0)
        if r.theme_layer == "SW2" and r.theme_name in sw2_to_k:
            fl_sw2[ti, sw2_to_k[r.theme_name]] = v
        elif r.theme_layer == "SUB_THEME" and r.theme_name in subn_to_k:
            fl_sub[ti, subn_to_k[r.theme_name]] = v

    K_L2, K_L1 = len(tmaps["l2_ids"]), len(tmaps["l1_ids"])
    fl_l2 = np.zeros((T, K_L2), dtype=np.float64)
    fl_l1 = np.zeros((T, K_L1), dtype=np.float64)
    l2_pri, l1_pri = tmaps["l2_pri"], tmaps["l1_pri"]
    sw2_mat, sub_m = orig_tbl["stock_sw2"], orig_tbl["sub_mask"]
    ht = mats["ht"]
    bits_s = np.uint64(1) << np.arange(KS_o, dtype=np.uint64)
    # Recompute projection weights strictly on PIT snapshot change dates (fast, ~0.2s)
    prev_sig = None
    w_sw2_l2 = w_sub_l2 = w_sw2_l1 = w_sub_l1 = None
    for t in range(T):
        if not fl_av[t]:
            continue
        if (l2_pri[t] >= 0).sum() == 0:
            continue
        if t == 0 or not np.array_equal(l2_pri[t], l2_pri[t - 1]) or w_sw2_l2 is None:
            m_ok = ht[t] & (l2_pri[t] >= 0) & (sw2_mat[t] >= 0)
            w_sw2_l2 = np.zeros((K2_o, K_L2), dtype=np.float64)
            w_sw2_l1 = np.zeros((K2_o, K_L1), dtype=np.float64)
            if m_ok.any():
                np.add.at(w_sw2_l2, (sw2_mat[t, m_ok], l2_pri[t, m_ok]), 1.0)
                np.add.at(w_sw2_l1, (sw2_mat[t, m_ok], l1_pri[t, m_ok]), 1.0)
                w_sw2_l2 /= np.maximum(w_sw2_l2.sum(axis=1, keepdims=True), 1.0)
                w_sw2_l1 /= np.maximum(w_sw2_l1.sum(axis=1, keepdims=True), 1.0)
            w_sub_l2 = np.zeros((KS_o, K_L2), dtype=np.float64)
            w_sub_l1 = np.zeros((KS_o, K_L1), dtype=np.float64)
            js_o = np.flatnonzero(ht[t] & (l2_pri[t] >= 0) & (sub_m[t] != 0))
            if len(js_o):
                mem_s = (sub_m[t, js_o, None] & bits_s[None, :]) != 0
                for si in range(KS_o):
                    ms = js_o[mem_s[:, si]]
                    if len(ms):
                        w_sub_l2[si] = np.bincount(l2_pri[t, ms], minlength=K_L2) / len(ms)
                        w_sub_l1[si] = np.bincount(l1_pri[t, ms], minlength=K_L1) / len(ms)
        fl_l2[t] = 0.65 * (fl_sub[t] @ w_sub_l2) + 0.35 * (fl_sw2[t] @ w_sw2_l2)
        fl_l1[t] = 0.65 * (fl_sub[t] @ w_sub_l1) + 0.35 * (fl_sw2[t] @ w_sw2_l1)
    return {"fl_av": fl_av, "fl_sw2": fl_sw2, "fl_sub": fl_sub, "fl_l2": fl_l2, "fl_l1": fl_l1}


def apply_swapped_tables_and_eval(
    exp_id: str,
    b_ctx: dict[str, Any], b_pctx: dict[str, Any], b_zf: dict[str, Any],
    f5a_ctx: dict[str, Any], f5a_pctx: dict[str, Any], f5a_zf: dict[str, Any],
    df_l50: pd.DataFrame, px52: dict[str, Any], m2_daily: dict[str, Any],
    avm_pair: tuple[np.ndarray, np.ndarray], l52_aux: dict[str, Any],
    bun_base: dict[str, np.ndarray],
    sw2_pack: dict[str, Any] | None,
    sub_pack: dict[str, Any] | None,
    orig_tbl: dict[str, Any] | None = None,
    use_zsxq_ctx: bool = False,
    end_date: str = L52_FULL_END,
) -> dict[str, Any]:
    """Run L4.8 -> L5.2 with ZERO formula/weight/threshold/exit edits, swapping only sector/sub-theme tables."""
    t0 = time.time()
    src_ctx = f5a_ctx if use_zsxq_ctx else b_ctx
    src_pctx = f5a_pctx if use_zsxq_ctx else b_pctx
    src_zf = f5a_zf if use_zsxq_ctx else b_zf
    b0 = src_ctx["b"]
    df = b0["df"].copy()
    z_mask = (
        (f5a_ctx["b"]["df"]["t2_bsub_sp2"].to_numpy() != b_ctx["b"]["df"]["t2_bsub_sp2"].to_numpy())
        | (f5a_ctx["w4a"]["fine_sub_buw"] != b_ctx["w4a"]["fine_sub_buw"])
        | (f5a_ctx["b"]["def_rk"] != b_ctx["b"]["def_rk"])
    ) if use_zsxq_ctx else np.zeros(len(df), dtype=bool)
    ti_w10 = df["sig_ti"].to_numpy(np.int32)
    jj_w10 = df["j"].to_numpy(np.int32)
    T = int(b0["px"]["T"])
    ti_c = np.clip(ti_w10, 0, T - 1)
    ctx43 = dict(b0["ctx43"])
    ctx44 = dict(b0["ctx44"])
    w4a = dict(src_ctx["w4a"])
    w45 = dict(src_ctx["w45"])
    if sw2_pack is not None:
        dm2 = sw2_pack["daily"]
        s2_mat = sw2_pack["stock_k"]
        K2, unk2 = int(dm2["K"]), int(sw2_pack.get("unk_k", -1))
        s2i = s2_mat[ti_c, jj_w10]
        has_s2_raw = (ti_w10 >= 0) & (ti_w10 < T) & (s2i >= 0) & (s2i < K2)
        has_s2 = has_s2_raw & (s2i != unk2)
        s2_safe = np.maximum(s2i, 0)
        df["sw2_r5"] = np.where(has_s2_raw, dm2["tr_r5"][ti_c, s2_safe], 0.0).astype(np.float32)
        df["sw2_r20"] = np.where(has_s2_raw, dm2["tr_r20"][ti_c, s2_safe], 0.0).astype(np.float32)
        df["sw2_dd120"] = np.where(has_s2_raw, dm2["tr_dd120"][ti_c, s2_safe], 0.0).astype(np.float32)
        df["sw2_pct_r20"] = np.where(has_s2_raw, dm2["tr_pct_r20"][ti_c, s2_safe], 0.5).astype(np.float32)
        df["intra_sw2_rk_r1"] = dm2["intra_r1"][ti_c, jj_w10].astype(np.float32)
        df["intra_sw2_rk_r20"] = dm2["intra_r20"][ti_c, jj_w10].astype(np.float32)
        df["t2_sw2_t4"] = np.where(has_s2, dm2["t4"][ti_c, s2_safe], 50.0).astype(np.float32)
        w45["sw_r20"] = df["sw2_r20"].to_numpy(np.float32)
        ctx43.update({"K2": K2, "unk_k": unk2, "stock_sw2": s2_mat, "ex10": dm2["ex10"], "amts": dm2["amts"],
                      "t1_info": dm2["t1_info"], "bcn": dm2["bcn"], "brk": dm2["brk"], "t4": dm2["t4"], "t2": dm2["t2"]})
        ctx44.update({"K2": K2, "unk_k": unk2, "stock_sw2": s2_mat, "sw2_t4": dm2["t4"], "sw2_t2": dm2["t2"],
                      "sw2_open_mean": dm2["open_mean"], "sw2_open_zt": dm2["open_zt"],
                      "sw2_op_rk": dm2["op_rk"], "sw2_zt_rk": dm2["zt_rk"], "sw2_t4_rk": dm2["t4_rk"]})
        if sub_pack is None:
            orig_sub_t4 = df["t2_bsub_t4"].to_numpy(np.float32) if "t2_bsub_t4" in df.columns else df["t2_dual_t4"].to_numpy(np.float32)
            if use_zsxq_ctx:
                orig_sub_t4 = np.where(z_mask, f5a_ctx["b"]["df"]["t2_dual_t4"].to_numpy(np.float32), orig_sub_t4)
            df["t2_dual_t4"] = np.maximum(orig_sub_t4, df["t2_sw2_t4"].to_numpy(np.float32)).astype(np.float32)
            w45["t4"] = df["t2_dual_t4"].to_numpy(np.float32)

    if sub_pack is not None:
        dms = sub_pack["daily"]
        KS = int(dms["K"])
        mlo, mhi = sub_pack["mask_lo"], sub_pack["mask_hi"]
        bits_lo = np.uint64(1) << np.arange(min(KS, 64), dtype=np.uint64)
        bits_hi = np.uint64(1) << np.arange(max(0, KS - 64), dtype=np.uint64)
        M = len(df)
        has_sub = np.zeros(M, dtype=bool)
        b_idx = np.zeros(M, dtype=np.int32)
        any_brk_sub = np.zeros(M, dtype=np.float32)
        sub_masks_list = [np.zeros(M, dtype=bool) for _ in range(KS)]
        s_t4_m, s_t2_m, s_nc_m, s_brk_m = dms["t4"], dms["t2"], dms["nc"], dms["brk"] > 0.5
        for lo in range(0, M, 80_000):
            hi = min(M, lo + 80_000)
            tc, jc = ti_c[lo:hi], jj_w10[lo:hi]
            m1 = (mlo[tc, jc, None] & bits_lo[None, :]) != 0
            if KS > 64:
                m2 = (mhi[tc, jc, None] & bits_hi[None, :]) != 0
                mem = np.concatenate([m1, m2], axis=1)
            else:
                mem = m1
            m_big = mem & (s_nc_m[tc] >= 5.0)
            mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
            hs = mem_eff.any(axis=1) & (ti_w10[lo:hi] >= 0) & (ti_w10[lo:hi] < T)
            has_sub[lo:hi] = hs
            bi = np.argmax(np.where(mem_eff, s_t4_m[tc] + 1e-4 * s_t2_m[tc], -1e9), axis=1).astype(np.int32)
            b_idx[lo:hi] = bi
            any_brk_sub[lo:hi] = np.where(hs, (mem_eff & s_brk_m[tc]).any(axis=1), False).astype(np.float32)
            for s_i in range(KS):
                sub_masks_list[s_i][lo:hi] = mem[:, s_i]
        bs_t4 = np.where(has_sub, s_t4_m[ti_c, b_idx], df["t2_sw2_t4"].to_numpy(np.float32))
        df["t2_dual_t4"] = np.maximum(bs_t4, df["t2_sw2_t4"].to_numpy(np.float32)).astype(np.float32)
        w_t4_s2 = ctx43["t4"]
        s2_i_row = ctx43["stock_sw2"][ti_c, jj_w10]
        hs2_r = (s2_i_row >= 0) & (s2_i_row < ctx43["K2"]) & (s2_i_row != ctx43["unk_k"])
        s2_s = np.maximum(s2_i_row, 0)
        sw2_sp2_r = sw2_pack["daily"]["sp2"][ti_c, s2_s] if sw2_pack is not None else orig_tbl["sw2_mr"]["sp2"][ti_c, s2_s]
        sw2_ext_r = sw2_pack["daily"]["ext_zt"][ti_c, s2_s] if sw2_pack is not None else orig_tbl["sw2_mr"]["ext_zt"][ti_c, s2_s]
        sw2_brk_r = (sw2_pack["daily"]["brk"][ti_c, s2_s] > 0.5).astype(np.float32) if sw2_pack is not None else (orig_tbl["sw2_mr"]["brk"][ti_c, s2_s] > 0.5).astype(np.float32)
        df["t2_bsub_sp2"] = np.where(has_sub, dms["sp2"][ti_c, b_idx], np.where(hs2_r, sw2_sp2_r, 0.0)).astype(np.float32)
        df["t2_bsub_ext_zt_sh"] = np.where(has_sub, dms["ext_zt"][ti_c, b_idx], np.where(hs2_r, sw2_ext_r, 0.0)).astype(np.float32)
        df["t2_any_brk"] = np.where(has_sub, any_brk_sub, np.where(hs2_r, sw2_brk_r, 0.0)).astype(np.float32)
        r_sub_rk20 = np.where(has_sub, dms["buw_rk20"][ti_c, b_idx], 0.5).astype(np.float32)
        if "l1_pack" in sub_pack and sub_pack["l1_pack"] is not None:
            l1p = sub_pack["l1_pack"]
            k1i = l1p["stock_k"][ti_c, jj_w10]
            hk1 = (k1i >= 0) & (k1i < l1p["daily"]["K"])
            r_l1_rk20 = np.where(hk1, l1p["daily"]["buw_rk20"][ti_c, np.maximum(k1i, 0)], 0.5).astype(np.float32)
            w4a["fine_sub_buw"] = np.where(has_sub & hk1, 0.5 * r_sub_rk20 + 0.5 * r_l1_rk20, np.where(has_sub, r_sub_rk20, r_l1_rk20)).astype(np.float32)
        elif "orig_r_th_rk20" in sub_pack:
            r_th = sub_pack["orig_r_th_rk20"]
            has_th = sub_pack["orig_has_th"]
            w4a["fine_sub_buw"] = np.where(has_sub & has_th, 0.5 * r_sub_rk20 + 0.5 * r_th, np.where(has_th, r_th, r_sub_rk20)).astype(np.float32)
        else:
            w4a["fine_sub_buw"] = r_sub_rk20
        if use_zsxq_ctx:
            zf_df = f5a_ctx["b"]["df"]
            df["t2_dual_t4"] = np.where(z_mask, np.maximum(zf_df["t2_dual_t4"].to_numpy(np.float32), df["t2_sw2_t4"].to_numpy(np.float32)), df["t2_dual_t4"]).astype(np.float32)
            df["t2_bsub_sp2"] = np.where(z_mask, zf_df["t2_bsub_sp2"].to_numpy(np.float32), df["t2_bsub_sp2"]).astype(np.float32)
            df["t2_bsub_ext_zt_sh"] = np.where(z_mask, zf_df["t2_bsub_ext_zt_sh"].to_numpy(np.float32), df["t2_bsub_ext_zt_sh"]).astype(np.float32)
            df["t2_any_brk"] = np.where(z_mask, zf_df["t2_any_brk"].to_numpy(np.float32), df["t2_any_brk"]).astype(np.float32)
            w4a["fine_sub_buw"] = np.where(z_mask, f5a_ctx["w4a"]["fine_sub_buw"], w4a["fine_sub_buw"]).astype(np.float32)
        w45["t4"] = df["t2_dual_t4"].to_numpy(np.float32)
        ctx44.update({"KS": KS, "sub_open_mean": dms["open_mean"], "sub_open_zt": dms["open_zt"],
                      "sub_op_rk": dms["op_rk"], "sub_zt_rk": dms["zt_rk"], "sub_t4_rk": dms["t4_rk"]})
    if sw2_pack is None and sub_pack is None and exp_id == "L52_FROZEN_PARITY":
        df_ev = df_l50
        base52 = brg.build_exact_l52_base(df_ev, px52, end_date)
        sc_final, br_final, tr_final, hd_final, tie_final, veto_final = (
            base52["sc_l52"], base52["br"], base52["tr"], base52["hd"], base52["tie"], base52["veto"]
        )
    else:
        ent_ti = np.minimum(ti_c + 1, T - 1)
        sw_k = ctx44["stock_sw2"][ti_c, jj_w10]
        vk = (ti_w10 >= 0) & (ti_w10 < T) & (sw_k >= 0) & (sw_k != ctx44["unk_k"])
        sk_c = np.maximum(sw_k, 0)
        rf_new = dict(b0["rf"])
        rf_new["vk"] = vk
        rf_new["sk_c"] = sk_c
        rf_new["row_sw2_t4"] = np.where(vk, ctx44["sw2_t4"][ti_c, sk_c], 0.0)
        rf_new["row_sw2_t2"] = np.where(vk, ctx44["sw2_t2"][ti_c, sk_c], 0.0)
        if sub_pack is not None:
            rf_new["row_has_sub"] = has_sub
            rf_new["sub_masks"] = sub_masks_list
        def_rk_new = _compute_best_comp_rk_fast(ctx44, rf_new)
        if use_zsxq_ctx:
            def_rk_new = np.where(z_mask, f5a_ctx["b"]["def_rk"], def_rk_new).astype(np.float32)

        feat = prepare_w10_features(df, b0["px"])
        extras = prepare_l41_extras(df)
        sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, B1_SPEC)
        flags43 = compute_row_sw2_flags(df, ctx43)
        max_sc = compute_daily_max_nonclx_sc(df, sc0, flags43["is_climax"], ctx43["T"], B1_SPEC["thr"])
        b_new = {
            **b0, "df": df, "feat": feat, "extras": extras, "ctx43": ctx43, "ctx44": ctx44, "rf": rf_new,
            "sc0": sc0, "hd0": hd0, "br0": br0, "rc0": rc0, "tr0": tr0, "max_sc": max_sc, "def_rk": def_rk_new,
        }
        rmaps = build_row_maps(b_new, sc0 >= 75.0)
        ctx_new = {"b": b_new, "w2": src_ctx["w2"], "w4a": w4a, "w45": w45, "rmaps": rmaps}
        row_lu = {(int(ti_w10[i]), int(jj_w10[i])): i for i in np.flatnonzero(sc0 >= 50.0)}
        pctx_new = {**src_pctx, "row_lookup": row_lu}

        sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
        pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
        sc_l47, tr_l47, _, br_l47, hd_l47 = c2.apply_l47_scheme(ctx_new, pctx_new, sp, pf_cfg, abl=rpit.SLIM4)
        sc_l47 = s2.apply_zsxq_overlay(sc_l47, br_l47, src_zf, rpit.ZCFG)

        # Query attention bundle only for newly eligible rows missing from bun_base
        elig_new = (sc_l47 > -1e8) & (bun_base["_orig_sc0"] <= -1e8)
        bun_cur = {k: v for k, v in bun_base.items() if not k.startswith("_")}
        if elig_new.any():
            idx_m = np.flatnonzero(elig_new)
            ds_m = df["date"].astype(str).to_numpy()[idx_m]
            c6_m = df["code6"].astype(str).str.zfill(6).to_numpy()[idx_m]
            bun_cur = {k: v.copy() for k, v in bun_cur.items()}
            for src in (apl.query_zsxq_pit(ds_m, c6_m, end_date), apl.query_lhb_pit(ds_m, c6_m, end_date),
                        apl.query_zt_pit(ds_m, c6_m, end_date), apl.query_brok_pit(ds_m, c6_m, end_date)):
                for k, arr in src.items():
                    bun_cur[k][idx_m] = arr

        sc48 = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", sc_l47, br_l47, bun_cur, p_hot=0.0)
        el = sc48 > -1e8
        l48_df = pd.DataFrame({
            "date": df["date"].astype(str).to_numpy()[el],
            "code6": df["code6"].astype(str).str.zfill(6).to_numpy()[el],
            "sc": sc48[el].astype(np.float32), "br": br_l47[el].astype(object),
            "tr": tr_l47[el].astype(np.int32), "hd": hd_l47[el].astype(np.int16),
            "tie": np.nan_to_num(feat["tie_ortho"][el], nan=0.0).astype(np.float32),
        }).drop_duplicates(["date", "code6"])

        m_l50 = df_l50[["date", "code6", "hn_clean"]].merge(l48_df, on=["date", "code6"], how="left")
        sc_m = m_l50["sc"].fillna(-1e9).to_numpy(np.float64)
        br_m = m_l50["br"].fillna("NONE").to_numpy(object)
        tr_m = m_l50["tr"].fillna(0).to_numpy(np.int32)
        hd_m = m_l50["hd"].fillna(0).to_numpy(np.int16)
        tie_m = m_l50["tie"].fillna(df_l50["tie_l48"]).to_numpy(np.float64)
        pb_veto = (br_m == "PB") & (sc_m >= 95.0) & np.isfinite(m_l50["hn_clean"].to_numpy(np.float64)) & (m_l50["hn_clean"].to_numpy(np.float64) >= 10.0)
        sc_m[pb_veto] = -1e9

        df_ev = df_l50.copy()
        df_ev["sc_l48"] = sc_m.astype(np.float32)
        df_ev["br_l48"] = br_m
        df_ev["tr_l48"] = tr_m
        df_ev["hd_l48"] = hd_m
        df_ev["tie_l48"] = tie_m.astype(np.float32)

        # Fast L5.2 scoring reusing non-theme bundle + L5.2 PB dist_ma20 & C6
        l5_clean = s4a.apply_spec(df_ev, l52_aux["bun"], "L5_CORE_CLEAN")
        sc_52 = l5_clean["sc"].copy()
        br_final = l5_clean["br"]
        dma20 = df_ev["dist_ma20"].fillna(0.0).to_numpy(np.float64)
        old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
        new_pb = np.where((dma20 >= -0.03) & (dma20 <= 0.08), 15.0, 0.0)
        sc_52 = np.where((br_final == "PB") & (sc_52 > -1e8), sc_52 - old_pb + new_pb, sc_52)
        sc_final = np.where((sc_52 >= 95.0) & l52_aux["c6_mask"], -1e9, sc_52)
        tr_final, hd_final, tie_final, veto_final = l5_clean["tr"], l5_clean["hd"], l5_clean["tie"], l5_clean["veto"]
    # Full D15 Evaluation via l50_referee_ext + eval_80bps_and_ex
    r = rext.evaluate_strategy_ext(
        df_ev, sc_final, hd_final, sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
        tier_vec=tr_final, tie_vec=tie_final, veto_mask=veto_final, px=px52,
        l48_p5_ref=l52_aux.get("p5_raw"), end_date=end_date,
    )
    ex = core.eval_80bps_and_ex(df_ev, sc_final, hd_final, tr_final, tie_final, veto_final, px52, end_date)
    ew, s2_30, s2_120 = r["EW_Top1"], r["TwoSlot"]["30bps"], r["TwoSlot"]["120bps"]
    p5f, p5o = r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]

    # Extract 2026H2 & exact 2026 trade-by-trade records (EW Top-1 + Act1S)
    dates_52, c300_52 = px52["dates"], px52["c300_c"]
    i1_cut = int(np.searchsorted(dates_52, end_date, side="right")) - 1
    top1_ent, *_ = ref._pick_and_sort_pool(df_ev, sc_final, hd_final, None, None, -2.0, 4.5, 95.0, tr_final, tie_final, veto_final, i1_cut)
    cb30, cs30 = ref.calc_fee_rates(30.0)
    cb80, cs80 = ref.calc_fee_rates(80.0)
    sig_ti_ev, jj_ev = df_ev["sig_ti"].to_numpy(np.int32), df_ev["j"].to_numpy(np.int32)
    T_w = i1_cut + 1
    day_r30: list[list[float]] = [[] for _ in range(T_w)]
    tr30_map: dict[int, tuple[int, np.ndarray, float, int]] = {}
    ew_rows26: list[dict[str, Any]] = []
    ew_all_rets: list[float] = []
    for et in sorted(top1_ent):
        if ref.CUTOFF_924_LO <= str(dates_52[et]) <= ref.CUTOFF_924_HI:
            continue
        r0 = top1_ent[et]
        m = int(jj_ev[r0])
        ex_t, dr30, net30 = ref._trace_trade_px(px52, m, et, i1_cut, int(hd_final[r0]), float(px52["ao"][et, m]), cb30, cs30)
        _, _, net80 = ref._trace_trade_px(px52, m, et, i1_cut, int(hd_final[r0]), float(px52["ao"][et, m]), cb80, cs80)
        tr30_map[et] = (ex_t, dr30, net30, int(sig_ti_ev[r0]))
        ew_all_rets.append(net30)
        for si, rv in enumerate(dr30):
            if et + si < T_w:
                day_r30[et + si].append(float(rv))
        ed_s = str(dates_52[et])
        if ed_s >= "2026-01-01":
            ew_rows26.append({
                "exp_id": exp_id, "sig_date": str(df_ev["date"].iat[r0]), "entry_date": ed_s,
                "exit_date": str(dates_52[min(ex_t, i1_cut)]), "code6": str(df_ev["code6"].iat[r0]),
                "name": str(df_ev["name"].iat[r0]), "branch": str(br_final[r0]),
                "score": round(float(sc_final[r0]), 2), "ret30_pct": round(net30 * 100.0, 2),
                "ret80_pct": round(net80 * 100.0, 2), "sw2": str(df_ev["sw2"].iat[r0]),
            })
    p30_a = np.array([float(np.mean(x)) if x else 0.0 for x in day_r30], dtype=np.float64)
    hf_a = np.array([1.0 if x else 0.0 for x in day_r30], dtype=np.float64)
    ew26_df = pd.DataFrame([{"entry_date": r_["entry_date"], "exit_date": r_["exit_date"], "ret": r_["ret30_pct"] / 100.0} for r_ in ew_rows26])
    h2_30 = ref._slice_metrics(dates_52[:T_w], p30_a, hf_a, c300_52[:T_w], ew26_df, "2026-07-01", end_date)
    i0_h2 = int(np.searchsorted(dates_52, "2026-07-01", side="left"))
    act_h2 = ref._replay_single_slot(tr30_map, dates_52[:T_w], c300_52[:T_w], i0_h2, i1_cut, 0)
    act26_recs = _extract_act1s_trades(tr30_map, top1_ent, df_ev, br_final, sc_final, dates_52, int(np.searchsorted(dates_52, "2026-01-01", side="left")), i1_cut)
    med_all = round(float(np.median(ew_all_rets) * 100.0), 2) if ew_all_rets else 0.0
    row = {
        "exp_id": exp_id, "nDays": int(ew["n_signal_days"]),
        "EW_IS_30": ew["TRAIN_30"]["mult"], "EW_VL_30": ew["VAL_30"]["mult"],
        "EW_26_30": ew["OOS26_30"]["mult"], "EW_26H2_30": h2_30["mult"],
        "EW_FU_30": ew["FULL_30"]["mult"], "EW_FU_80": ex["EW80_FU"], "EW_FU_120": ew["FULL_120"]["mult"],
        "EW_Ex3": ew["FULL_30"]["ex3_mult"], "EW_Ex5": ex["EW_Ex5_30"],
        "EW_WR": ew["FULL_30"]["wr_pct"], "EW_Med_pct": med_all, "EW_MDD": ew["FULL_30"]["mdd_pct"],
        "EW_Ex300": ew["FULL_30"]["ex300_pct"],
        "2S_FU_30": s2_30["FULL"]["mult"], "2S_FU_80": ex["2S80_FU"], "2S_FU_120": s2_120["FULL"]["mult"],
        "2S_26_30": s2_30["OOS26"]["mult"], "2S_MDD": s2_30["FULL"]["mdd_pct"],
        "Act1S_FU_30": p5f["Actual_Start0"], "Act1S_80": ex["Act1S80_FU"], "Act1S_120": ex["Act1S120_FU"],
        "Act1S_Ex3": p5f["Actual_Start0_Ex3"], "Act1S_WR": p5f["Actual_Start0_WR"], "Act1S_MDD": p5f["Actual_Start0_MDD"],
        "OOS26_1S_30": p5o["Actual_Start0"], "OOS26_1S_WR": p5o["Actual_Start0_WR"], "OOS26_1S_Ex300": p5o["Actual_Start0_Ex300"],
        "H2_1S_30": act_h2["mult"], "H2_1S_WR": act_h2["wr_pct"],
        "MC50_Med": p5f["Perturb5_Med"], "MC50_P10": p5f["Perturb5_P10"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [{exp_id:24s}] nD={row['nDays']} | IS={row['EW_IS_30']:.2f}x VL={row['EW_VL_30']:.2f}x 26={row['EW_26_30']:.2f}x H2={row['EW_26H2_30']:.2f}x "
          f"FULL={row['EW_FU_30']:.2f}x(80={row['EW_FU_80']:.2f}x) 2S={row['2S_FU_30']:.2f}x Act1S={row['Act1S_FU_30']:.2f}x 26_1S={row['OOS26_1S_30']:.2f}x MC50={row['MC50_Med']:.2f}x ({row['elapsed_s']}s)")
    return {"row": row, "ew26": pd.DataFrame(ew_rows26), "act26": pd.DataFrame(act26_recs), "p5_raw": r["perturb5_raw_mults"]}


def _compute_best_comp_rk_fast(ctx44: dict[str, Any], rf: dict[str, Any], w_op: float = 0.40, w_zt: float = 0.30, w_t4: float = 0.30) -> np.ndarray:
    KS = int(ctx44["KS"])
    sw2_rk = _row_pct_rank(w_op * ctx44["sw2_op_rk"] + w_zt * ctx44["sw2_zt_rk"] + w_t4 * ctx44["sw2_t4_rk"])
    sub_rk = _row_pct_rank(w_op * ctx44["sub_op_rk"] + w_zt * ctx44["sub_zt_rk"] + w_t4 * ctx44["sub_t4_rk"])
    ent_ti = rf["ent_ti"]
    r_sw2 = np.where(rf["vk"], sw2_rk[ent_ti, rf["sk_c"]], 0.0)
    r_sub = np.zeros(len(ent_ti), dtype=np.float32)
    for s in range(KS):
        ms = rf["sub_masks"][s]
        if ms.any():
            r_sub[ms] = np.maximum(r_sub[ms], sub_rk[ent_ti[ms], s])
    return np.maximum(r_sw2, np.where(rf["row_has_sub"], r_sub, 0.0))


def _extract_act1s_trades(tr30: dict[int, tuple[int, np.ndarray, float, int]], top1_ent: dict[int, int], df_ev: pd.DataFrame, br_v: np.ndarray, sc_v: np.ndarray, dates: np.ndarray, i0: int, i1: int) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    t = i0
    while t < i1:
        tr = tr30.get(t)
        if tr is None or tr[3] < i0:
            t += 1
            continue
        ex_t, _, net_r, _ = tr
        r0 = top1_ent[t]
        recs.append({
            "sig_date": str(df_ev["date"].iat[r0]), "entry_date": str(dates[t]),
            "exit_date": str(dates[min(ex_t, i1)]), "code6": str(df_ev["code6"].iat[r0]),
            "name": str(df_ev["name"].iat[r0]), "branch": str(br_v[r0]),
            "score": round(float(sc_v[r0]), 2), "ret30_pct": round(float(net_r) * 100.0, 2),
        })
        t = ex_t + 1
    return recs


def verify_trunc24_zero_drift(px52: dict[str, Any], dm_full_l2_pri: dict[str, np.ndarray], dm_full_l2_sub: dict[str, np.ndarray]) -> dict[str, Any]:
    """Verify exact 0.0 physical truncation drift at 2024-12-31 on recomputed 82-track daily features."""
    mats_t24 = build_stock_base_mats(px52, TRUNC24)
    tmaps_t24 = build_pit_track_maps(mats_t24, TRUNC24)
    orig_t24 = build_orig_table_mats(mats_t24, px52, TRUNC24)
    fl24 = build_pit_flash_projections(mats_t24, orig_t24, tmaps_t24, TRUNC24)
    T24 = mats_t24["T"]
    ml_meta = pd.read_parquet(MAINLINE_PQ, columns=["l2_id", "l1_id"]).drop_duplicates("l2_id")
    l2_to_l1 = dict(zip(ml_meta["l2_id"], ml_meta["l1_id"]))
    us_l2 = [L1_TO_US_SEC.get(l2_to_l1.get(lid, ""), None) for lid in tmaps_t24["l2_ids"]]
    dm_t24_pri = compute_track_daily_matrices(mats_t24, len(tmaps_t24["l2_ids"]), stock_k=tmaps_t24["l2_pri"], fl_cnt=fl24["fl_l2"], fl_av=fl24["fl_av"], us_secs=us_l2)
    dm_t24_sub = compute_track_daily_matrices(mats_t24, len(tmaps_t24["l2_ids"]), mask_lo=tmaps_t24["l2_mlo"], mask_hi=tmaps_t24["l2_mhi"], fl_cnt=fl24["fl_l2"], fl_av=fl24["fl_av"], us_secs=us_l2)
    max_drifts: dict[str, float] = {}
    for col in ("tr_r5", "tr_r20", "tr_dd120", "tr_pct_r20", "t4", "t2", "sp2", "ext_zt", "brk", "buw_rk20"):
        d1 = float(np.nanmax(np.abs(dm_full_l2_pri[col][:T24] - dm_t24_pri[col])))
        d2 = float(np.nanmax(np.abs(dm_full_l2_sub[col][:T24] - dm_t24_sub[col])))
        max_drifts[f"pri_{col}"] = d1
        max_drifts[f"sub_{col}"] = d2
        assert d1 == 0.0 and d2 == 0.0, f"TRUNC24 DRIFT on {col}: pri={d1}, sub={d2}"
    print(f"[Trunc24 Zero-Drift] ALL 20 checked 82-track daily matrices == 0.0 across {T24} days <= {TRUNC24}!")
    return {"T24": T24, "max_drift": max(max_drifts.values()), "n_checked": len(max_drifts)}


def build_2026_trade_diffs(base_ew: pd.DataFrame, base_act: pd.DataFrame, res_map: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Build complete 2026 trade-by-trade diff table (EW Top-1 paired by entry_date + Act1S changes)."""
    rows: list[dict[str, Any]] = []
    b_ew = base_ew.set_index("entry_date").to_dict("index")
    for eid, obj in res_map.items():
        if eid == "L52_FROZEN_PARITY":
            continue
        s_ew = obj["ew26"].set_index("entry_date").to_dict("index")
        for ed in sorted(set(b_ew) | set(s_ew)):
            rb, rs = b_ew.get(ed), s_ew.get(ed)
            cb = rb["code6"] if rb else "CASH"
            cs = rs["code6"] if rs else "CASH"
            if cb == cs:
                continue
            status = "ADDED" if rb is None else ("DROPPED" if rs is None else "REPLACED")
            rows.append({
                "exp_id": eid, "book": "EW_TOP1", "entry_date": ed, "status": status,
                "base_code6": cb, "base_name": rb["name"] if rb else "CASH",
                "base_br": rb["branch"] if rb else "-", "base_sw2": rb["sw2"] if rb else "-",
                "base_ret30_pct": rb["ret30_pct"] if rb else 0.0, "base_ret80_pct": rb["ret80_pct"] if rb else 0.0,
                "swap_code6": cs, "swap_name": rs["name"] if rs else "CASH",
                "swap_br": rs["branch"] if rs else "-", "swap_sw2": rs["sw2"] if rs else "-",
                "swap_ret30_pct": rs["ret30_pct"] if rs else 0.0, "swap_ret80_pct": rs["ret80_pct"] if rs else 0.0,
                "delta_ret30_pp": round((rs["ret30_pct"] if rs else 0.0) - (rb["ret30_pct"] if rb else 0.0), 2),
                "delta_ret80_pp": round((rs["ret80_pct"] if rs else 0.0) - (rb["ret80_pct"] if rb else 0.0), 2),
            })
        b_act = base_act.set_index("entry_date").to_dict("index")
        s_act = obj["act26"].set_index("entry_date").to_dict("index")
        for ed in sorted(set(b_act) | set(s_act)):
            rb, rs = b_act.get(ed), s_act.get(ed)
            cb = rb["code6"] if rb else "NONE"
            cs = rs["code6"] if rs else "NONE"
            if cb == cs:
                continue
            status = "ACT1S_NEW" if rb is None else ("ACT1S_GONE" if rs is None else "ACT1S_DIFF")
            rows.append({
                "exp_id": eid, "book": "ACT1S_COMPOUND", "entry_date": ed, "status": status,
                "base_code6": cb, "base_name": rb["name"] if rb else "-", "base_br": rb["branch"] if rb else "-",
                "base_sw2": "-", "base_ret30_pct": rb["ret30_pct"] if rb else 0.0, "base_ret80_pct": 0.0,
                "swap_code6": cs, "swap_name": rs["name"] if rs else "-", "swap_br": rs["branch"] if rs else "-",
                "swap_sw2": "-", "swap_ret30_pct": rs["ret30_pct"] if rs else 0.0, "swap_ret80_pct": 0.0,
                "delta_ret30_pp": round((rs["ret30_pct"] if rs else 0.0) - (rb["ret30_pct"] if rb else 0.0), 2),
                "delta_ret80_pp": 0.0,
            })
    return pd.DataFrame(rows)


def write_report(res_df: pd.DataFrame, diffs_df: pd.DataFrame, trunc_info: dict[str, Any]) -> None:
    lines = [
        "# RD064 Pure Table-Swap Controlled Experiment on L5.2",
        "",
        "> Experiment rule: **Zero formula, weight, threshold (`95.0`), or exit rule changes**. Only the underlying `stock -> sector/sub-theme` lookup table is swapped from old `SW2` / `SUB_THEME` to strictly PIT `82-Track Master` (`all_a_mainline_pit_5y.parquet`, `as_of_date < sig_date`).",
        "",
        f"- `2024-12-31` physical truncation drift check: **`{trunc_info['max_drift']}`** across {trunc_info['n_checked']} 82-track daily matrices (`T_2024={trunc_info['T24']}`).",
        "",
        "## Full D15 Comparison Table",
        "",
        "| Exp | nDays | IS(30) | VAL(30) | 26OOS(30) | 26H2(30) | FULL(30) | FULL(80) | FULL(120) | Ex3 | WR% | Med% | MDD% | Ex300% | 2S(30) | Act1S(30) | 26_1S(30) | MC50_Med |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res_df.to_dict("records"):
        lines.append(
            f"| `{r['exp_id']}` | {r['nDays']} | {r['EW_IS_30']:.2f}x | {r['EW_VL_30']:.2f}x | {r['EW_26_30']:.2f}x | {r['EW_26H2_30']:.2f}x | "
            f"{r['EW_FU_30']:.2f}x | {r['EW_FU_80']:.2f}x | {r['EW_FU_120']:.2f}x | {r['EW_Ex3']:.2f}x | {r['EW_WR']:.1f}% | {r['EW_Med_pct']:+.2f}% | "
            f"{r['EW_MDD']:.2f}% | {r['EW_Ex300']:+.1f}% | {r['2S_FU_30']:.2f}x | {r['Act1S_FU_30']:.2f}x | {r['OOS26_1S_30']:.2f}x | {r['MC50_Med']:.2f}x |"
        )
    lines.extend(["", "## Key 2026 EW Top-1 Trade Diffs vs L5.2 Baseline", ""])
    ew_d = diffs_df[diffs_df["book"] == "EW_TOP1"]
    for eid in res_df["exp_id"].tolist():
        if eid in ("L52_FROZEN_PARITY", "L52_RECOMP_ORIG_DIRECT"):
            continue
        sub = ew_d[ew_d["exp_id"] == eid]
        n_tot = len(sub)
        n_pos = int((sub["delta_ret30_pp"] > 0).sum())
        n_neg = int((sub["delta_ret30_pp"] < 0).sum())
        mean_pp = float(sub["delta_ret30_pp"].mean()) if n_tot else 0.0
        lines.append(f"### `{eid}` ({n_tot} diffs in 2026: {n_pos} better / {n_neg} worse, avg delta {mean_pp:+.2f}pp)")
        if not sub.empty:
            top_movers = sub.reindex(sub["delta_ret30_pp"].abs().sort_values(ascending=False).index).head(8)
            for t in top_movers.itertuples(index=False):
                lines.append(f"- {t.entry_date} [{t.status}]: `{t.base_code6} {t.base_name}` ({t.base_ret30_pct:+.2f}%) -> `{t.swap_code6} {t.swap_name}` ({t.swap_ret30_pct:+.2f}%) | delta={t.delta_ret30_pp:+.2f}pp")
        lines.append("")
    (OUT_DIR / "pure_table_swap_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("=== [RD064 Pure Table-Swap Controlled Experiment on L5.2] ===")
    df_l50 = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    assert not df_l50["code6"].astype(str).str.endswith(".BJ").any()
    px52 = ref._get_px(L52_FULL_END)
    m2_daily = s4a.build_m2_seesaw_pit(px52, L52_FULL_END)
    m3_mat = s4a.build_m3_resid_pit(px52, L52_FULL_END)
    bun52 = s4a.build_pit_bundle(df_l50, px52, L52_FULL_END, m2_daily=m2_daily, m3_mat=m3_mat)
    avm_pair = core.compute_exact_avm_pair(df_l50, px52)
    br_l50 = s4a.apply_spec(df_l50, bun52, "L5_CORE_CLEAN")["br"]
    c6_mask = (br_l50 != "POL") & np.isfinite(avm_pair[1]) & (avm_pair[1] < 1.5) & (avm_pair[0] >= 1.8)
    l52_aux: dict[str, Any] = {"bun": bun52, "c6_mask": c6_mask}

    # Build L4.8 base contexts once (b_ctx = pre-ZSXQ original, f5a_ctx = live L4.8 with ZSXQ)
    (b_ctx, b_pctx, b_zf), (f5a_ctx, f5a_pctx, f5a_zf) = rb1.build_f5a_pair(L52_FULL_END, "full")
    sc0_f_orig, _, _, _, bun_f = s2m._load_bun(L47_ATT1 / "_cache/attn_full.npz")
    bun_base = {**bun_f, "_orig_sc0": sc0_f_orig}

    mats = build_stock_base_mats(px52, L52_FULL_END)
    tmaps = build_pit_track_maps(mats, L52_FULL_END)
    orig_tbl = build_orig_table_mats(mats, px52, L52_FULL_END)
    fl_proj = build_pit_flash_projections(mats, orig_tbl, tmaps, L52_FULL_END)

    # 1. Exact L5.2 Baseline Parity
    res_map: dict[str, dict[str, Any]] = {}
    res_map["L52_FROZEN_PARITY"] = apply_swapped_tables_and_eval(
        "L52_FROZEN_PARITY", b_ctx, b_pctx, b_zf, f5a_ctx, f5a_pctx, f5a_zf,
        df_l50, px52, m2_daily, avm_pair, l52_aux, bun_base, None, None, orig_tbl=orig_tbl,
    )
    pr = res_map["L52_FROZEN_PARITY"]["row"]
    for k, exp in L52_PARITY.items():
        assert abs(pr[k] - exp) < 0.02, f"PARITY MISMATCH {k}: got {pr[k]} vs {exp}"
    l52_aux["p5_raw"] = res_map["L52_FROZEN_PARITY"]["p5_raw"]
    print("[PARITY] L5.2 baseline parity 100% PASSED!")

    # 2. Recompute Original SW2 + SUB_THEME features from original tables & verify parity
    dm_orig_sw2 = compute_track_daily_matrices(
        mats, orig_tbl["K2"], stock_k=orig_tbl["stock_sw2"], unk_k=orig_tbl["unk_k"],
        fl_cnt=fl_proj["fl_sw2"], fl_av=fl_proj["fl_av"],
    )
    sw2_t4p = np.zeros_like(orig_tbl["sw2_mr"]["t4"]); sw2_t4p[1:] = orig_tbl["sw2_mr"]["t4"][:-1]
    sub_t4p = np.zeros_like(orig_tbl["sub_mr"]["t4"]); sub_t4p[1:] = orig_tbl["sub_mr"]["t4"][:-1]
    dm_orig_sw2_mr = {**dm_orig_sw2, **orig_tbl["sw2_mr"], "t4_rk": _row_pct_1d_mat(sw2_t4p)}
    dm_orig_sub = compute_track_daily_matrices(
        mats, orig_tbl["KS"], mask_lo=orig_tbl["sub_mask"], mask_hi=np.zeros_like(orig_tbl["sub_mask"]),
        fl_cnt=fl_proj["fl_sub"], fl_av=fl_proj["fl_av"],
    )
    dm_orig_sub_mr = {**dm_orig_sub, **orig_tbl["sub_mr"], "t4_rk": _row_pct_1d_mat(sub_t4p)}

    sw2_orig_dir = {"stock_k": orig_tbl["stock_sw2"], "unk_k": orig_tbl["unk_k"], "daily": dm_orig_sw2_mr}
    sub_orig_dir = {
        "mask_lo": orig_tbl["sub_mask"], "mask_hi": np.zeros_like(orig_tbl["sub_mask"]), "daily": dm_orig_sub_mr,
        "orig_r_th_rk20": b_ctx["w4a"]["r_th_rk20"], "orig_has_th": b_ctx["w4a"]["r_th_rk20"] != 0.5,
    }
    res_map["L52_RECOMP_ORIG_DIRECT"] = apply_swapped_tables_and_eval(
        "L52_RECOMP_ORIG_DIRECT", b_ctx, b_pctx, b_zf, f5a_ctx, f5a_pctx, f5a_zf,
        df_l50, px52, m2_daily, avm_pair, l52_aux, bun_base,
        sw2_orig_dir, sub_orig_dir, orig_tbl=orig_tbl, use_zsxq_ctx=True,
    )
    res_map["L52_RECOMP_ORIG_PURETAPE_FL"] = apply_swapped_tables_and_eval(
        "L52_RECOMP_ORIG_PURETAPE_FL", b_ctx, b_pctx, b_zf, f5a_ctx, f5a_pctx, f5a_zf,
        df_l50, px52, m2_daily, avm_pair, l52_aux, bun_base,
        {"stock_k": orig_tbl["stock_sw2"], "unk_k": orig_tbl["unk_k"], "daily": dm_orig_sw2},
        {"mask_lo": orig_tbl["sub_mask"], "mask_hi": np.zeros_like(orig_tbl["sub_mask"]), "daily": dm_orig_sub,
         "orig_r_th_rk20": b_ctx["w4a"]["r_th_rk20"], "orig_has_th": b_ctx["w4a"]["r_th_rk20"] != 0.5},
        orig_tbl=orig_tbl, use_zsxq_ctx=False,
    )

    # 3. Build PIT 82 L2 & 32 L1 daily matrices (all-members & core-only active-members, with PIT flash_cnt)
    ml_meta = pd.read_parquet(MAINLINE_PQ, columns=["l2_id", "l1_id"]).drop_duplicates("l2_id")
    l2_to_l1 = dict(zip(ml_meta["l2_id"], ml_meta["l1_id"]))
    us_l2 = [L1_TO_US_SEC.get(l2_to_l1.get(lid, ""), None) for lid in tmaps["l2_ids"]]
    us_l1 = [L1_TO_US_SEC.get(lid, None) for lid in tmaps["l1_ids"]]
    K_L2, K_L1 = len(tmaps["l2_ids"]), len(tmaps["l1_ids"])

    fl2, fl1, flav = fl_proj["fl_l2"], fl_proj["fl_l1"], fl_proj["fl_av"]
    dm_l2_pri = compute_track_daily_matrices(mats, K_L2, stock_k=tmaps["l2_pri"], fl_cnt=fl2, fl_av=flav, us_secs=us_l2)
    dm_l2_pri_t12 = compute_track_daily_matrices(mats, K_L2, stock_k=tmaps["l2_pri"], active_mask=tmaps["active_t12_only"], fl_cnt=fl2, fl_av=flav, us_secs=us_l2)
    dm_l1_pri = compute_track_daily_matrices(mats, K_L1, stock_k=tmaps["l1_pri"], fl_cnt=fl1, fl_av=flav, us_secs=us_l1)
    dm_l2_sub = compute_track_daily_matrices(mats, K_L2, mask_lo=tmaps["l2_mlo"], mask_hi=tmaps["l2_mhi"], fl_cnt=fl2, fl_av=flav, us_secs=us_l2)
    dm_l1_sub = compute_track_daily_matrices(mats, K_L1, mask_lo=tmaps["l1_mask"], mask_hi=np.zeros_like(tmaps["l1_mask"]), fl_cnt=fl1, fl_av=flav, us_secs=us_l1)
    dm_l2_pri_ex_t4m2 = compute_track_daily_matrices(mats, K_L2, stock_k=tmaps["l2_pri"], active_mask=tmaps["active_ex_t4_m2"], fl_cnt=fl2, fl_av=flav, us_secs=us_l2)
    dm_l2_sub_ex_t4m2 = compute_track_daily_matrices(mats, K_L2, mask_lo=tmaps["l2_mlo"], mask_hi=tmaps["l2_mhi"], active_mask=tmaps["active_ex_t4_m2"], fl_cnt=fl2, fl_av=flav, us_secs=us_l2)
    dm_l2_sub_t12 = compute_track_daily_matrices(mats, K_L2, mask_lo=tmaps["l2_mlo"], mask_hi=tmaps["l2_mhi"], active_mask=tmaps["active_t12_only"], fl_cnt=fl2, fl_av=flav, us_secs=us_l2)

    sw2_82l2 = {"stock_k": tmaps["l2_pri"], "unk_k": -1, "daily": dm_l2_pri}
    sw2_82l2_t12 = {"stock_k": tmaps["l2_pri"], "unk_k": -1, "daily": dm_l2_pri_t12}
    sw2_32l1 = {"stock_k": tmaps["l1_pri"], "unk_k": -1, "daily": dm_l1_pri}
    l1_pack = {"stock_k": tmaps["l1_pri"], "daily": dm_l1_sub}
    sub_82l2 = {"mask_lo": tmaps["l2_mlo"], "mask_hi": tmaps["l2_mhi"], "daily": dm_l2_sub}
    sub_82l2_l1 = {"mask_lo": tmaps["l2_mlo"], "mask_hi": tmaps["l2_mhi"], "daily": dm_l2_sub, "l1_pack": l1_pack}
    sw2_82l2_d1 = {"stock_k": tmaps["l2_pri"], "unk_k": -1, "daily": dm_l2_pri_ex_t4m2}
    sub_82l2_d1 = {"mask_lo": tmaps["l2_mlo"], "mask_hi": tmaps["l2_mhi"], "daily": dm_l2_sub_ex_t4m2}
    sub_82l2_d2 = {"mask_lo": tmaps["l2_mlo"], "mask_hi": tmaps["l2_mhi"], "daily": dm_l2_sub_t12}

    # 4. Execute Exact 4 Pure Table-Swap Experiments (+ ZSXQ-preserved apples-to-apples & pure-no-ZSXQ)
    exps = [
        ("SWAP_A_SW2_TO_82L2", sw2_82l2, None, True),
        ("SWAP_A2_SW2_TO_82L2_CORE", sw2_82l2_t12, None, True),
        ("SWAP_B_SUB_TO_82L2", None, sub_82l2, True),
        ("SWAP_B2_SUB_TO_82L2_L1", None, sub_82l2_l1, True),
        ("SWAP_B_PURE_NOZSXQ", None, sub_82l2_l1, False),
        ("SWAP_C1_BOTH_82L2_82L2", sw2_82l2, sub_82l2, True),
        ("SWAP_C2_BOTH_32L1_82L2", sw2_32l1, sub_82l2_l1, True),
        ("SWAP_C_PURE_NOZSXQ", sw2_32l1, sub_82l2_l1, False),
        ("SWAP_D1_82L2_EX_T4_MISS2", sw2_82l2_d1, sub_82l2_d1, True),
        ("SWAP_D2_82L2_T12_ONLY", sw2_82l2_t12, sub_82l2_d2, True),
    ]
    for eid, sw2_p, sub_p, use_z in exps:
        res_map[eid] = apply_swapped_tables_and_eval(
            eid, b_ctx, b_pctx, b_zf, f5a_ctx, f5a_pctx, f5a_zf,
            df_l50, px52, m2_daily, avm_pair, l52_aux, bun_base,
            sw2_p, sub_p, orig_tbl=orig_tbl, use_zsxq_ctx=use_z,
        )

    trunc_info = verify_trunc24_zero_drift(px52, dm_l2_pri, dm_l2_sub)
    res_df = pd.DataFrame([v["row"] for v in res_map.values()])
    res_df.to_csv(OUT_DIR / "pure_table_swap_results.csv", index=False)
    diffs_df = build_2026_trade_diffs(res_map["L52_FROZEN_PARITY"]["ew26"], res_map["L52_FROZEN_PARITY"]["act26"], res_map)
    diffs_df.to_csv(OUT_DIR / "pure_table_swap_2026_diffs.csv", index=False)
    write_report(res_df, diffs_df, trunc_info)
    print(f"=== Done all {len(res_df)} experiments + trunc24 check in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
