#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""us_chain_split_lib.py — Strictly PIT US-chain taxonomy variants & L4.7 context rebuilder."""
from __future__ import annotations

import glob
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
US_DB = DATA_DIR / "us_price_db"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
P2_DIR = ROOT / "sim-portfolio/backtests_astock2/l46_pol_rerank_and_t2_branch_entry_20261204"
W2_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_missed_wave2_sub_zsxq_5m_20261204"
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
W8_DIR = ROOT / "sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild"

for p in (str(W2_DIR), str(P2_DIR), str(PROD_DIR), str(W8_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import l41_theme_taxonomy as tax  # noqa: E402
from w10_common import W8_CACHE, load_parquet_sharded  # noqa: E402
from l43_common import B1_SPEC, compute_daily_max_nonclx_sc, compute_row_sw2_flags, prepare_l41_extras, score_l41_scheme  # noqa: E402
from l45_common import extract_row_greeks_aligned  # noqa: E402
from l46_w4a_features import build_wave4a_features  # noqa: E402
from l46_w4b_features import _load_full_fund_crowding, _load_top50_active_pm_pit  # noqa: E402
from l46_w5_notices import load_pit_notice_flags  # noqa: E402
from l46_w1_common import build_row_maps  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402
import _w8_policy_us_lib as w8lib  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE_CHAINS: dict[int, list[str]] = {k: list(v) for k, v in tax.US_CHAINS.items()}
V1_CHAINS: dict[int, list[str]] = {
    **BASE_CHAINS,
    6: ["GC_F", "NEM", "AEM", "WPM", "FNV", "RGLD"],
    8: ["FCX", "SCCO", "TECK", "AA", "ALB", "SQM", "MP"],
    9: ["CL_F", "XOM", "CVX", "COP", "SLB", "EOG", "OXY"],
}
V2_CHAINS: dict[int, list[str]] = {
    **BASE_CHAINS,
    6: ["GC_F", "NEM", "AEM", "WPM", "FNV", "RGLD"],
    8: ["FCX", "SCCO", "XOM", "CVX", "CL_F"],
}


def map_v1(sw2: str, sub_id: str = "", kpl_plate: str = "") -> int:
    s2 = str(sw2 or "")
    if s2 in ("通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ"): return 0
    if s2 in ("半导体", "电子化学品Ⅱ", "其他电子Ⅱ"): return 1
    if s2 in ("电网设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "自动化设备", "电力"): return 2
    if s2 in ("电池", "光伏设备", "风电设备", "乘用车", "商用车", "汽车零部件"): return 3
    if s2 in ("消费电子", "光学光电子"): return 4
    if s2 in ("化学制药", "生物制品", "医疗服务", "医疗器械", "中药Ⅱ"): return 5
    if s2 == "贵金属": return 6
    if s2 in ("航空装备Ⅱ", "航天装备Ⅱ", "军工电子Ⅱ", "航海装备Ⅱ"): return 7
    if s2 in ("工业金属", "小金属", "能源金属"): return 8
    if s2 in ("油服工程", "炼化及贸易", "油气开采Ⅱ", "煤炭开采", "化学原料", "农化制品"): return 9
    txt = f"{sub_id} {kpl_plate}"
    if any(k in txt for k in ("算力", "光模块", "光通信", "CPO", "液冷", "AI", "人工智能", "大模型", "服务器")): return 0
    if any(k in txt for k in ("芯片", "半导体", "存储", "光刻", "PCB")): return 1
    if any(k in txt for k in ("机器人", "电网", "特高压", "自动化", "电力")): return 2
    if any(k in txt for k in ("锂电池", "固态电池", "储能", "光伏", "新能源车", "无人驾驶")): return 3
    if any(k in txt for k in ("消费电子", "苹果", "果链", "AR", "VR")): return 4
    if any(k in txt for k in ("医药", "创新药", "医疗", "CXO")): return 5
    if any(k in txt for k in ("SUB_GOLD_PRECIOUS", "黄金", "白银", "贵金属")): return 6
    if any(k in txt for k in ("商业航天", "低空", "军工", "卫星", "航空")): return 7
    if any(k in txt for k in ("SUB_COPPER_ALUMINUM", "SUB_RAREEARTH_MINOR_METAL", "有色", "稀土", "铜", "铝", "锂矿")): return 8
    if any(k in txt for k in ("SUB_OIL_GAS", "SUB_COAL_THERMAL", "SUB_CHEMICAL_CYCLICAL", "油气", "石油", "煤炭", "化工")): return 9
    return -1


def map_v2(sw2: str, sub_id: str = "", kpl_plate: str = "") -> int:
    c = map_v1(sw2, sub_id, kpl_plate)
    return 8 if c == 9 else c


def load_us_chain_ctx_pit(cal: np.ndarray, cutoff: str, chains: dict[int, list[str]]) -> dict[str, np.ndarray]:
    """Load US chain returns strictly <= cutoff and strictly us_dt <= trade_date - 1d."""
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    T = len(cal_l)
    aux_skip = {"SMH", "SOXX", "ROBO", "LIT", "TAN", "XLV", "IBB", "COPX", "XLE", "ITA", "PPA", "GC_F", "HG_F", "CL_F"}
    eq_tks = sorted({t for lst in chains.values() for t in lst if t not in aux_skip})
    us = pd.read_parquet(
        US_DB / "all_daily.parquet",
        columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", eq_tks), ("date", ">=", pd.Timestamp("2020-01-01")), ("date", "<=", pd.Timestamp(cutoff))],
    )
    us["us_dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    frames = [us[us["us_dt"] <= cutoff][["us_dt", "ticker", "adj_close"]]]
    for folder, tlist in [
        ("benchmarks", ["SPY", "QQQ"]),
        ("commodities", ["GC_F", "HG_F", "CL_F"]),
        ("sectors", ["SMH", "SOXX", "ROBO", "LIT", "TAN", "XLV", "IBB", "COPX", "XLE", "ITA", "PPA"]),
    ]:
        for tk in tlist:
            p = US_DB / folder / f"{tk}.parquet"
            if not p.exists():
                continue
            b = pd.read_parquet(p).reset_index()
            dc = "date" if "date" in b.columns else ("Date" if "Date" in b.columns else b.columns[0])
            sdt = pd.to_datetime(b[dc])
            if isinstance(sdt.dtype, pd.DatetimeTZDtype):
                sdt = sdt.dt.tz_localize(None)
            b["us_dt"] = sdt.dt.strftime("%Y-%m-%d")
            b = b[(b["us_dt"] >= "2020-01-01") & (b["us_dt"] <= cutoff)].copy()
            pxc = "adj_close" if "adj_close" in b.columns else "close"
            b["ticker"] = tk
            frames.append(b[["us_dt", "ticker", pxc]].rename(columns={pxc: "adj_close"}))
    dfu = pd.concat(frames, ignore_index=True).sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"])
    g = dfu.groupby("ticker", sort=False)
    ac = dfu["adj_close"].astype(np.float64)
    dfu["r1"] = ac / g["adj_close"].shift(1) - 1.0
    dfu["r20"] = ac / g["adj_close"].shift(20) - 1.0
    dfu["r60"] = ac / g["adj_close"].shift(60) - 1.0

    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime(cal_l) - pd.Timedelta(days=1)})
    aligned = {}
    for tk, sub in dfu.groupby("ticker", sort=False):
        sub = sub.sort_values("us_dt").copy()
        sub["us_ts"] = pd.to_datetime(sub["us_dt"])
        m = pd.merge_asof(cal_df, sub[["us_ts", "r1", "r20", "r60"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
        aligned[tk] = {k: m[k].to_numpy(np.float32) for k in ("r1", "r20", "r60")}
    spy = aligned["SPY"]
    n_cid = max(chains.keys()) + 1
    out = {k: np.full((T, n_cid), np.nan, dtype=np.float32) for k in ("r1", "r20", "r60", "ex20")}
    for cid, mbs in chains.items():
        with np.errstate(all="ignore"):
            for k in ("r1", "r20", "r60"):
                out[k][:, cid] = np.nanmean([aligned[t][k] for t in mbs if t in aligned], axis=0)
        out["ex20"][:, cid] = out["r20"][:, cid] - spy["r20"]
    return out


def load_w8_aux_for_pool(df: pd.DataFrame, cutoff: str, pool_mode: str) -> dict[str, Any]:
    """Load exact row-aligned W8 ch1/ch2/best_sub/kpl/zt_plates/pol_hit aux for df."""
    a8 = load_parquet_sharded(W8_CACHE / f"w8_feat_1a_{pool_mode}.parquet", columns=["date", "code6", "trig_ch1", "trig_ch2", "trig_ch3"])
    b8 = load_parquet_sharded(W8_CACHE / f"w8_feat_1b_{pool_mode}.parquet", columns=["best_sub_id", "kpl_best_plate"])
    w8_df = pd.concat([a8, b8], axis=1)
    w8_df["key"] = w8_df["date"].astype(str) + "_" + w8_df["code6"].astype(str).str.zfill(6)
    df_keys = df["date"].astype(str) + "_" + df["code6"].astype(str).str.zfill(6)
    w8_map = w8_df.set_index("key")
    m_w8 = (df["in_w8"].to_numpy() == 1)
    aligned = w8_map.reindex(df_keys[m_w8])
    assert len(aligned) == int(m_w8.sum()) and aligned["trig_ch1"].notna().all(), "W8 key alignment mismatch!"

    con_zt = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    zt_df = pd.read_sql_query("SELECT trade_date, sec_code, plate_name FROM zt_micro_tape WHERE trade_date <= ?", con_zt, params=(cutoff,))
    con_zt.close()
    zt_df["c6"] = zt_df["sec_code"].astype(str).str[:6].str.zfill(6)
    zt_df = zt_df.drop_duplicates(["trade_date", "c6"], keep="last")
    zt_pl = {(str(r.trade_date)[:10], r.c6): str(r.plate_name or "") for r in zt_df.itertuples(index=False)}

    return {
        "m_w8": m_w8,
        "trig_ch1": aligned["trig_ch1"].to_numpy(np.int8),
        "trig_ch2": aligned["trig_ch2"].to_numpy(np.int8),
        "best_sub_id": aligned["best_sub_id"].astype(str).to_numpy(),
        "kpl_best_plate": aligned["kpl_best_plate"].astype(str).to_numpy(),
        "zt_pl": zt_pl,
    }


def rebuild_ctx_for_us_variant(
    base_ctx: dict[str, Any], base_pctx: dict[str, Any], base_zf: dict[str, Any],
    w8_aux: dict[str, Any], cutoff: str, chains: dict[int, list[str]], map_fn: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Rebuild strictly PIT context for a modified US_CHAINS + map_sw2_to_us_cid variant."""
    from l46_w4a_features import _load_pit_coverage
    from l46_final_common import DATA_DIR

    b0 = base_ctx["b"]
    px = b0["px"]
    cal = px["dates"]
    T = int(px["T"])
    df = b0["df"].copy()

    us_ctx = load_us_chain_ctx_pit(cal, cutoff, chains)
    pol_ctx = w8lib.load_strict_policy_ctx(cal, cutoff)

    m_w8 = w8_aux["m_w8"]
    idx_w8 = np.flatnonzero(m_w8)
    ti_w8 = df["sig_ti"].to_numpy(np.int32)[idx_w8]
    jj_w8 = df["j"].to_numpy(np.int32)[idx_w8]

    ctx43 = b0["ctx43"]
    stock_sw2 = ctx43["stock_sw2"]
    sw2_list = [str(x) for x in ctx43["sw2_list"]]
    K2 = len(sw2_list)

    sw2_has_dom_pol = np.zeros((T, K2), dtype=bool)
    for dom, sw_tup in tax.POL_SW2_MAP.items():
        sids = [i for i, s in enumerate(sw2_list) if str(s) in sw_tup]
        if sids:
            sw2_has_dom_pol[:, sids] |= (pol_ctx["dom_5d"][dom] > 0)[:, None]
    pol_macro_day = (pol_ctx["rescue_5d"] >= 1.5) | (pol_ctx["top_auth_5d"] >= 1.5)
    sw2_us_cid = np.array([map_fn(s) for s in sw2_list], dtype=np.int8)

    s2 = stock_sw2[ti_w8, jj_w8]
    s2_safe = np.maximum(s2, 0)
    pol_hit = np.where(s2 >= 0, sw2_has_dom_pol[ti_w8, s2_safe], False) | pol_macro_day[ti_w8]
    ucid_init = np.where(s2 >= 0, sw2_us_cid[s2_safe], -1)
    ur20_init = np.where(ucid_init >= 0, us_ctx["r20"][ti_w8, np.maximum(ucid_init, 0)], np.nan)
    ret_w8 = df["ret"].fillna(0.0).to_numpy(np.float32)[idx_w8]
    r20_w8 = df["ret_20d"].fillna(0.0).to_numpy(np.float32)[idx_w8]
    r60_w8 = df["ret_60d"].fillna(0.0).to_numpy(np.float32)[idx_w8]
    dma20_w8 = df["dist_ma20"].fillna(-1.0).to_numpy(np.float32)[idx_w8]
    us_hit = (ur20_init >= 0.04) & ((ur20_init - r20_w8) >= 0.04) & (dma20_w8 >= -0.015)
    new_ch3 = ((pol_hit & (ret_w8 >= 0.015)) | (us_hit & (ret_w8 >= 0.015))).astype(np.int8)
    new_in_w8 = ((w8_aux["trig_ch1"] == 1) | (w8_aux["trig_ch2"] == 1) | (new_ch3 == 1)).astype(np.int8)

    ds_w8 = df["date"].astype(str).to_numpy()[idx_w8]
    c6_w8 = df["code6"].astype(str).str.zfill(6).to_numpy()[idx_w8]
    sw2_w8 = df["sw2"].astype(str).to_numpy()[idx_w8]
    zt_pl = w8_aux["zt_pl"]
    new_cids = np.array([
        map_fn(sw, bs, f"{kp} {zt_pl.get((d, c), '')}")
        for d, c, sw, bs, kp in zip(ds_w8, c6_w8, sw2_w8, w8_aux["best_sub_id"], w8_aux["kpl_best_plate"])
    ], dtype=np.int8)

    valid_us = new_cids >= 0
    us_cs = np.maximum(new_cids, 0)
    ur1 = np.where(valid_us, np.nan_to_num(us_ctx["r1"][ti_w8, us_cs], nan=0.0), 0.0).astype(np.float32)
    ur20 = np.where(valid_us, np.nan_to_num(us_ctx["r20"][ti_w8, us_cs], nan=0.0), 0.0).astype(np.float32)
    ur60 = np.where(valid_us, np.nan_to_num(us_ctx["r60"][ti_w8, us_cs], nan=0.0), 0.0).astype(np.float32)
    uex20 = np.where(valid_us, np.nan_to_num(us_ctx["ex20"][ti_w8, us_cs], nan=0.0), 0.0).astype(np.float32)

    in_w8_all = df["in_w8"].to_numpy(np.int8).copy(); in_w8_all[idx_w8] = new_in_w8
    cid_all = df["us_cid"].to_numpy(np.float32).copy(); cid_all[idx_w8] = new_cids.astype(np.float32)
    r1_all = df["us_chain_r1"].to_numpy(np.float32).copy(); r1_all[idx_w8] = ur1
    ex20_all = df["us_chain_ex20"].to_numpy(np.float32).copy(); ex20_all[idx_w8] = uex20
    sc20_all = df["us_scissor_20d"].to_numpy(np.float32).copy(); sc20_all[idx_w8] = np.where(valid_us, ur20 - r20_w8, 0.0).astype(np.float32)
    sc60_all = df["us_scissor_60d"].to_numpy(np.float32).copy(); sc60_all[idx_w8] = np.where(valid_us, ur60 - r60_w8, 0.0).astype(np.float32)

    df["in_w8"] = in_w8_all
    df["us_cid"] = cid_all
    df["us_chain_r1"] = r1_all
    df["us_chain_ex20"] = ex20_all
    df["us_scissor_20d"] = sc20_all
    df["us_scissor_60d"] = sc60_all

    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, B1_SPEC)
    flags43 = compute_row_sw2_flags(df, ctx43)
    max_sc = compute_daily_max_nonclx_sc(df, sc0, flags43["is_climax"], ctx43["T"], B1_SPEC["thr"])
    greeks = extract_row_greeks_aligned(px, df, sc0 >= 95.0)
    b_new = {
        **b0, "df": df, "feat": feat, "extras": extras,
        "sc0": sc0, "hd0": hd0, "br0": br0, "rc0": rc0, "tr0": tr0,
        "max_sc": max_sc, "greeks": greeks,
    }

    w4a_new = dict(base_ctx["w4a"])
    w45_new = dict(base_ctx["w45"])
    brok_1y, zsxq_90, tot_mv = _load_pit_coverage(df, sc0 >= 85.0, cutoff)
    w4a_new["brok_1y"] = brok_1y; w4a_new["zsxq_90"] = zsxq_90; w4a_new["tot_mv"] = tot_mv

    ds_all = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    ti_all = w45_new["ti"]
    m_work = (sc0 >= 75.0) | (w45_new["is_overseas"] & (w45_new["ret"] >= 0.025))
    work_idx = np.flatnonzero(m_work)
    target_c6 = set(c6_all[work_idx])
    full_fc, full_hp = _load_full_fund_crowding(ds_all, c6_all, work_idx, target_c6, cutoff)
    pm_d = _load_top50_active_pm_pit(ds_all, c6_all, work_idx, target_c6, cutoff)
    fc_df = pd.read_parquet(DATA_DIR / "feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "float_mv_yi"], filters=[("date", "<=", cutoff)])
    fc_df = fc_df[fc_df["code6"].isin(target_c6)].drop_duplicates(["date", "code6"])
    m_fc = pd.DataFrame({"date": ds_all[work_idx], "code6": c6_all[work_idx]}).merge(fc_df, on=["date", "code6"], how="left")
    fmv = np.full(len(df), 50.0, dtype=np.float32)
    fmv[work_idx] = pd.to_numeric(m_fc["float_mv_yi"], errors="coerce").fillna(50.0).to_numpy(np.float32)
    pm_nhr = (pm_d["pm1_nh"] / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    pm_cr = (pm_d["pm1_cnt"] / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    act_pure = np.clip(0.60 * np.clip(pm_nhr / 0.40, 0.0, 1.0) + 0.40 * np.clip(pm_cr / 0.55, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    act_sizable = (act_pure * np.clip((fmv - 60.0) / 100.0, 0.0, 1.0) * np.clip((base_ctx["w2"]["rt20"] - 1.8) / 2.2, 0.0, 1.0)).astype(np.float32)
    nf = load_pit_notice_flags(cal, work_idx, target_c6, c6_all, ti_all, cutoff)
    w45_new.update({"full_fc": full_fc, "full_hp": full_hp, **pm_d, "act_pure": act_pure, "act_sizable": act_sizable, **nf})
    w45_new["clean_base"] = (df["in_w8"].to_numpy(np.float32) == 1) & (df["buyable_t1o"].to_numpy(np.float32) == 1) & (df["reg_risk_10d"].to_numpy(np.float32) == 0) & (df["is_yizi"].to_numpy(np.float32) == 0) & (df["is_zt"].to_numpy(np.float32) == 0)

    rmaps = build_row_maps(b_new, sc0 >= 75.0)
    jj_all = df["j"].to_numpy(np.int32)
    row_lookup = {(int(ti_all[i]), int(jj_all[i])): i for i in np.flatnonzero(sc0 >= 50.0)}
    pctx_new = {**base_pctx, "row_lookup": row_lookup}
    zf_new = {**base_zf, "zsxq_90": zsxq_90.astype(np.int32)}
    return {"b": b_new, "w2": base_ctx["w2"], "w4a": w4a_new, "w45": w45_new, "rmaps": rmaps}, pctx_new, zf_new
