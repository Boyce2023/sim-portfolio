"""Strict-PIT feature alignment and full-candidate-pool score modifiers for Factor 1 & Factor 2."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SEESAW_PQ = ROOT / "sim-portfolio/backtests_astock2/midboard_wipeout_vs_beta_seesaw_20261208/daily_seesaw_panel.parquet"
STK_LEAD_PQ = ROOT / "sim-portfolio/backtests_astock2/lead_factor_l47_audit_20261208/stock_lead_flags.parquet"
SW2_LEAD_PQ = ROOT / "sim-portfolio/backtests_astock2/lead_factor_l47_audit_20261208/sw2_lead_flags.parquet"

VARIANT_IDS = [
    "V0_BASE",
    "F1a_BIGCAP_BOOST_3",
    "F1b_BIGCAP_BOOST_5",
    "F1c_MLSURGE_BOOST_3",
    "F1d_WIPE_RED_BOOST_3",
    "F1e_WIPE_GRN_PEN_5",
    "F1f_WEAK_SMCAP_PEN_5",
    "F2a_STK_LEAD_BOOST_3",
    "F2b_SW2_LEAD2_BOOST_3",
    "F2c_SW2_LEAD1_BOOST_3",
    "F2d_LEAD_RERANK_ONLY",
    "F2e_LEAD_ANTI_PEN_5",
    "F2f_SW2_LEAD_VETO",
    "F12_POS_COMBO",
    "F12_DEF_COMBO",
]


def build_aligned_flags(ctx: dict, cutoff: str) -> dict[str, np.ndarray]:
    """Build strictly causal arrays aligned 1-to-1 with ctx['b']['df'] rows (cutoff enforced)."""
    df_b = ctx["b"]["df"]
    dates = list(ctx["b"]["px"]["dates"])
    n_rows = len(df_b)
    ti = df_b["sig_ti"].to_numpy(np.int32)
    dt_arr = np.array([str(dates[i])[:10] for i in ti], dtype=object)
    codes_all = list(ctx["b"]["px"]["codes"])
    if "code6" in df_b.columns:
        c6_arr = df_b["code6"].astype(str).str[:6].str.zfill(6).to_numpy(dtype=object)
    elif "code" in df_b.columns:
        c6_arr = df_b["code"].astype(str).str[:6].str.zfill(6).to_numpy(dtype=object)
    elif "ticker" in df_b.columns:
        c6_arr = df_b["ticker"].astype(str).str[:6].str.zfill(6).to_numpy(dtype=object)
    else:
        ci = df_b["ci"].to_numpy(np.int32)
        c6_arr = np.array([str(codes_all[i])[:6].zfill(6) for i in ci], dtype=object)
    if "sw2" in df_b.columns:
        sw2_arr = df_b["sw2"].astype(str).to_numpy(dtype=object)
    else:
        sw_df = pd.read_parquet(ROOT / "sim-portfolio/data/v3_deps/sw_2021_pit_clean.parquet")
        cc = "code" if "code" in sw_df.columns else [c for c in sw_df.columns if "code" in c.lower()][0]
        s2c = next(c for c in sw_df.columns if "sw2" in c.lower() and ("name" in c.lower() or sw_df[c].dtype == object))
        sw_df["c6"] = sw_df[cc].astype(str).str[:6].str.zfill(6)
        smap = sw_df.drop_duplicates("c6", keep="last").set_index("c6")[s2c].to_dict()
        sw2_arr = np.array([str(smap.get(c, "UNK")) for c in c6_arr], dtype=object)

    # Load Factor 1 daily panel strictly <= cutoff and compute causal rolling quantiles
    pan = pd.read_parquet(SEESAW_PQ)
    pan = pan[pan.index <= cutoff].copy()
    pan["t50_sh_q75"] = pan["top50_amt_sh"].rolling(120, min_periods=40).quantile(0.75)
    pan["t50_sh_q25"] = pan["top50_amt_sh"].rolling(120, min_periods=40).quantile(0.25)
    pan["ml_q75"] = pan["mainline_surge_p95"].rolling(120, min_periods=40).quantile(0.75)
    wipe = (pan["cand34_cnt"] >= 3) & (pan["promo34_cnt"] == 0)
    pan["wipe_red5"] = (wipe & (pan["c3_ret"] > 0)).rolling(5, min_periods=1).max().fillna(0).astype(int)
    pan["wipe_grn5"] = (wipe & (pan["c3_ret"] <= 0)).rolling(5, min_periods=1).max().fillna(0).astype(int)
    pan["f1_bigcap"] = ((pan["top50_scissor_5d"] >= 0.03) | (pan["top50_amt_sh"] >= pan["t50_sh_q75"])).astype(int)
    pan["f1_mlsurge"] = ((pan["mainline_surge_p95"] >= pan["ml_q75"]) & (pan["c3_ret"] > 0)).astype(int)
    pan["f1_weak_sm"] = ((pan["c3_ret"] < 0) & (pan["top50_amt_sh"] <= pan["t50_sh_q25"])).astype(int)

    d_map = {k: pan[k].to_dict() for k in ("f1_bigcap", "f1_mlsurge", "wipe_red5", "wipe_grn5", "f1_weak_sm")}
    out = {k: np.array([d_map[k].get(d, 0) for d in dt_arr], dtype=np.int8) for k in d_map}

    # Load Factor 2 stock & SW2 lead flags strictly <= cutoff
    sl = pd.read_parquet(STK_LEAD_PQ)
    sl = sl[sl["date"] <= cutoff]
    stk_ct_set = set(zip(sl.loc[sl["lead_ct"], "date"], sl.loc[sl["lead_ct"], "code6"]))
    out["stk_lead_ct"] = np.array([(d, c) in stk_ct_set for d, c in zip(dt_arr, c6_arr)], dtype=np.int8)

    swl = pd.read_parquet(SW2_LEAD_PQ)
    swl = swl[swl["date"] <= cutoff]
    sw_cnt_map = dict(zip(zip(swl["date"], swl["sw2"]), swl["sw_lead_cnt"].astype(int)))
    sw_res_map = dict(zip(zip(swl["date"], swl["sw2"]), swl["sw_resil"].astype(int)))
    out["sw2_lead_cnt"] = np.array([sw_cnt_map.get((d, s), 0) for d, s in zip(dt_arr, sw2_arr)], dtype=np.int16)
    out["sw2_resil"] = np.array([sw_res_map.get((d, s), 0) for d, s in zip(dt_arr, sw2_arr)], dtype=np.int8)
    assert len(out["stk_lead_ct"]) == n_rows
    return out


def apply_twofactor_variant(vid: str, sc0: np.ndarray, br: np.ndarray, flg: dict[str, np.ndarray]) -> np.ndarray:
    sc = sc0.astype(np.float64).copy()
    np_m = (br != "POL") & (sc > -1e8)
    if vid == "V0_BASE":
        return sc
    if vid == "F1a_BIGCAP_BOOST_3":
        sc[np_m & (flg["f1_bigcap"] == 1)] += 3.0
    elif vid == "F1b_BIGCAP_BOOST_5":
        sc[np_m & (flg["f1_bigcap"] == 1)] += 5.0
    elif vid == "F1c_MLSURGE_BOOST_3":
        sc[np_m & (flg["f1_mlsurge"] == 1)] += 3.0
    elif vid == "F1d_WIPE_RED_BOOST_3":
        sc[np_m & (flg["wipe_red5"] == 1)] += 3.0
    elif vid == "F1e_WIPE_GRN_PEN_5":
        sc[np_m & (flg["wipe_grn5"] == 1)] -= 5.0
    elif vid == "F1f_WEAK_SMCAP_PEN_5":
        sc[np_m & (flg["f1_weak_sm"] == 1)] -= 5.0
    elif vid == "F2a_STK_LEAD_BOOST_3":
        sc[np_m & (flg["stk_lead_ct"] == 1)] += 3.0
    elif vid == "F2b_SW2_LEAD2_BOOST_3":
        sc[np_m & (flg["sw2_lead_cnt"] >= 2)] += 3.0
    elif vid == "F2c_SW2_LEAD1_BOOST_3":
        sc[np_m & (flg["sw2_lead_cnt"] >= 1)] += 3.0
    elif vid == "F2d_LEAD_RERANK_ONLY":
        m_pass = np_m & (sc >= 95.0) & ((flg["stk_lead_ct"] == 1) | (flg["sw2_lead_cnt"] >= 1))
        sc[m_pass] += 2.0
    elif vid == "F2e_LEAD_ANTI_PEN_5":
        m_anti = np_m & ((flg["stk_lead_ct"] == 1) | ((flg["sw2_lead_cnt"] >= 2) & (flg["sw2_resil"] == 1)))
        sc[m_anti] -= 5.0
    elif vid == "F2f_SW2_LEAD_VETO":
        sc[np_m & (flg["sw2_lead_cnt"] == 0)] = -1e9
    elif vid == "F12_POS_COMBO":
        sc[np_m & (flg["f1_bigcap"] == 1)] += 3.0
        sc[np_m & (flg["sw2_lead_cnt"] >= 1)] += 2.0
    elif vid == "F12_DEF_COMBO":
        sc[np_m & (flg["wipe_grn5"] == 1)] -= 5.0
        m_anti = np_m & ((flg["stk_lead_ct"] == 1) | ((flg["sw2_lead_cnt"] >= 2) & (flg["sw2_resil"] == 1)))
        sc[m_anti] -= 5.0
    return sc
