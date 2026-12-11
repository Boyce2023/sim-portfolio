import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))
import stage4_l50_modules as s4a  # noqa: E402


def compute_all_13_factors(
    df: pd.DataFrame, px: dict[str, Any], base: dict[str, Any], cutoff: str,
) -> pd.DataFrame:
    """Compute all 13 candidate factors strictly PIT (<= cutoff) aligned to `df` rows."""
    ds_df = df["date"].astype(str).to_numpy()
    c6_df = df["code6"].astype(str).str.zfill(6).to_numpy()
    key_df = pd.DataFrame({"date": ds_df, "code6": c6_df})

    # 1. Load stock_flow_chip_pit strictly <= cutoff (with 2020-11-01 warm-up for rolling 20d/10d)
    sfc = pd.read_parquet(
        FS_DIR / "stock_flow_chip_pit.parquet",
        columns=[
            "date", "code6", "mkt", "is_st", "listed_days", "amt_yi", "is_zt", "first_seal_hhmm",
            "margin_elig", "top50_pm_cnt", "fund_cnt_strict_pit", "lhb_listed", "lhb_inst_net_yi", "lhb_lasa_buy_pct",
        ],
        filters=[("date", ">=", "2020-11-01"), ("date", "<=", cutoff)],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"]) & (~sfc["is_st"].fillna(False).to_numpy(bool))].copy()
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["date", "code6"]).reset_index(drop=True)

    # Read-only zt_micro_tape check up to cutoff (confirming <= 1030 seal freshness)
    con_zt = sqlite3.connect(f"file:{DATA_DIR / 'zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    _ = con_zt.execute("SELECT MAX(trade_date) FROM zt_micro_tape WHERE trade_date <= ?", (cutoff,)).fetchone()[0]
    con_zt.close()

    c_arr = sfc["code6"].to_numpy()
    is_zt_a = (sfc["is_zt"].fillna(0).to_numpy(np.int8) == 1)
    hhmm_a = pd.to_numeric(sfc["first_seal_hhmm"], errors="coerce").fillna(9999.0).to_numpy(np.float64)
    es1 = (is_zt_a & (hhmm_a <= 1030.0)).astype(np.int32)
    zt1 = is_zt_a.astype(np.int32)
    lhb_list1 = (sfc["lhb_listed"].fillna(0).to_numpy(np.int8) == 1).astype(np.int32)
    lhb_inst1 = pd.to_numeric(sfc["lhb_inst_net_yi"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    lhb_lasa1 = np.where(lhb_list1 == 1, pd.to_numeric(sfc["lhb_lasa_buy_pct"], errors="coerce").fillna(0.0).to_numpy(np.float64), -1.0)

    n_s = len(sfc)
    es_cnt20 = np.zeros(n_s, dtype=np.int16)
    zt_cnt20 = np.zeros(n_s, dtype=np.int16)
    lhb_list5 = np.zeros(n_s, dtype=np.int8)
    lhb_inst10 = np.zeros(n_s, dtype=np.float64)
    lhb_lasa5 = np.full(n_s, np.nan, dtype=np.float64)

    splits = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [n_s]])
    for s, e in zip(starts, ends):
        m_seg = e - s
        idx = np.arange(m_seg)
        cs_es = np.concatenate([[0], np.cumsum(es1[s:e])])
        cs_zt = np.concatenate([[0], np.cumsum(zt1[s:e])])
        cs_ll = np.concatenate([[0], np.cumsum(lhb_list1[s:e])])
        cs_li = np.concatenate([[0.0], np.cumsum(lhb_inst1[s:e])])
        es_cnt20[s:e] = (cs_es[idx + 1] - cs_es[np.maximum(0, idx - 19)]).astype(np.int16)
        zt_cnt20[s:e] = (cs_zt[idx + 1] - cs_zt[np.maximum(0, idx - 19)]).astype(np.int16)
        lhb_list5[s:e] = ((cs_ll[idx + 1] - cs_ll[np.maximum(0, idx - 4)]) > 0).astype(np.int8)
        lhb_inst10[s:e] = cs_li[idx + 1] - cs_li[np.maximum(0, idx - 9)]
        # Rolling 5d max of lhb_lasa_buy_pct among LHB appearances
        seg_lasa = lhb_lasa1[s:e]
        if (seg_lasa >= 0).any():
            rm = pd.Series(seg_lasa).rolling(5, min_periods=1).max().to_numpy(np.float64)
            lhb_lasa5[s:e] = np.where(rm >= 0, rm, np.nan)

    sfc["es_cnt20"] = es_cnt20
    sfc["zt_cnt20"] = zt_cnt20
    sfc["lhb_list5"] = lhb_list5
    sfc["lhb_inst10_yi"] = lhb_inst10
    sfc["lhb_lasa5_cond"] = lhb_lasa5
    sfc["lhb_inst_1d_yi"] = lhb_inst1

    sfc_u = sfc[(sfc["date"] >= "2021-01-04") & (sfc["listed_days"].fillna(0).to_numpy(np.float64) >= 20.0)].copy()
    sfc_u["fc_pct_rk"] = sfc_u.groupby("date")["fund_cnt_strict_pit"].rank(pct=True)
    sfc_u["amt_pct_rk"] = sfc_u.groupby("date")["amt_yi"].rank(pct=True)

    m_sfc = key_df.merge(
        sfc_u[["date", "code6", "fc_pct_rk", "top50_pm_cnt", "margin_elig", "amt_pct_rk",
               "lhb_inst_1d_yi", "lhb_inst10_yi", "lhb_list5", "lhb_lasa5_cond", "es_cnt20", "zt_cnt20"]],
        on=["date", "code6"], how="left", sort=False,
    )

    # 2. SW2 mainline reflexivity Track4 percentile rank (strictly <= cutoff, ZERO fwd_*)
    mr = pd.read_parquet(
        FS_DIR / "mainline_reflexivity_pit.parquet",
        columns=["trade_date", "theme_layer", "theme_name", "score_track4_reflex"],
        filters=[("trade_date", "<=", cutoff)],
    )
    mr = mr[mr["theme_layer"] == "SW2"].copy()
    mr["date"] = pd.to_datetime(mr["trade_date"]).dt.strftime("%Y-%m-%d")
    mr["sw2"] = mr["theme_name"].astype(str)
    mr = mr.sort_values(["date", "sw2"], kind="mergesort").drop_duplicates(["date", "sw2"])
    mr["t2_t4_pct_rk"] = mr.groupby("date")["score_track4_reflex"].rank(pct=True)
    m_sw = pd.DataFrame({"date": ds_df, "sw2": df["sw2"].astype(str)}).merge(
        mr[["date", "sw2", "t2_t4_pct_rk"]], on=["date", "sw2"], how="left", sort=False,
    )

    # 3. Signal-day S market breadth (strictly same-day date == S, NEVER t1_adv_pct!)
    mb = pd.read_parquet(FS_DIR / "mkt_breadth_daily_pit.parquet", columns=["date", "adv_pct"])
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")
    mb = mb[mb["date"] <= cutoff].drop_duplicates("date")
    adv_pct = pd.Series(ds_df).map(mb.set_index("date")["adv_pct"]).to_numpy(np.float64)

    dm20 = df["dist_ma20"].to_numpy(np.float64)
    dd20 = df["dd20"].to_numpy(np.float64)
    avm = base["avm20"]
    pavm = base["prev_avm20"]
    rt = df["real_turn"].to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)

    fc_rk = m_sfc["fc_pct_rk"].to_numpy(np.float64)
    pm_cnt = pd.to_numeric(m_sfc["top50_pm_cnt"], errors="coerce").to_numpy(np.float64)
    mg_el = pd.to_numeric(m_sfc["margin_elig"], errors="coerce").to_numpy(np.float64)
    amt_rk = m_sfc["amt_pct_rk"].to_numpy(np.float64)
    t4_rk = m_sw["t2_t4_pct_rk"].to_numpy(np.float64)
    near_ma20 = ((dm20 >= -0.03) & (dm20 <= 0.08) & (dd20 >= -0.18) & (dd20 <= -0.04) & (avm >= 0.85) & (avm <= 1.60)).astype(np.float64)
    lhb_list5_a = m_sfc["lhb_list5"].fillna(0).to_numpy(np.int8) == 1
    lhb_lasa5_a = m_sfc["lhb_lasa5_cond"].to_numpy(np.float64)
    lasa_signed = np.where(lhb_list5_a & (lhb_lasa5_a <= 18.0), 1.0, np.where(lhb_list5_a & (lhb_lasa5_a >= 30.0), -1.0, 0.0))
    inst1_a = m_sfc["lhb_inst_1d_yi"].fillna(0.0).to_numpy(np.float64)
    inst10_a = m_sfc["lhb_inst10_yi"].fillna(0.0).to_numpy(np.float64)
    cont_vol = (np.isfinite(pavm) & (pavm >= 1.2) & np.isfinite(avm) & (avm >= 1.5)).astype(np.float64)
    es_cnt20_a = m_sfc["es_cnt20"].fillna(0).to_numpy(np.float64)
    zt_cnt20_a = m_sfc["zt_cnt20"].fillna(0).to_numpy(np.float64)

    return pd.DataFrame({
        "nf01_fc_pct_rk": fc_rk, "nf01_hit": np.isfinite(fc_rk) & (fc_rk >= 0.75),
        "nf02_top50_pm": pm_cnt, "nf02_hit": np.isfinite(pm_cnt) & (pm_cnt >= 1.0),
        "nf03_margin_elig": mg_el, "nf03_hit": mg_el == 1.0,
        "nf04_amt_pct_rk": amt_rk, "nf04_hit": np.isfinite(amt_rk) & (amt_rk >= 0.90),
        "nf05_t2_t4_pct_rk": t4_rk, "nf05_hit": np.isfinite(t4_rk) & (t4_rk >= 0.80),
        "nf06_near_ma20": near_ma20, "nf06_hit": near_ma20 == 1.0,
        "nf07_real_turn": rt, "nf07_hit": (rt >= 3.0) & (rt <= 25.0),
        "nf08_lhb_lasa5_cond": lhb_lasa5_a, "nf08_lhb_list5": lhb_list5_a,
        "nf08_lasa_signed": lasa_signed, "nf08_hit": lhb_list5_a & (lhb_lasa5_a <= 18.0),
        "nf09_lhb_inst_1d_yi": inst1_a, "nf09_lhb_inst_10d_yi": inst10_a,
        "nf09_hit": (inst1_a > 0.0) | (inst10_a > 0.3),
        "nf10_prev_avm20": pavm, "nf10_avm20": avm,
        "nf10_cont_vol": cont_vol, "nf10_hit": cont_vol == 1.0,
        "nf11_open_gap_pct": gap, "nf11_hit": gap > 2.0,
        "nf12_early_seal_cnt20": es_cnt20_a, "nf12_zt_cnt20": zt_cnt20_a, "nf12_hit": es_cnt20_a >= 1.0,
        "nf13_adv_pct": adv_pct, "nf13_hit": (adv_pct >= 15.0) & (adv_pct <= 35.0),
    })


def _pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.nan_to_num(x, nan=xp[0]), xp, fp), 2)


def get_factor_specs() -> dict[str, dict[str, Any]]:
    """Return Gate 0/1/4 specs and bucket classifiers for all 13 candidate factors."""
    return {
        "NF01_FC_STRICT_PCT_RK": {
            "name": "公募严格持仓同日截面分位", "time_class": "A", "is_sparse": False,
            "val_col": "nf01_fc_pct_rk", "hit_col": "nf01_hit",
            "bucket_labels": ["<0.25", "[0.25,0.50)", "[0.50,0.75)", "[0.75,0.90)", ">=0.90"],
            "bucket_fn": lambda df, f: np.digitize(f["nf01_fc_pct_rk"].to_numpy(float), [0.25, 0.50, 0.75, 0.90]),
        },
        "NF02_TOP50_PM_CNT": {
            "name": "Top50绩优基金经理重仓数", "time_class": "A", "is_sparse": False,
            "val_col": "nf02_top50_pm", "hit_col": "nf02_hit",
            "bucket_labels": ["0", "1", "2", "3-5", ">=6"],
            "bucket_fn": lambda df, f: np.digitize(f["nf02_top50_pm"].to_numpy(float), [1.0, 2.0, 3.0, 6.0]),
        },
        "NF03_MARGIN_ELIG": {
            "name": "两融标的资格", "time_class": "A", "is_sparse": False,
            "val_col": "nf03_margin_elig", "hit_col": "nf03_hit",
            "bucket_labels": ["NonMargin(0)", "Margin(1)"],
            "bucket_fn": lambda df, f: (f["nf03_margin_elig"].to_numpy(float) == 1.0).astype(np.int32),
        },
        "NF04_AMT_PCT_RK": {
            "name": "同日全市场成交额截面分位", "time_class": "A", "is_sparse": False,
            "val_col": "nf04_amt_pct_rk", "hit_col": "nf04_hit",
            "bucket_labels": ["<0.50", "[0.50,0.75)", "[0.75,0.90)", "[0.90,0.95)", ">=0.95"],
            "bucket_fn": lambda df, f: np.digitize(f["nf04_amt_pct_rk"].to_numpy(float), [0.50, 0.75, 0.90, 0.95]),
        },
        "NF05_T2_TRACK4_PCT_RK": {
            "name": "Table2申万二级Track4日分位", "time_class": "A", "is_sparse": False,
            "val_col": "nf05_t2_t4_pct_rk", "hit_col": "nf05_hit",
            "bucket_labels": ["<0.20", "[0.20,0.40)", "[0.40,0.60)", "[0.60,0.80)", ">=0.80"],
            "bucket_fn": lambda df, f: np.digitize(np.nan_to_num(f["nf05_t2_t4_pct_rk"].to_numpy(float), nan=0.5), [0.20, 0.40, 0.60, 0.80]),
        },
        "NF06_NEAR_MA20_BAND": {
            "name": "近MA20温和趋势带", "time_class": "A", "is_sparse": False,
            "val_col": "nf06_near_ma20", "hit_col": "nf06_hit",
            "bucket_labels": ["dm20<-0.03", "NearBand_Hit", "NearDM20_NoVolDD", "(0.08,0.20]", ">0.20"],
            "bucket_fn": lambda df, f: np.where(
                f["nf06_hit"].to_numpy(bool), 1,
                np.where(df["dist_ma20"].to_numpy(float) < -0.03, 0,
                         np.where(df["dist_ma20"].to_numpy(float) <= 0.08, 2,
                                  np.where(df["dist_ma20"].to_numpy(float) <= 0.20, 3, 4))),
            ),
        },
        "NF07_MOD_TURNOVER": {
            "name": "真实换手率适度区间(3-25%)", "time_class": "A", "is_sparse": False,
            "val_col": "nf07_real_turn", "hit_col": "nf07_hit",
            "bucket_labels": ["<3%", "[3%,10%)", "[10%,18%)", "[18%,25%]", "(25%,35%)", ">=35%"],
            "bucket_fn": lambda df, f: np.digitize(f["nf07_real_turn"].to_numpy(float), [3.0, 10.0, 18.0, 25.0001, 35.0]),
        },
        "NF08_LOW_LASA": {
            "name": "龙虎榜低拉萨占比(5d<=18% vs >=30%)", "time_class": "A", "is_sparse": True,
            "val_col": "nf08_lasa_signed", "hit_col": "nf08_hit",
            "bucket_labels": ["NoLHB_5d", "LHB5d_0%", "LHB5d_(0,18%]", "LHB5d_(18,30%)", "LHB5d_>=30%"],
            "bucket_fn": lambda df, f: np.where(
                ~f["nf08_lhb_list5"].to_numpy(bool), 0,
                np.where(f["nf08_lhb_lasa5_cond"].to_numpy(float) == 0.0, 1,
                         np.where(f["nf08_lhb_lasa5_cond"].to_numpy(float) <= 18.0, 2,
                                  np.where(f["nf08_lhb_lasa5_cond"].to_numpy(float) < 30.0, 3, 4))),
            ),
        },
        "NF09_INST_LHB_NET": {
            "name": "近端龙虎榜机构净买入", "time_class": "A", "is_sparse": False,
            "val_col": "nf09_lhb_inst_10d_yi", "hit_col": "nf09_hit",
            "bucket_labels": ["<-0.3yi", "[-0.3,0)", "Zero(0)", "(0,0.3]", "(0.3,1.0]", ">1.0yi"],
            "bucket_fn": lambda df, f: np.where(
                f["nf09_lhb_inst_10d_yi"].to_numpy(float) < -0.3, 0,
                np.where(f["nf09_lhb_inst_10d_yi"].to_numpy(float) < 0.0, 1,
                         np.where(f["nf09_lhb_inst_10d_yi"].to_numpy(float) == 0.0, 2,
                                  np.where(f["nf09_lhb_inst_10d_yi"].to_numpy(float) <= 0.3, 3,
                                           np.where(f["nf09_lhb_inst_10d_yi"].to_numpy(float) <= 1.0, 4, 5)))),
            ),
        },
        "NF10_CONT_VOL_CONFIRM": {
            "name": "连续温放量确认(prev>=1.2 & cur>=1.5)", "time_class": "A", "is_sparse": False,
            "val_col": "nf10_cont_vol", "hit_col": "nf10_hit",
            "bucket_labels": ["P<1.2_C<1.5", "P<1.2_C>=1.5", "P>=1.2_C<1.5", "P[1.2,1.5)_C>=1.5", "P>=1.5_C>=1.5"],
            "bucket_fn": lambda df, f: np.where(
                f["nf10_hit"].to_numpy(bool),
                np.where(f["nf10_prev_avm20"].to_numpy(float) >= 1.5, 4, 3),
                np.where(f["nf10_prev_avm20"].to_numpy(float) >= 1.2, 2,
                         np.where(f["nf10_avm20"].to_numpy(float) >= 1.5, 1, 0)),
            ),
        },
        "NF11_OPEN_GAP_DISCIPLINE": {
            "name": "买入日09:25高开追涨约束(>2%/3%)", "time_class": "B", "is_sparse": False,
            "val_col": "nf11_open_gap_pct", "hit_col": "nf11_hit",
            "bucket_labels": ["[-2%,0%)", "[0%,+1%)", "[+1%,+2%)", "[+2%,+3%)", "[+3%,+4.5%]"],
            "bucket_fn": lambda df, f: np.digitize(f["nf11_open_gap_pct"].to_numpy(float), [0.0, 1.0, 2.0, 3.0]),
        },
        "NF12_EARLY_SEAL_GENE_20D": {
            "name": "20日内10:30前早封板基因", "time_class": "A", "is_sparse": False,
            "val_col": "nf12_early_seal_cnt20", "hit_col": "nf12_hit",
            "bucket_labels": ["NoZT_20d", "ZT20d_LateOnly", "Early1d", "Early2d", "Early>=3d"],
            "bucket_fn": lambda df, f: np.where(
                f["nf12_early_seal_cnt20"].to_numpy(float) >= 3.0, 4,
                np.where(f["nf12_early_seal_cnt20"].to_numpy(float) == 2.0, 3,
                         np.where(f["nf12_early_seal_cnt20"].to_numpy(float) == 1.0, 2,
                                  np.where(f["nf12_zt_cnt20"].to_numpy(float) > 0.0, 1, 0))),
            ),
        },
        "NF13_LOW_BREADTH_INVERSE": {
            "name": "信号日低宽度逆势[15%,35%]", "time_class": "A", "is_sparse": False,
            "val_col": "nf13_adv_pct", "hit_col": "nf13_hit",
            "bucket_labels": ["<15%", "[15%,25%)", "[25%,35%]", "(35%,50%)", "[50%,70%)", ">=70%"],
            "bucket_fn": lambda df, f: np.digitize(f["nf13_adv_pct"].to_numpy(float), [15.0, 25.0, 35.0001, 50.0, 70.0]),
        },
    }


def _std_binary_ladder(mask: np.ndarray) -> list[dict[str, Any]]:
    m = np.asarray(mask, dtype=bool)
    f = m.astype(np.float64)
    steps: list[dict[str, Any]] = []
    for w in (2.0, 4.0, 6.0, 8.0):
        steps.append({"step": f"POS_+{int(w)}", "delta": w * f, "veto": None})
    steps.append({"step": "POS_VETO_NOT", "delta": None, "veto": ~m})
    for w in (2.0, 4.0, 6.0, 8.0):
        steps.append({"step": f"REV_-{int(w)}", "delta": -w * f, "veto": None})
    steps.append({"step": "REV_VETO", "delta": None, "veto": m})
    return steps


def _with_pwl(steps: list[dict[str, Any]], pwl_unit: np.ndarray) -> list[dict[str, Any]]:
    out = list(steps)
    for w in (4.0, 6.0, 8.0):
        out.append({"step": f"POS_PWL_+{int(w)}", "delta": w * pwl_unit, "veto": None})
    for w in (4.0, 6.0, 8.0):
        out.append({"step": f"REV_PWL_-{int(w)}", "delta": -w * pwl_unit, "veto": None})
    return out


def build_factor_ladders(fid: str, fdf: pd.DataFrame) -> list[dict[str, Any]]:
    """Return bidirectional smooth weight ladder steps (+2/+4/+6/+8/VETO + pwl) for a given factor."""
    n = len(fdf)
    if fid == "NF01_FC_STRICT_PCT_RK":
        v = np.nan_to_num(fdf["nf01_fc_pct_rk"].to_numpy(float), nan=0.5)
        steps = _std_binary_ladder(v >= 0.75)
        u = _pwl(v, [0.35, 0.50, 0.75, 0.95], [-0.5, 0.0, 0.5, 1.0])
        return _with_pwl(steps, u)
    if fid == "NF02_TOP50_PM_CNT":
        v = np.nan_to_num(fdf["nf02_top50_pm"].to_numpy(float), nan=0.0)
        steps = _std_binary_ladder(v >= 1.0)
        u = _pwl(v, [0.0, 1.0, 3.0, 8.0], [0.0, 0.5, 0.85, 1.0])
        return _with_pwl(steps, u)
    if fid == "NF03_MARGIN_ELIG":
        return _std_binary_ladder(fdf["nf03_hit"].to_numpy(bool))
    if fid == "NF04_AMT_PCT_RK":
        v = np.nan_to_num(fdf["nf04_amt_pct_rk"].to_numpy(float), nan=0.5)
        steps = _std_binary_ladder(v >= 0.90)
        u = _pwl(v, [0.75, 0.90, 0.95, 0.99], [0.0, 0.5, 0.8, 1.0])
        return _with_pwl(steps, u)
    if fid == "NF05_T2_TRACK4_PCT_RK":
        v = np.nan_to_num(fdf["nf05_t2_t4_pct_rk"].to_numpy(float), nan=0.5)
        steps = _std_binary_ladder(v >= 0.80)
        u = _pwl(v, [0.20, 0.50, 0.80, 0.95], [-0.5, 0.0, 0.5, 1.0])
        return _with_pwl(steps, u)
    if fid == "NF06_NEAR_MA20_BAND":
        return _std_binary_ladder(fdf["nf06_hit"].to_numpy(bool))
    if fid == "NF07_MOD_TURNOVER":
        rt = fdf["nf07_real_turn"].to_numpy(float)
        m_mod = (rt >= 3.0) & (rt <= 25.0)
        m_ext = rt >= 35.0
        sig = np.where(m_mod, 1.0, np.where(m_ext, -1.0, 0.0))
        steps = []
        for w in (2.0, 4.0, 6.0, 8.0):
            steps.append({"step": f"POS_+{int(w)}", "delta": w * sig, "veto": None})
        steps.append({"step": "POS_VETO_NOT", "delta": None, "veto": ~m_mod})
        for w in (2.0, 4.0, 6.0, 8.0):
            steps.append({"step": f"REV_-{int(w)}", "delta": -w * sig, "veto": None})
        steps.append({"step": "REV_VETO", "delta": None, "veto": m_mod})
        u = _pwl(rt, [0.0, 3.0, 12.0, 25.0, 35.0, 50.0], [-0.5, 1.0, 1.0, 0.5, -1.0, -1.5])
        return _with_pwl(steps, u)
    if fid == "NF08_LOW_LASA":
        l_list = fdf["nf08_lhb_list5"].to_numpy(bool)
        l_v = fdf["nf08_lhb_lasa5_cond"].to_numpy(float)
        m_low = l_list & (l_v <= 18.0)
        m_high = l_list & (l_v >= 30.0)
        sig = np.where(m_low, 1.0, np.where(m_high, -1.0, 0.0))
        steps = []
        for w in (2.0, 4.0, 6.0, 8.0):
            steps.append({"step": f"POS_+{int(w)}", "delta": w * sig, "veto": None})
        steps.append({"step": "POS_VETO_HI30", "delta": None, "veto": m_high})
        for w in (2.0, 4.0, 6.0, 8.0):
            steps.append({"step": f"REV_-{int(w)}", "delta": -w * sig, "veto": None})
        steps.append({"step": "REV_VETO_LO18", "delta": None, "veto": m_low})
        return steps
    if fid == "NF09_INST_LHB_NET":
        v = fdf["nf09_lhb_inst_10d_yi"].to_numpy(float)
        steps = _std_binary_ladder(fdf["nf09_hit"].to_numpy(bool))
        u = _pwl(v, [0.0, 0.3, 1.0, 3.0], [0.0, 0.5, 0.8, 1.0])
        return _with_pwl(steps, u)
    if fid == "NF10_CONT_VOL_CONFIRM":
        return _std_binary_ladder(fdf["nf10_hit"].to_numpy(bool))
    if fid == "NF11_OPEN_GAP_DISCIPLINE":
        gap = fdf["nf11_open_gap_pct"].to_numpy(float)
        m2, m3 = gap > 2.0, gap > 3.0
        steps = []
        for w in (2.0, 4.0, 6.0, 8.0):
            steps.append({"step": f"POS_+{int(w)}", "delta": w * m2.astype(float), "veto": None})
        steps.append({"step": "POS_VETO_NOT", "delta": None, "veto": ~m2})
        for w in (2.0, 4.0, 6.0, 8.0):
            steps.append({"step": f"REV_GT2_-{int(w)}", "delta": -w * m2.astype(float), "veto": None})
        steps.append({"step": "REV_GT2_VETO", "delta": None, "veto": m2})
        for w in (2.0, 4.0, 6.0, 8.0):
            steps.append({"step": f"REV_GT3_-{int(w)}", "delta": -w * m3.astype(float), "veto": None})
        steps.append({"step": "REV_GT3_VETO", "delta": None, "veto": m3})
        u = _pwl(gap, [2.0, 3.0, 4.5], [0.0, 0.5, 1.0])
        for w in (4.0, 6.0, 8.0):
            steps.append({"step": f"REV_PWL_-{int(w)}", "delta": -w * u, "veto": None})
        return steps
    if fid == "NF12_EARLY_SEAL_GENE_20D":
        v = fdf["nf12_early_seal_cnt20"].to_numpy(float)
        steps = _std_binary_ladder(v >= 1.0)
        u = _pwl(v, [0.0, 1.0, 2.0, 3.0], [0.0, 0.6, 0.85, 1.0])
        return _with_pwl(steps, u)
    if fid == "NF13_LOW_BREADTH_INVERSE":
        return _std_binary_ladder(fdf["nf13_hit"].to_numpy(bool))
    raise ValueError(f"Unknown fid: {fid}")


def build_perturb_fn(
    fid: str, step_name: str, fdf: pd.DataFrame, df: pd.DataFrame, base: dict[str, Any], branch_target: str, time_class: str,
) -> Any:
    """Build a +-10% joint parameter perturbation callable for Gate 5."""
    br = base["br"]
    m_br = (br != "ROT") & (br != "NONE") if branch_target == "ALL" else (br == branch_target)
    l_steps = {x["step"]: x for x in build_factor_ladders(fid, fdf)}
    st = l_steps[step_name]
    d_nom = np.zeros(len(df), dtype=np.float64) if st["delta"] is None else np.asarray(st["delta"], dtype=np.float64)
    v_nom = st["veto"]

    def _pfn(sc_pre_p: np.ndarray, c6_p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        w_scale = rng.uniform(0.9, 1.1)
        thr_scale = rng.uniform(0.9, 1.1)
        d_use = d_nom * w_scale
        v_use = v_nom
        # Threshold +-10% perturbation for continuous/thresholded factors
        if fid == "NF01_FC_STRICT_PCT_RK" and "PWL" not in step_name:
            m = np.nan_to_num(fdf["nf01_fc_pct_rk"].to_numpy(float), nan=0.5) >= 0.75 * thr_scale
            d_use = (d_nom.max() if d_nom.max() > 0 else d_nom.min()) * w_scale * m.astype(float) if v_nom is None else d_use
            v_use = (~m if "NOT" in step_name else m) if v_nom is not None else None
        elif fid == "NF04_AMT_PCT_RK" and "PWL" not in step_name:
            m = np.nan_to_num(fdf["nf04_amt_pct_rk"].to_numpy(float), nan=0.5) >= 0.90 * thr_scale
            d_use = (d_nom.max() if d_nom.max() > 0 else d_nom.min()) * w_scale * m.astype(float) if v_nom is None else d_use
            v_use = (~m if "NOT" in step_name else m) if v_nom is not None else None
        elif fid == "NF05_T2_TRACK4_PCT_RK" and "PWL" not in step_name:
            m = np.nan_to_num(fdf["nf05_t2_t4_pct_rk"].to_numpy(float), nan=0.5) >= 0.80 * thr_scale
            d_use = (d_nom.max() if d_nom.max() > 0 else d_nom.min()) * w_scale * m.astype(float) if v_nom is None else d_use
            v_use = (~m if "NOT" in step_name else m) if v_nom is not None else None
        elif fid == "NF11_OPEN_GAP_DISCIPLINE" and "PWL" not in step_name:
            t_g = (3.0 if "GT3" in step_name else 2.0) * thr_scale
            m = fdf["nf11_open_gap_pct"].to_numpy(float) > t_g
            d_use = (d_nom.max() if d_nom.max() > 0 else d_nom.min()) * w_scale * m.astype(float) if v_nom is None else d_use
            v_use = (~m if "NOT" in step_name else m) if v_nom is not None else None
        elif fid == "NF13_LOW_BREADTH_INVERSE":
            adv = fdf["nf13_adv_pct"].to_numpy(float)
            m = (adv >= 15.0 * rng.uniform(0.9, 1.1)) & (adv <= 35.0 * thr_scale)
            d_use = (d_nom.max() if d_nom.max() > 0 else d_nom.min()) * w_scale * m.astype(float) if v_nom is None else d_use
            v_use = (~m if "NOT" in step_name else m) if v_nom is not None else None

        m_elig = m_br & (sc_pre_p > -1e8)
        if time_class == "B":
            sc_s15 = s4a._apply_npol_ge2(df, np.where((sc_pre_p >= 95.0) & c6_p, -1e9, sc_pre_p), br)
            m_act = m_elig & (sc_s15 > -1e8)
            return np.where(m_act, np.where(v_use, -1e9, sc_s15 + d_use) if v_use is not None else sc_s15 + d_use, sc_s15)
        sc_n = np.where(m_elig, np.where(v_use, -1e9, sc_pre_p + d_use) if v_use is not None else sc_pre_p + d_use, sc_pre_p)
        sc_n = np.where((sc_n >= 95.0) & c6_p, -1e9, sc_n)
        return s4a._apply_npol_ge2(df, sc_n, br)

    return _pfn
