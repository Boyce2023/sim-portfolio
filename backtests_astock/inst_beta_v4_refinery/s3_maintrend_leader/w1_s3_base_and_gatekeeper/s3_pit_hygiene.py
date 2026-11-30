"""PIT hygiene guards, path constants, SW2 mappings, and RSS monitors for S3 Stage 1."""
from __future__ import annotations

import gc
import resource
import sys
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = BASE_DIR / "sim-portfolio"
DATA_DIR = SIM_DIR / "data"
CNDB_DIR = DATA_DIR / "cn_hk_price_db"
PATCHES_DIR = SIM_DIR / "backtests_astock/inst_beta_20261127/data_patches"
PM_DIR = SIM_DIR / "backtests_astock/inst_beta_v3_pm_reflection_20261127"
REFINERY_DIR = SIM_DIR / "backtests_astock/inst_beta_v4_refinery"
S2_POLICY_DIR = REFINERY_DIR / "s2_subbeta_rotation/a2_policy_golden_window"
S2_GATE_DIR = REFINERY_DIR / "s2_subbeta_rotation/a2_w1b_regime_and_defense"
SHARED_AUDIT_DIR = REFINERY_DIR / "shared_audit_engine"
W1_OUT_DIR = REFINERY_DIR / "s3_maintrend_leader/w1_s3_base_and_gatekeeper"

TECH_TMT_SW1 = frozenset({"电子", "计算机", "通信", "传媒"})
HARD_CYCLICAL_SW1 = frozenset({"有色金属", "煤炭", "石油石化", "基础化工", "钢铁", "电力设备", "机械设备", "公用事业", "建筑装饰", "建筑材料", "交通运输"})
CONSUMER_PHARMA_SW1 = frozenset({"食品饮料", "医药生物", "家用电器", "美容护理", "农林牧渔", "商贸零售", "社会服务", "纺织服饰", "轻工制造"})

# Eastmoney industry report names -> SW2021 SW2 names (verified against sw_2021_pit_clean)
EM_IND_TO_SW2 = {
    "中药": "中药Ⅱ",
    "互联网服务": "IT服务Ⅱ",
    "交运物流": "物流",
    "保险": "保险Ⅱ",
    "公用事业": "电力",
    "券商信托": "证券Ⅱ",
    "证券": "证券Ⅱ",
    "化工行业": "化学制品",
    "化纤行业": "化学纤维",
    "医疗行业": "医疗服务",
    "医药制造": "化学制药",
    "商业百货": "一般零售",
    "家用轻工": "家居用品",
    "工程建设": "基础建设",
    "房地产": "房地产开发",
    "文化传媒": "广告营销",
    "文教休闲": "教育",
    "旅游酒店": "旅游及景区",
    "有色金属": "工业金属",
    "机械行业": "通用设备",
    "材料行业": "非金属材料Ⅱ",
    "水泥建材": "水泥",
    "汽车整车": "乘用车",
    "汽车行业": "汽车零部件",
    "煤炭行业": "煤炭开采",
    "燃气": "燃气Ⅱ",
    "物流行业": "物流",
    "环保行业": "环境治理",
    "珠宝首饰": "饰品",
    "电力行业": "电力",
    "电子元件": "元件",
    "电源设备": "电池",
    "石油行业": "油气开采Ⅱ",
    "美容护理": "化妆品",
    "航天航空": "航空装备Ⅱ",
    "输配电气": "电网设备",
    "通讯行业": "通信设备",
    "银行": "银行",
    "银行Ⅱ": "银行",
    "食品饮料": "食品加工",
}


def get_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def assert_rss_budget(limit_mb: float = 1800.0, tag: str = "") -> float:
    rss = get_rss_mb()
    if rss >= limit_mb:
        gc.collect()
        rss = get_rss_mb()
    assert rss < limit_mb, f"RSS budget exceeded at [{tag}]: {rss:.1f} MB >= {limit_mb:.1f} MB"
    return rss


def assert_no_forbidden_imports() -> None:
    for mod in ("akshare", "yfinance"):
        assert mod not in sys.modules, f"Forbidden module imported: {mod}"


def assert_price_pit_div_qfq(df: pd.DataFrame, name: str, is_delisted: bool = False) -> dict:
    assert_no_forbidden_imports()
    req = {"close", "qfq_factor", "adj_close"}
    assert req.issubset(df.columns), f"{name} missing price columns"
    c = df["close"].to_numpy(dtype=np.float64)
    q = df["qfq_factor"].to_numpy(dtype=np.float64)
    a = df["adj_close"].to_numpy(dtype=np.float64)
    fin_a = np.isfinite(a)
    fin_q = np.isfinite(q) & (q > 0)
    # Every row with finite adj_close MUST have finite positive qfq_factor; rows with NaN qfq_factor must also have NaN adj_close (e.g. 689009.SH CDR pre-2026-09)
    assert np.all(fin_q[fin_a]), f"{name} finite adj_close with invalid qfq_factor"
    bad_q = ~fin_q
    if bad_q.any():
        bad_tkrs = set(df.loc[bad_q, "ticker"].astype(str).unique()) if "ticker" in df.columns else set()
        assert np.all(~fin_a[bad_q]), f"{name} bad qfq_factor on valid adj_close rows: {bad_tkrs}"
        assert bad_tkrs <= {"689009.SH"}, f"{name} unexpected NaN qfq_factor tickers: {bad_tkrs}"
    max_diff = float(np.nanmax(np.abs(c[fin_q] / q[fin_q] - a[fin_q]))) if fin_q.any() else 0.0
    assert max_diff <= 1e-4, f"{name} division qfq drift too high: {max_diff}"
    q_ne_1 = int((np.abs(q[fin_q] - 1.0) > 1e-9).sum()) if fin_q.any() else 0
    if is_delisted:
        assert q_ne_1 == 0, f"{name} delisted qfq_factor != 1.0 count={q_ne_1}"
    return {
        "name": name,
        "rows": int(len(df)),
        "missing_qfq_rows": int(bad_q.sum()),
        "max_div_adj_diff": max_diff,
        "qfq_ne_1": q_ne_1,
    }


def assert_stmt_pit_hygiene(df_stmt: pd.DataFrame, cutoff_date: str | None) -> dict:
    assert "is_restated" in df_stmt.columns and "NOTICE_DATE" in df_stmt.columns
    n_restated = int((df_stmt["is_restated"] == 1).sum())
    assert n_restated > 0, "PIT violation: is_restated == 1 rows must NOT be filtered out!"
    nd_max = str(pd.to_datetime(df_stmt["NOTICE_DATE"]).max().strftime("%Y-%m-%d"))
    if cutoff_date:
        assert nd_max <= cutoff_date, f"Stmt NOTICE_DATE leaked beyond cutoff: {nd_max} > {cutoff_date}"
    return {"stmt_rows": int(len(df_stmt)), "is_restated_kept": n_restated, "notice_date_max": nd_max}


def assert_preannounce_pit_hygiene(df_pre: pd.DataFrame, cutoff_date: str | None) -> dict:
    uniq_fin = df_pre["PREDICT_FINANCE"].dropna().unique().tolist()
    assert uniq_fin == ["归属于上市公司股东的净利润"], f"Preannounce bad filter: {uniq_fin}"
    nd_max = str(pd.to_datetime(df_pre["NOTICE_DATE"]).max().strftime("%Y-%m-%d"))
    if cutoff_date:
        assert nd_max <= cutoff_date, f"Preannounce NOTICE_DATE leaked: {nd_max} > {cutoff_date}"
    return {"preann_rows": int(len(df_pre)), "notice_date_max": nd_max}


def assert_fund_holdings_pit_hygiene(df_fh: pd.DataFrame, df_pm: pd.DataFrame, cutoff_date: str | None) -> dict:
    fh_max = str(df_fh["pit_avail_date"].max())
    pm_max = str(df_pm["pit_avail_date"].max())
    if cutoff_date:
        assert fh_max <= cutoff_date, f"fund_holdings pit_avail_date leaked: {fh_max}"
        assert pm_max <= cutoff_date, f"top50_pm pit_avail_date leaked: {pm_max}"
    assert int(df_pm["rank_in_fund"].max()) <= 10, "top50_pm must remain uniform top-10 across quarters"
    return {"fh_rows": int(len(df_fh)), "pm_rows": int(len(df_pm)), "fh_avail_max": fh_max, "pm_avail_max": pm_max}


def assert_broker_pit_hygiene(df_br: pd.DataFrame, cutoff_date: str | None) -> dict:
    assert "头豹研究院" not in set(df_br["org_name"].dropna().unique()), "头豹研究院 must be excluded"
    pb_max = str(df_br["publish_date"].max())
    if cutoff_date:
        assert pb_max <= cutoff_date, f"broker publish_date leaked: {pb_max}"
    return {"broker_rows": int(len(df_br)), "publish_date_max": pb_max}


def assert_macro_pit_hygiene(df_macro: pd.DataFrame, cutoff_date: str | None) -> dict:
    bad_cols = [c for c in df_macro.columns if c.startswith(("tgt_", "fwd_"))]
    assert not bad_cols, f"Forbidden target/forward columns in macro panel: {bad_cols[:5]}"
    d_max = str(df_macro.index.max())
    if cutoff_date:
        assert d_max <= cutoff_date, f"macro date leaked: {d_max} > {cutoff_date}"
    return {"macro_rows": int(len(df_macro)), "macro_cols": int(df_macro.shape[1]), "date_max": d_max}
