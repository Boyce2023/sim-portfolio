import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"))
from l41_theme_taxonomy import KPL_TO_SUB, MAINOP_STRICT_TERMS, SUB_THEME_IDS, SW3_TO_SUB  # noqa: E402

SW2_FALLBACK_SUB: dict[str, list[str]] = {
    "半导体": ["SUB_SEMI_EQUIP_MAT", "SUB_IC_DESIGN_SIC"], "消费电子": ["SUB_CONSUMER_ELEC_APPLE"],
    "元件": ["SUB_PCB_CCL", "SUB_MLCC_PASSIVE"], "光学光电子": ["SUB_CONSUMER_ELEC_APPLE"],
    "通信设备": ["SUB_OPTICAL_CPO", "SUB_HIGHSPEED_CONNECT_COPPER"], "通信服务": ["SUB_DATA_ELEMENT_DIGITAL"],
    "计算机设备": ["SUB_AI_CHIP_COMPUTE"], "软件开发": ["SUB_AI_AGENT_SAAS", "SUB_CYBERSEC_XINCHUANG"],
    "IT服务Ⅱ": ["SUB_DATA_ELEMENT_DIGITAL", "SUB_AI_AGENT_SAAS"], "游戏Ⅱ": ["SUB_GAMING_MEDIA"],
    "影视院线": ["SUB_GAMING_MEDIA"], "广告营销": ["SUB_GAMING_MEDIA"], "出版": ["SUB_GAMING_MEDIA"],
    "自动化设备": ["SUB_HUMANOID_ROBOT", "SUB_CNC_AUTOMATION"], "通用设备": ["SUB_CNC_AUTOMATION"],
    "专用设备": ["SUB_SEMI_EQUIP_MAT"], "工程机械": ["SUB_RAIL_MACHINERY"], "轨交设备Ⅱ": ["SUB_RAIL_MACHINERY"],
    "航空装备Ⅱ": ["SUB_DEFENSE_AERO"], "航天装备Ⅱ": ["SUB_COMMERCIAL_SPACE"], "军工电子Ⅱ": ["SUB_DEFENSE_AERO"],
    "电池": ["SUB_LITHIUM_BATTERY"], "光伏设备": ["SUB_SOLAR_PV"], "风电设备": ["SUB_WIND_POWER"],
    "电网设备": ["SUB_ENERGY_STORAGE_GRID"], "其他电源设备Ⅱ": ["SUB_LIQUID_COOLING_DC_POWER"],
    "电力": ["SUB_COAL_THERMAL"], "煤炭开采": ["SUB_COAL_THERMAL"], "油服工程": ["SUB_OIL_GAS"],
    "炼化及贸易": ["SUB_OIL_GAS"], "油气开采Ⅱ": ["SUB_OIL_GAS"], "化学制品": ["SUB_CHEMICAL_CYCLICAL"],
    "化学原料": ["SUB_CHEMICAL_CYCLICAL"], "化学纤维": ["SUB_CHEMICAL_CYCLICAL"], "农化制品": ["SUB_CHEMICAL_CYCLICAL"],
    "塑料": ["SUB_SPECIALTY_MATERIALS"], "非金属材料Ⅱ": ["SUB_SPECIALTY_MATERIALS"],
    "工业金属": ["SUB_COPPER_ALUMINUM"], "贵金属": ["SUB_GOLD_PRECIOUS"], "小金属": ["SUB_RAREEARTH_MINOR_METAL"],
    "能源金属": ["SUB_LITHIUM_BATTERY"], "乘用车": ["SUB_EV_OEM"], "汽车零部件": ["SUB_AUTO_PARTS"],
    "化学制药": ["SUB_INNOVATIVE_PHARMA"], "生物制品": ["SUB_INNOVATIVE_PHARMA"], "中药Ⅱ": ["SUB_TCM_PHARMA_RETAIL"],
    "医药商业": ["SUB_TCM_PHARMA_RETAIL"], "医疗器械": ["SUB_MEDTECH_SERVICE"], "医疗服务": ["SUB_CXO_LIFE_SCI"],
    "白酒Ⅱ": ["SUB_BAIJIU"], "饮料乳品": ["SUB_FOOD_BEV_NEWCONSUME"], "食品加工": ["SUB_FOOD_BEV_NEWCONSUME"],
    "休闲食品": ["SUB_FOOD_BEV_NEWCONSUME"], "调味发酵品Ⅱ": ["SUB_FOOD_BEV_NEWCONSUME"],
    "一般零售": ["SUB_FOOD_BEV_NEWCONSUME"], "专业连锁Ⅱ": ["SUB_FOOD_BEV_NEWCONSUME"],
    "旅游及景区": ["SUB_TRAVEL_AVIATION"], "酒店餐饮": ["SUB_TRAVEL_AVIATION"], "航空机场": ["SUB_TRAVEL_AVIATION"],
    "白色家电": ["SUB_APPAREL_HOME_APPLIANCE"], "黑色家电": ["SUB_APPAREL_HOME_APPLIANCE"],
    "小家电": ["SUB_APPAREL_HOME_APPLIANCE"], "家居用品": ["SUB_APPAREL_HOME_APPLIANCE"],
    "服装家纺": ["SUB_APPAREL_HOME_APPLIANCE"], "养殖业": ["SUB_AGRI_HOG_SEED"], "种植业": ["SUB_AGRI_HOG_SEED"],
    "饲料": ["SUB_AGRI_HOG_SEED"], "证券Ⅱ": ["SUB_BROKER_FINTECH"], "保险Ⅱ": ["SUB_INSURANCE"],
    "国有大型银行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"], "股份制银行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "城商行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"], "农商行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "房地产开发": ["SUB_REAL_ESTATE"], "房地产服务": ["SUB_REAL_ESTATE"], "水泥": ["SUB_INFRA_CEMENT"],
    "基础建设": ["SUB_INFRA_CEMENT"], "航运港口": ["SUB_SHIPPING_EXPORT"], "物流": ["SUB_EXPRESS_LOGISTICS"],
    "教育": ["SUB_EDUCATION"], "环境治理": ["SUB_ENV_CARBON"], "环保设备Ⅱ": ["SUB_ENV_CARBON"],
}


def build_stock_subtheme_map() -> dict[str, set[str]]:
    """Build deterministic code6 -> set[SUB_THEME] from SW2021 + local_stock_theme_master (PIT-clean static industry + mainop)."""
    out: dict[str, set[str]] = {}
    tm = pd.read_parquet(DATA / "local_stock_theme_master.parquet")
    for r in tm.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        s = out.setdefault(c6, set())
        for sub in SW3_TO_SUB.get(str(r.sw3 or ""), []):
            s.add(sub)
        for sub in SW2_FALLBACK_SUB.get(str(r.sw2 or ""), []):
            s.add(sub)
        txt = f"{r.primary_theme or ''} {r.secondary_themes or ''} {r.note or ''}"
        for sub, kws in MAINOP_STRICT_TERMS.items():
            if any(kw in txt for kw in kws):
                s.add(sub)
    return out


def compute_pit_subtheme_returns(start_date: str = "2024-12-01", end_date: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute exact tradable 09:25 open-to-close forward returns (3d/5d/10d/20d) from raw a_daily + a_delisted_daily (ZERO Table 2 fwd_*)."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "amount"]
    flt = [("date", ">=", pd.Timestamp(start_date))]
    if end_date:
        flt.append(("date", "<=", pd.Timestamp(end_date)))
    dfs = []
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        p = DATA / "cn_hk_price_db" / fn
        if p.exists():
            t = pq.read_table(p, columns=cols, filters=flt).to_pandas()
            dfs.append(t)
    df = pd.concat(dfs, ignore_index=True)
    df["ticker"] = df["ticker"].astype(str)
    df = df[~df["ticker"].str.endswith(".BJ")].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["code6"] = df["ticker"].str[:6]
    df = df.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last").reset_index(drop=True)

    ratio = np.where(df["close"] > 0, df["adj_close"] / df["close"], np.nan)
    df["open_adj"] = df["open"] * ratio
    df["close_adj"] = df["adj_close"].astype(np.float64)
    g = df.groupby("ticker", sort=False)
    df["prev_close_adj"] = g["close_adj"].shift(1)
    df["prev_close_raw"] = g["close"].shift(1)
    is20 = df["code6"].str.startswith(("300", "301", "688", "689"))
    lim_pct = np.where(is20, 0.195, 0.095)
    df["is_zt_prev"] = (g["close_adj"].shift(1) / g["close_adj"].shift(2) - 1.0) >= lim_pct
    df["buyable_open"] = (df["open_adj"] > 0) & (df["amount"] > 0) & (
        (df["open_adj"] / df["prev_close_adj"] - 1.0) < lim_pct
    )
    df["up_flag"] = (df["close_adj"] > df["prev_close_adj"]).astype(np.float32)
    df["prev_zt_oc"] = np.where(df["is_zt_prev"] & (df["open_adj"] > 0), (df["close_adj"] / df["open_adj"] - 1.0) * 100.0, np.nan)

    # Forward tradable open-to-close returns: buy at day t open, sell at exact calendar day t+H-1 close (H in 1,3,5,10,20)
    cal = sorted(df["date"].unique().tolist())
    cal_idx = {d: i for i, d in enumerate(cal)}
    d_idx = df["date"].map(cal_idx).to_numpy(np.int32)
    df["_didx"] = d_idx
    g = df.groupby("ticker", sort=False)
    for h in (1, 3, 5, 10, 20):
        exit_c = g["close_adj"].shift(-(h - 1))
        exit_i = g["_didx"].shift(-(h - 1))
        # Allow exact calendar exit (or up to +2 trading days if momentarily suspended on exact exit day)
        ok_exit = (exit_c > 0) & ((exit_i - df["_didx"]) >= (h - 1)) & ((exit_i - df["_didx"]) <= (h + 1))
        df[f"oc_{h}d"] = np.where(df["buyable_open"] & ok_exit, exit_c / df["open_adj"] - 1.0, np.nan)

    # Market daily summary (strictly PIT settled at each day's close for rolling regime_timing!)
    mkt = df.groupby("date", as_index=False).agg(
        n_valid=("up_flag", "count"),
        up_ratio=("up_flag", lambda s: float(s.mean() * 100.0)),
        prev_zt_prem=("prev_zt_oc", "mean"),
        ew_1d=("oc_1d", "mean"), ew_3d=("oc_3d", "mean"),
        ew_5d=("oc_5d", "mean"), ew_10d=("oc_10d", "mean"), ew_20d=("oc_20d", "mean"),
    ).sort_values("date").reset_index(drop=True)

    # CSI300 open-to-close forward returns from policy daily market panel
    mp = pd.read_parquet(ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet",
                         columns=["date", "csi300_open", "csi300_close"]).sort_values("date").reset_index(drop=True)
    if end_date:
        mp = mp[mp["date"] <= end_date].copy()
    for h in (1, 3, 5, 10, 20):
        mp[f"c3_{h}d"] = mp["csi300_close"].shift(-(h - 1)) / mp["csi300_open"] - 1.0
    mkt = mkt.merge(mp[["date", "c3_1d", "c3_3d", "c3_5d", "c3_10d", "c3_20d"]], on="date", how="left")

    # Map code6 -> SUB_THEME and aggregate daily tradable basket open-to-close returns
    c2s = build_stock_subtheme_map()
    pairs = [(c6, sub) for c6, subs in c2s.items() for sub in subs]
    map_df = pd.DataFrame(pairs, columns=["code6", "sub_theme"])
    sub_df = df[["date", "code6", "oc_1d", "oc_3d", "oc_5d", "oc_10d", "oc_20d"]].merge(map_df, on="code6", how="inner")
    sub_ret = sub_df.groupby(["date", "sub_theme"], as_index=False).agg(
        n_buyable=("oc_1d", lambda s: int(s.notna().sum())),
        ret_1d=("oc_1d", "mean"), ret_3d=("oc_3d", "mean"),
        ret_5d=("oc_5d", "mean"), ret_10d=("oc_10d", "mean"), ret_20d=("oc_20d", "mean"),
    )
    sub_ret = sub_ret.merge(mkt[["date", "ew_1d", "ew_3d", "ew_5d", "ew_10d", "ew_20d", "c3_1d", "c3_3d", "c3_5d", "c3_10d", "c3_20d"]], on="date", how="left")
    for h in (1, 3, 5, 10, 20):
        sub_ret[f"ex_ew_{h}d"] = sub_ret[f"ret_{h}d"] - sub_ret[f"ew_{h}d"]
        sub_ret[f"ex_c3_{h}d"] = sub_ret[f"ret_{h}d"] - sub_ret[f"c3_{h}d"]
    return sub_ret, mkt, df
