#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s5_regime_engine.py — S5.0 real-time PIT regime, authenticity & NO_PROMOTE engine.

Strictly zero financial/valuation factors, zero yfinance (D12), SQLite ?mode=ro only.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import astock_attention_pit_helper as att_helper  # noqa: E402
import cn_trading_calendar as cn_cal  # noqa: E402
import s44_rules_engine as eng  # noqa: E402

ROOT_DIR = eng.ROOT_DIR
SIM_DIR = eng.SIM_DIR
DATA_DIR = SIM_DIR / "data"

SFC_PQ = eng.SFC_PQ
SW2_PQ = eng.SW_PIT_PQ
CB_PQ = DATA_DIR / "a_concept_business_pit.parquet"
KPL_MERGED_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
KPL_V2_JSONL = ROOT_DIR / "news-dashboard/output/kpl_plates_v2.jsonl"
NOTICES_DB = eng.CNINFO_DB
TOX_NOTICES_PQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
IR_QA_DB = SIM_DIR / "backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db"
MLR_PQ = DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet"
DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELISTED_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
XQ_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"

STRATEGY_EFFECTIVE_PERIODS: dict[str, str] = {
    "s_main9_s5": "5年常驻（2021年11月起）",
    "s_5ban": "2026年7月后有效（阶段性，[1.3T, 2.2T)）",
    "s_duli_kayidong": "2026年10月后有效（阶段性，[1.3T, 2.2T)，排独立五板后 p=0.2）",
    "s_duli_20cm": "2026年7月后有效（独立小副仓，>=1.7T）",
    "s_abn12": "2025年起有效（S6.0第2层无条件让路：S4_Pure > C3_A14 含20cm，T-1>=1.3T）",
    "s_duli_4b": "2026年10月起有效（尾盘14:55，暂态<2.0T提醒）",
    "s_proto_a_3to4_watch": "2026年7月后有效（零资金观察至2027Q1末）",
    "s_core30_ma5_watch": "2026年11月后有效（零资金观察至2027.01.10）",
}

ANC_Q25 = 40.715728759765625
REF3_Q10 = 0.4957034051418304
REF3_Q90 = 0.8106017708778381
E02_Q10 = 0.0
E02_Q90 = 0.18644429296255208

_STYLE_NOISE_PLATES = frozenset({
    "其他", "ST板块", "ST摘帽", "超跌", "股权转让", "壳资源", "次新股",
    "次新股(核准制次新股)", "注册制次新股", "新股", "连板", "昨日涨停", "首板",
    "反包", "公告", "回购", "高送转", "分红", "除权", "复牌", "退市", "微盘",
    "业绩增长", "中报增长", "一季报增长", "三季报增长", "年报增长", "季报增长",
    "昨日连板", "昨日首板", "昨日反包", "沪股通", "深股通", "融资融券",
})

_THEME_SYNONYMS: dict[str, tuple[str, ...]] = {
    "芯片": ("芯片", "半导体", "集成电路", "晶圆", "光刻", "封测", "存储"),
    "半导体": ("半导体", "芯片", "集成电路", "晶圆", "光刻", "封测"),
    "机器人": ("机器人", "丝杠", "减速器", "伺服", "灵巧手", "传感器", "执行器", "电机"),
    "人工智能": ("人工智能", "算力", "大模型", "智能体", "服务器", "光模块", "AI"),
    "算力": ("算力", "服务器", "液冷", "光模块", "CPO", "数据中心", "交换机", "IDC"),
    "锂电池": ("锂电", "电池", "正极", "负极", "电解液", "隔膜", "锂矿", "碳酸锂"),
    "新能源": ("新能源", "锂电", "储能", "充电桩", "汽车电子", "电机电控"),
    "光伏": ("光伏", "硅料", "硅片", "电池片", "组件", "逆变器", "太阳能"),
    "汽车零部件": ("汽车", "汽配", "底盘", "转向", "制动", "热管理", "轮毂", "内饰"),
    "商业航天": ("航天", "卫星", "火箭", "遥感", "北斗", "宇航"),
    "低空经济": ("低空", "无人机", "通航", "飞行器", "eVTOL", "空管"),
    "军工": ("军工", "航空", "航天", "国防", "雷达", "导弹", "舰船", "航发"),
    "医药": ("医药", "制药", "生物", "医疗", "创新药", "原料药", "器械", "CXO"),
    "消费电子": ("消费电子", "声学", "光学", "模组", "终端", "散热", "连接器"),
    "智能电网": ("电网", "变压器", "开关", "特高压", "配网", "电表", "继电保护"),
    "化工": ("化工", "化学", "新材料", "树脂", "氟化工", "农药", "化肥", "聚氨酯"),
    "有色金属": ("有色", "铜", "铝", "稀土", "钨", "钼", "锡", "黄金", "锂"),
    "通信": ("通信", "光通信", "基站", "光纤", "光缆", "射频", "5G"),
}

_NEG_GUARD_RX = re.compile(r"(未|尚未|暂未|没有|并不|不再|取消|终止|未能|难以|尚不具备|暂不)")
_IR_POS_RX = re.compile(
    r"(批量出货|批量供货|批量交付|量产交付|正式量产|规模化供货|大批量生产|商业化放量|"
    r"取得定点|获得定点|已定点|定点通知书|中标通知书|认证通过|通过认证|通过.{0,10}验证|"
    r"进入.{0,12}供应链|大客户导入|正式投产|产能爬坡|通过验收|供货|量产|定点|中标)"
)
_IR_NEG_RX = re.compile(
    r"(尚未形成.{0,10}(?:收入|营收|规模)|暂未形成.{0,10}(?:收入|销售)|未形成.{0,10}(?:收入|营收|销售)|"
    r"暂无.{0,6}规模.{0,4}订单|未直接供货|暂未直接|无直接合作|不涉及.{0,10}业务|暂无相关业务|"
    r"暂未涉及|未合作|无业务|尚处起步|尚处于研发|技术储备阶段|距离量产尚需|对.{0,12}(?:业绩|收入)影响较小)"
)
_NOT_ABN_RX = re.compile(r"(异常波动|异动|澄清|风险提示)")
_NOT_TOX_RX = re.compile(r"(立案|处罚|问询函|关注函|警示函|退市风险|终止上市|违约|诉讼)")

_STRICT_TOX_PAT = re.compile(
    r"(?:减持计划|股东减持|立案调查|收到立案|立案告知书|退市风险|违法违规|终止上市|"
    r"风险提示|问询函|监管函|关注函|警示函|停牌核查|监管工作函|重点监控|"
    r"减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|股票交易风险提示)"
)
_STRICT_TOX_EXC = re.compile(r"(?:回复|回函|核查意见|延期的|不涉及|风险评估报告|事前认可函)")
_REG_10D_PAT = re.compile(r"(?:监管工作函|监管函|关注函|重点监控|停牌核查|问询函|警示函|风险提示)")
_REG_10D_EXC = re.compile(r"(?:回复|回函|核查意见|延期的|不涉及)")

_EPOCH_ORD = 719163  # datetime.date(1970, 1, 1).toordinal()

_CAL_CACHE: dict[str, Any] = {}
_KPL_CACHE: dict[str, Any] = {}
_SW2_CACHE: dict[str, Any] = {}
_TOX_CACHE: dict[str, Any] = {}
_SFC_WIN_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def _norm_date(dt: str, name: str = "date") -> str:
    return eng._norm_date(dt, name)


def _next_weekday(dt_s: str) -> str:
    return cn_cal.next_cn_trading_day(dt_s)


def _sqlite_ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def _norm_plate(p: str) -> str:
    return str(p or "").split("(")[0].strip()


def _get_plate_keywords(plate: str) -> tuple[str, ...]:
    p = _norm_plate(plate)
    if not p:
        return ()
    for k, syns in _THEME_SYNONYMS.items():
        if k in p:
            return syns
    stem = re.sub(r"(概念|板块|产业链|主题|题材|类)$", "", p).strip()
    if len(stem) >= 2 and stem != p:
        return (p, stem)
    return (p,)


def _pub_dt_to_avail_cal(pub_dt: str) -> int:
    s = str(pub_dt or "").strip()
    t_str = s[11:19] if len(s) >= 19 else "00:00:00"
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        d_int = datetime.date(int(s[:4]), int(s[5:7]), int(s[8:10])).toordinal() - _EPOCH_ORD
    else:
        d_int = int(pd.Timestamp(s[:10]).to_datetime64().astype("datetime64[D]").astype(np.int64))
    return d_int if t_str <= "09:25:00" else d_int + 1


def _rolling_corr_shift1(a: np.ndarray, b: np.ndarray, win: int, min_p: int) -> np.ndarray:
    """Strictly causal rolling Pearson corr of (T, K) matrices, shifted by +1 so row t uses <= t-1."""
    t_len, k_len = a.shape
    m = np.isfinite(a) & np.isfinite(b)
    a0 = np.where(m, a, 0.0).astype(np.float64)
    b0 = np.where(m, b, 0.0).astype(np.float64)
    mf = m.astype(np.float64)

    def _win_sum(x: np.ndarray) -> np.ndarray:
        cs = np.empty((t_len + 1, k_len), dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(x, axis=0, out=cs[1:])
        hi = cs[1:]
        lo = np.zeros_like(hi)
        if t_len > win:
            lo[win:] = cs[1 : t_len - win + 1]
        return hi - lo

    n = _win_sum(mf)
    sa = _win_sum(a0)
    sb = _win_sum(b0)
    saa = _win_sum(a0 * a0)
    sbb = _win_sum(b0 * b0)
    sab = _win_sum(a0 * b0)
    n_safe = np.maximum(n, 1.0)
    va = saa - (sa * sa) / n_safe
    vb = sbb - (sb * sb) / n_safe
    cov = sab - (sa * sb) / n_safe
    denom = np.sqrt(np.maximum(va, 0.0) * np.maximum(vb, 0.0))
    ok = (n >= min_p) & (va > 1e-12) & (vb > 1e-12) & (denom > 1e-12)
    raw = np.full((t_len, k_len), np.nan, dtype=np.float32)
    raw[ok] = np.clip((cov[ok] / denom[ok]), -1.0, 1.0).astype(np.float32)
    out = np.full((t_len, k_len), np.nan, dtype=np.float32)
    out[1:] = raw[:-1]
    return out


def _rolling_max_shift0(x: np.ndarray, win: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(win, min_periods=1).max().to_numpy(np.float32)


def get_s5_turnover_regime(sig_date: str) -> dict[str, Any]:
    """Compute S5 3-tier T-1 turnover switch (SH10+SZ10+20cm, excl. BSE & ETF)."""
    info = eng.compute_mkt_amt_t1(sig_date)
    amt_t = float(info["mkt_amt_t"])
    if amt_t < 1.3:
        tier, w10, w15 = "<1.3T", 0.0, 0.0
    elif amt_t < 1.7:
        tier, w10, w15 = "[1.3T,1.7T)", 0.5, 0.5
    elif amt_t < 2.0:
        tier, w10, w15 = "[1.7T,2.0T)", 1.0, 1.0
    else:
        tier, w10, w15 = ">=2.0T", 1.0, 1.5
    return {
        "sig_date": info["sig_date"],
        "mkt_amt_yi": info["mkt_amt_yi"],
        "mkt_amt_t": amt_t,
        "tier_label": tier,
        "w_05_10_10": w10,
        "w_05_10_15": w15,
        "s5ban_vol_ok": bool(1.3 <= amt_t < 2.2),
        "kayidong_vol_ok": bool(1.3 <= amt_t < 2.2),
        "abn12_vol_ok": bool(amt_t >= 1.3),
        "duli20cm_vol_ok": bool(amt_t >= 1.7),
        "duli4b_overheat_warn": bool(amt_t >= 2.0),
        "s1c_active": bool(amt_t >= 1.3),
        "n_stocks": info["n_stocks"],
    }


def _file_sig(fp: Path) -> tuple[int, int]:
    if not fp.exists():
        return (0, 0)
    st = fp.stat()
    return (int(st.st_mtime_ns), int(st.st_size))


def _get_sfc_calendar_cached() -> list[str]:
    sig = _file_sig(SFC_PQ)
    if _CAL_CACHE.get("sig") == sig:
        return _CAL_CACHE["cal"]
    col = pq.read_table(SFC_PQ, columns=["date"]).column("date")
    cal = sorted(str(x)[:10] for x in pc.unique(col).to_pylist())
    _CAL_CACHE.clear()
    _CAL_CACHE["sig"] = sig
    _CAL_CACHE["cal"] = cal
    return cal


def _load_tox_notices_cached() -> dict[str, list[tuple[str, str]]]:
    sig = _file_sig(TOX_NOTICES_PQ)
    if _TOX_CACHE.get("sig") == sig:
        return _TOX_CACHE["by_code"]
    by_code: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if TOX_NOTICES_PQ.exists():
        tbl = pq.read_table(TOX_NOTICES_PQ, columns=["sec_code", "pub_datetime_cst", "title"])
        scs = tbl.column("sec_code").to_pylist()
        pdts = tbl.column("pub_datetime_cst").to_pylist()
        ttls = tbl.column("title").to_pylist()
        for sc, pdt, ttl in zip(scs, pdts, ttls):
            by_code[str(sc or "").strip().zfill(6)].append((str(pdt or ""), str(ttl or "")))
    _TOX_CACHE.clear()
    _TOX_CACHE["sig"] = sig
    _TOX_CACHE["by_code"] = by_code
    return by_code


def _load_kpl_all_cached() -> dict[str, list[tuple[str, str]]]:
    sig = (_file_sig(KPL_MERGED_JSONL), _file_sig(KPL_V2_JSONL))
    if _KPL_CACHE.get("sig") == sig:
        return _KPL_CACHE["data"]
    by_dt: dict[str, list[tuple[str, str]]] = {}
    for fp in (KPL_MERGED_JSONL, KPL_V2_JSONL):
        if not fp.exists():
            continue
        with open(fp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt = str(obj.get("date") or "")[:10]
                if not dt:
                    continue
                if fp == KPL_V2_JSONL and dt in by_dt:
                    continue
                seen: set[tuple[str, str]] = set()
                items: list[tuple[str, str]] = []
                for p in obj.get("plates", []):
                    pn = _norm_plate(p.get("plate", ""))
                    if not pn or pn in _STYLE_NOISE_PLATES or len(pn) < 2:
                        continue
                    for s_row in p.get("stocks", []):
                        c6 = str(s_row[0]).zfill(6)
                        if (c6, pn) not in seen:
                            seen.add((c6, pn))
                            items.append((c6, pn))
                if items:
                    by_dt[dt] = items
    _KPL_CACHE.clear()
    _KPL_CACHE["sig"] = sig
    _KPL_CACHE["data"] = by_dt
    return by_dt


def _load_sw2_cached() -> pd.DataFrame:
    sig = _file_sig(SW2_PQ)
    if _SW2_CACHE.get("sig") == sig:
        return _SW2_CACHE["df"]
    sw = pd.read_parquet(SW2_PQ)
    sw["code"] = sw["code"].astype(str).str.zfill(6)
    sw["start_date"] = sw["start_date"].astype(str).str[:10]
    sw["end_date"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    _SW2_CACHE.clear()
    _SW2_CACHE["sig"] = sig
    _SW2_CACHE["df"] = sw
    return sw


def _build_sw2014_crosswalk(sw_df: pd.DataFrame) -> dict[str, str]:
    sw21 = sw_df[sw_df["is_sw2021"].fillna(False)]
    sw14 = sw_df[~sw_df["is_sw2021"].fillna(False)]
    if sw21.empty or sw14.empty:
        return {}
    sw21_top = sw21.sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
    sw14_top = sw14.sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    m = sw14_top.merge(sw21_top, on="code", how="inner")
    m = m[m["sw2_21"].notna() & m["industry_code"].notna()]
    if m.empty:
        return {}
    cw = (
        m.groupby(["industry_code", "sw2_21"]).size().reset_index(name="cnt")
        .sort_values(["industry_code", "cnt", "sw2_21"], ascending=[True, False, True], kind="mergesort")
        .drop_duplicates("industry_code", keep="first")
    )
    return dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))


def _load_sfc_window_cached(sd: str, target_bd: str) -> dict[str, Any]:
    full_cal = _get_sfc_calendar_cached()
    cal_sfc = [d for d in full_cal if d <= sd]
    if sd not in cal_sfc:
        raise AssertionError(f"sig_date {sd} not in SFC_PQ calendar (latest={full_cal[-1]})")
    key = (sd, target_bd)
    sfc_sig = _file_sig(SFC_PQ)
    cached = _SFC_WIN_CACHE.get(key)
    if cached and cached.get("sfc_sig") == sfc_sig:
        return cached
    win_dates = cal_sfc[max(0, len(cal_sfc) - 121) :]
    tbl = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "close", "amt_yi", "ret", "is_zt"],
        filters=[("date", ">=", win_dates[0]), ("date", "<=", sd)],
    )
    ext_dates = win_dates + [target_bd]
    t_ext = len(ext_dates)
    t_target = t_ext - 1
    d2t = {d: i for i, d in enumerate(ext_dates)}
    de = pc.dictionary_encode(tbl.column("date")).combine_chunks()
    ce = pc.dictionary_encode(tbl.column("code6")).combine_chunks()
    d_map = np.array([d2t[str(x)[:10]] for x in de.dictionary.to_pylist()], dtype=np.int32)
    st = d_map[de.indices.to_numpy(zero_copy_only=False)]
    c_dict = [str(x).zfill(6) for x in ce.dictionary.to_pylist()]
    panel_codes = sorted(set(c_dict))
    c2j = {c: i for i, c in enumerate(panel_codes)}
    n_stk = len(panel_codes)
    c_map = np.array([c2j[c] for c in c_dict], dtype=np.int32)
    sj = c_map[ce.indices.to_numpy(zero_copy_only=False)]

    close_a = tbl.column("close").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    amt_a = tbl.column("amt_yi").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    ret_a = tbl.column("ret").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    zt_a = pc.fill_null(tbl.column("is_zt"), False).to_numpy(zero_copy_only=False).astype(bool, copy=False)

    keys = st.astype(np.int64) * max(n_stk, 1) + sj.astype(np.int64)
    if len(keys) > 1 and len(np.unique(keys)) < len(keys):
        order = np.argsort(keys, kind="mergesort")
        keys_s = keys[order]
        keep_mask = np.empty(len(keys_s), dtype=bool)
        keep_mask[0] = True
        keep_mask[1:] = keys_s[1:] != keys_s[:-1]
        pick = order[keep_mask]
        st, sj = st[pick], sj[pick]
        close_a, amt_a, ret_a, zt_a = close_a[pick], amt_a[pick], ret_a[pick], zt_a[pick]

    ret_mat = np.full((t_ext, n_stk), np.nan, dtype=np.float64)
    zt_mat = np.zeros((t_ext, n_stk), dtype=bool)
    trad = np.isfinite(close_a) & (close_a > 0) & np.isfinite(amt_a) & (amt_a > 0) & np.isfinite(ret_a)
    ret_mat[st, sj] = np.where(trad, ret_a, np.nan)
    zt_mat[st, sj] = zt_a & trad
    mkt_mean = np.nanmean(ret_mat[:t_target], axis=1, keepdims=True)
    ex_ret = np.full((t_ext, n_stk), np.nan, dtype=np.float64)
    ex_ret[:t_target] = ret_mat[:t_target] - mkt_mean
    valid_ex = np.isfinite(ex_ret)
    ex0 = np.where(valid_ex, ex_ret, 0.0).astype(np.float64)

    if len(_SFC_WIN_CACHE) >= 8:
        _SFC_WIN_CACHE.clear()
    payload = {
        "sfc_sig": sfc_sig, "cal_sfc": cal_sfc, "full_cal": full_cal,
        "ext_dates": ext_dates, "t_ext": t_ext, "t_target": t_target,
        "panel_codes": panel_codes, "c2j": c2j, "n_stk": n_stk,
        "ex_ret": ex_ret, "zt_mat": zt_mat, "valid_ex": valid_ex, "ex0": ex0,
    }
    _SFC_WIN_CACHE[key] = payload
    return payload


def _prepare_kpl_for_sd(
    sd: str, kpl_plates_by_code: dict[str, Any] | None,
) -> dict[str, list[tuple[str, str]]]:
    base_kpl = _load_kpl_all_cached()
    kpl_raw = {dt: items for dt, items in base_kpl.items() if dt <= sd}
    if not kpl_plates_by_code:
        return kpl_raw
    cur_items = list(kpl_raw.get(sd, []))
    seen = set(cur_items)
    for c_raw, p_val in kpl_plates_by_code.items():
        c6 = str(c_raw or "").strip().zfill(6)
        if not c6:
            continue
        raw_list = [p_val] if isinstance(p_val, (str, dict)) else list(p_val or [])
        for item in raw_list:
            pn_raw = item.get("plate", "") if isinstance(item, dict) else item
            pn = _norm_plate(str(pn_raw or ""))
            if pn and pn not in _STYLE_NOISE_PLATES and len(pn) >= 2 and (c6, pn) not in seen:
                seen.add((c6, pn))
                cur_items.append((c6, pn))
    if cur_items:
        kpl_raw[sd] = cur_items
    return kpl_raw


def _compute_kpl_prim_and_tape(
    sd: str, target_bd: str, c_list: list[str], sfc_ctx: dict[str, Any],
    kpl_plates_by_code: dict[str, Any] | None,
) -> dict[str, Any]:
    kpl_raw = _prepare_kpl_for_sd(sd, kpl_plates_by_code)
    all_plates = sorted({pn for items in kpl_raw.values() for _, pn in items})
    p2id = {p: i for i, p in enumerate(all_plates)}
    n_p = len(all_plates)
    cal_all = sorted(set(kpl_raw.keys()) | set(sfc_ctx["cal_sfc"]) | {target_bd})
    u_map = {d: i for i, d in enumerate(cal_all)}
    ext_to_u = np.array([u_map[d] for d in sfc_ctx["ext_dates"]], dtype=np.int32)
    t_target = sfc_ctx["t_target"]
    c2j = sfc_ctx["c2j"]

    cand_set = set(c_list)
    cand_events: dict[str, list[tuple[int, int]]] = {c: [] for c in c_list}
    plate_u_stocks: list[list[tuple[int, int]]] = [[] for _ in range(n_p)]
    for dt, items in kpl_raw.items():
        u = u_map[dt]
        for c6, pn in items:
            pid = p2id[pn]
            if c6 in cand_set:
                cand_events[c6].append((u, pid))
            j = c2j.get(c6)
            if j is not None:
                plate_u_stocks[pid].append((u, j))

    u_t = int(ext_to_u[t_target])
    u_t1 = int(ext_to_u[t_target - 1])
    prim_pid: dict[str, int] = {}
    cnt_180: dict[str, int] = {}
    focus_180: dict[str, float] = {}
    for c6 in c_list:
        evs = sorted(cand_events[c6])
        if not evs or evs[-1][0] < u_t - 180:
            prim_pid[c6], cnt_180[c6], focus_180[c6] = -1, 0, 0.0
            continue
        c180: dict[int, int] = defaultdict(int)
        t1_pids: list[int] = []
        last_pid, tot_180 = -1, 0
        for uk, pk in reversed(evs):
            if uk < u_t - 180:
                break
            c180[pk] += 1
            tot_180 += 1
            if last_pid == -1:
                last_pid = pk
            if uk == u_t1:
                t1_pids.append(pk)
        best_p = max(t1_pids, key=lambda p_: c180[p_]) if t1_pids else last_pid
        prim_pid[c6] = best_p
        cnt_180[c6] = int(c180[best_p])
        focus_180[c6] = float(np.float32(c180[best_p] / max(tot_180, 1)))

    return {
        "all_plates": all_plates, "n_p": n_p, "ext_to_u": ext_to_u,
        "plate_u_stocks": plate_u_stocks, "prim_pid": prim_pid,
        "cnt_180": cnt_180, "focus_180": focus_180,
    }


def _compute_kpl_indices_and_rev_top1(
    c_list: list[str], sfc_ctx: dict[str, Any], kinfo: dict[str, Any],
) -> dict[str, Any]:
    t_target = sfc_ctx["t_target"]
    ex_ret, zt_mat = sfc_ctx["ex_ret"], sfc_ctx["zt_mat"]
    valid_ex, ex0, c2j = sfc_ctx["valid_ex"], sfc_ctx["ex0"], sfc_ctx["c2j"]
    n_p, ext_to_u = kinfo["n_p"], kinfo["ext_to_u"]
    prim_pid, all_plates = kinfo["prim_pid"], kinfo["all_plates"]
    need_pids = {pid for pid in prim_pid.values() if pid >= 0}
    t_20_start = max(0, t_target - 20)
    win20 = t_target - t_20_start
    kpl_idx_20 = np.full((win20, n_p), np.nan, dtype=np.float64)

    kpl_c20_own = {c6: np.nan for c6 in c_list}
    kpl_c60_own = {c6: np.nan for c6 in c_list}
    kpl_mc20_own = {c6: np.nan for c6 in c_list}
    kpl_t15_ex = {c6: np.nan for c6 in c_list}
    kpl_t15_zt = {c6: np.nan for c6 in c_list}

    for pid, evs_p in enumerate(kinfo["plate_u_stocks"]):
        if not evs_p:
            continue
        is_prim = pid in need_pids
        plate_js = sorted({je for _, je in evs_p})
        if len(plate_js) < 3 and not is_prim:
            continue
        evs_p.sort()
        j2loc = {je: idx for idx, je in enumerate(plate_js)}
        pjs_arr = np.array(plate_js, dtype=np.int32)
        t_lo = 0 if is_prim else t_20_start
        pool_sub = np.zeros((t_target - t_lo, len(plate_js)), dtype=bool)
        last_seen: dict[int, int] = {}
        ep_ptr, n_ep = 0, len(evs_p)
        u_lo_cut = int(ext_to_u[t_lo]) - 180
        while ep_ptr < n_ep and evs_p[ep_ptr][0] < int(ext_to_u[t_lo]):
            ue, je = evs_p[ep_ptr]
            if ue >= u_lo_cut:
                last_seen[je] = ue
            ep_ptr += 1
        for tau in range(t_lo, t_target):
            u_tau = int(ext_to_u[tau])
            while ep_ptr < n_ep and evs_p[ep_ptr][0] < u_tau:
                last_seen[evs_p[ep_ptr][1]] = evs_p[ep_ptr][0]
                ep_ptr += 1
            cut_u = u_tau - 180
            act_loc = [j2loc[je] for je, lu in last_seen.items() if lu >= cut_u]
            if act_loc:
                pool_sub[tau - t_lo, act_loc] = True

        cnt_p = (pool_sub & valid_ex[t_lo:t_target, pjs_arr]).sum(axis=1)
        sum_p = (pool_sub * ex0[t_lo:t_target, pjs_arr]).sum(axis=1)
        ok_p = cnt_p >= 3
        p_idx = np.full(t_target - t_lo, np.nan, dtype=np.float64)
        p_idx[ok_p] = sum_p[ok_p] / cnt_p[ok_p]
        kpl_idx_20[:, pid] = p_idx[t_20_start - t_lo : t_target - t_lo] if is_prim else p_idx

        if is_prim:
            p_cands = [c6 for c6 in c_list if prim_pid[c6] == pid and c6 in c2j]
            if not p_cands:
                continue
            cand_js = np.array([c2j[c6] for c6 in p_cands], dtype=np.int32)
            cand_loc = np.array([j2loc[j] if j in j2loc else -1 for j in cand_js], dtype=np.int32)
            sub_ex = ex_ret[: t_target + 1, cand_js]
            sub_pool = np.zeros((t_target + 1, len(p_cands)), dtype=bool)
            for idx_loc, lj in enumerate(cand_loc):
                if lj >= 0:
                    sub_pool[:t_target, idx_loc] = pool_sub[:, lj]
            sub_v = np.isfinite(sub_ex)
            cnt_ext = np.append(cnt_p, 0)[:, None]
            sum_ext = np.append(sum_p, 0.0)[:, None]
            cnt_loo = np.where(sub_pool & sub_v, cnt_ext - 1, cnt_ext)
            sum_loo = np.where(sub_pool & sub_v, sum_ext - np.where(sub_v, sub_ex, 0.0), sum_ext)
            p_loo = np.where(cnt_loo >= 2, sum_loo / np.maximum(cnt_loo, 1), np.nan)
            rc20 = _rolling_corr_shift1(sub_ex, p_loo, 20, 10)
            rc60 = _rolling_corr_shift1(sub_ex, p_loo, 60, 15)
            rmc20 = _rolling_max_shift0(rc20, 101)
            lo120 = max(0, t_target - 120)
            w_p = p_idx[lo120:t_target]
            fin = np.flatnonzero(np.isfinite(w_p))
            for idx_loc, c6 in enumerate(p_cands):
                kpl_c20_own[c6] = float(rc20[t_target, idx_loc])
                kpl_c60_own[c6] = float(rc60[t_target, idx_loc])
                kpl_mc20_own[c6] = float(rmc20[t_target, idx_loc])
                if len(fin) >= 10:
                    k_top = min(15, len(fin))
                    top_loc = fin[np.argpartition(w_p[fin], -k_top)[-k_top:]] + lo120
                    s_ex_t = ex_ret[top_loc, cand_js[idx_loc]]
                    s_zt_t = zt_mat[top_loc, cand_js[idx_loc]]
                    vc = int(np.isfinite(s_ex_t).sum())
                    if vc >= 5:
                        kpl_t15_ex[c6] = float(np.float32(np.nanmean(s_ex_t) * 100.0))
                        kpl_t15_zt[c6] = float(np.float32(np.where(np.isfinite(s_ex_t), s_zt_t, 0.0).sum() / vc))

    return {
        "kpl_idx_20": kpl_idx_20, "kpl_c20_own": kpl_c20_own,
        "kpl_c60_own": kpl_c60_own, "kpl_mc20_own": kpl_mc20_own,
        "kpl_t15_ex": kpl_t15_ex, "kpl_t15_zt": kpl_t15_zt,
    }


def _compute_rev_top1_kpl_20d(
    c_list: list[str], sfc_ctx: dict[str, Any], kinfo: dict[str, Any], kidx: dict[str, Any],
) -> tuple[dict[str, float], dict[str, str]]:
    rev_corr = {c6: np.nan for c6 in c_list}
    rev_plate = {c6: "" for c6 in c_list}
    valid_c = [c6 for c6 in c_list if c6 in sfc_ctx["c2j"]]
    if not valid_c:
        return rev_corr, rev_plate
    t_target = sfc_ctx["t_target"]
    t_20_start = max(0, t_target - 20)
    x_w = sfc_ctx["ex_ret"][t_20_start:t_target, [sfc_ctx["c2j"][c] for c in valid_c]]
    y_w = kidx["kpl_idx_20"]
    act_c = np.flatnonzero(np.isfinite(y_w).sum(axis=0) >= 10)
    if len(act_c) == 0:
        return rev_corr, rev_plate

    mx = np.isfinite(x_w)
    my = np.isfinite(y_w[:, act_c])
    x0 = np.where(mx, x_w, 0.0)
    y0 = np.where(my, y_w[:, act_c], 0.0)
    mxf = mx.astype(np.float64)
    myf = my.astype(np.float64)
    n_m = mxf.T @ myf
    sx = x0.T @ myf
    sy = mxf.T @ y0
    sxx = (x0 * x0).T @ myf
    syy = mxf.T @ (y0 * y0)
    sxy = x0.T @ y0
    ns = np.maximum(n_m, 1.0)
    vx = sxx - (sx * sx) / ns
    vy = syy - (sy * sy) / ns
    cov = sxy - (sx * sy) / ns
    den = np.sqrt(np.maximum(vx, 0.0) * np.maximum(vy, 0.0))
    ok = (n_m >= 10) & (vx > 1e-12) & (vy > 1e-12) & (den > 1e-12)
    cmat = np.full(n_m.shape, np.nan, dtype=np.float64)
    cmat[ok] = np.clip(cov[ok] / den[ok], -1.0, 1.0)
    col_map = np.full(kinfo["n_p"], -1, dtype=np.int32)
    col_map[act_c] = np.arange(len(act_c), dtype=np.int32)
    for ri, c6 in enumerate(valid_c):
        pid = kinfo["prim_pid"][c6]
        if pid >= 0 and col_map[pid] >= 0:
            cmat[ri, col_map[pid]] = np.float64(np.float32(kidx["kpl_c20_own"][c6]))
        cf = np.where(np.isfinite(cmat[ri]), cmat[ri], -9.0)
        bc = int(np.argmax(cf))
        if cf[bc] > -2.0:
            rev_corr[c6] = float(np.float32(cf[bc]))
            rev_plate[c6] = kinfo["all_plates"][int(act_c[bc])]
    return rev_corr, rev_plate


def _compute_sw2_fallback(
    sd: str, c_list: list[str], sfc_ctx: dict[str, Any],
) -> dict[str, dict[str, float]]:
    sw = _load_sw2_cached()
    sw = sw[sw["start_date"] <= sd].copy()
    xwalk = _build_sw2014_crosswalk(sw)
    sw["sw2_res"] = sw["sw2"].fillna(sw["industry_code"].astype(str).map(xwalk))
    sw = sw[sw["sw2_res"].notna()].sort_values(["code", "start_date", "sw2_res"], kind="mergesort")
    sw_names = sorted(sw["sw2_res"].unique())
    s2id = {s: idx for idx, s in enumerate(sw_names)}
    c2j, t_ext, t_target = sfc_ctx["c2j"], sfc_ctx["t_ext"], sfc_ctx["t_target"]
    sw2_id = np.full((t_ext, sfc_ctx["n_stk"]), -1, dtype=np.int16)
    d_arr = np.array(sfc_ctx["ext_dates"], dtype="<U10")
    for r in sw.itertuples(index=False):
        j = c2j.get(r.code)
        if j is not None:
            t0_s = int(np.searchsorted(d_arr, r.start_date, side="left"))
            t1_s = int(np.searchsorted(d_arr, r.end_date, side="right"))
            if t1_s > t0_s:
                sw2_id[t0_s:t1_s, j] = s2id[r.sw2_res]

    out = {c6: {"c60": np.nan, "mc20": np.nan, "t15_ex": np.nan, "t15_zt": np.nan} for c6 in c_list}
    need_sids = {int(sw2_id[t_target - 1, c2j[c6]]) for c6 in c_list if c6 in c2j and sw2_id[t_target - 1, c2j[c6]] >= 0}
    valid_ex, ex0, ex_ret, zt_mat = sfc_ctx["valid_ex"], sfc_ctx["ex0"], sfc_ctx["ex_ret"], sfc_ctx["zt_mat"]
    for sid in need_sids:
        s_cands = [c6 for c6 in c_list if c6 in c2j and int(sw2_id[t_target - 1, c2j[c6]]) == sid]
        cand_js = np.array([c2j[c6] for c6 in s_cands], dtype=np.int32)
        mask = sw2_id[:t_target] == sid
        cnt = (mask & valid_ex[:t_target]).sum(axis=1)
        ssum = (mask * ex0[:t_target]).sum(axis=1)
        ok_d = cnt >= 3
        idx_s = np.full(t_target, np.nan, dtype=np.float64)
        idx_s[ok_d] = ssum[ok_d] / cnt[ok_d]
        sub_mask = mask[:, cand_js]
        sub_v = valid_ex[:t_target, cand_js]
        cnt_m = np.where(sub_v, cnt[:, None] - 1, cnt[:, None])
        sum_m = np.where(sub_v, ssum[:, None] - ex0[:t_target, cand_js], ssum[:, None])
        loo_s = np.where((cnt_m >= 2) & sub_mask, sum_m / np.maximum(cnt_m, 1), np.nan)
        loo_ext = np.vstack([loo_s, np.full((1, len(cand_js)), np.nan)])
        sub_ex = ex_ret[: t_target + 1, cand_js]
        sc20 = _rolling_corr_shift1(sub_ex, loo_ext, 20, 15)
        sc60 = _rolling_corr_shift1(sub_ex, loo_ext, 60, 20)
        smc20 = _rolling_max_shift0(sc20, 101)
        lo120 = max(0, t_target - 120)
        w_s = idx_s[lo120:t_target]
        fin = np.flatnonzero(np.isfinite(w_s))
        for idx_loc, c6 in enumerate(s_cands):
            out[c6]["c60"] = float(sc60[t_target, idx_loc])
            out[c6]["mc20"] = float(smc20[t_target, idx_loc])
            if len(fin) >= 10:
                k_top = min(15, len(fin))
                top_loc = fin[np.argpartition(w_s[fin], -k_top)[-k_top:]] + lo120
                s_ex_t = ex_ret[top_loc, cand_js[idx_loc]]
                s_zt_t = zt_mat[top_loc, cand_js[idx_loc]]
                vc = int(np.isfinite(s_ex_t).sum())
                if vc >= 5:
                    out[c6]["t15_ex"] = float(np.float32(np.nanmean(s_ex_t) * 100.0))
                    out[c6]["t15_zt"] = float(np.float32(np.where(np.isfinite(s_ex_t), s_zt_t, 0.0).sum() / vc))
    return out


def _compute_cb_mainop(
    sd: str, c_list: list[str], prim_pid: dict[str, int], all_plates: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    mainop_match = {c6: 0.0 for c6 in c_list}
    mainop_rev_only = {c6: 0.0 for c6 in c_list}
    if not c_list or not CB_PQ.exists():
        return mainop_match, mainop_rev_only
    cb = pq.read_table(
        CB_PQ,
        columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct", "mainop_type"],
        filters=[("code", "in", c_list)],
    ).to_pandas()
    if cb.empty:
        return mainop_match, mainop_rev_only
    cb["pdate"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["pdate"] <= sd].copy()
    cb["code"] = cb["code"].astype(str).str.zfill(6)

    mp = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & cb["item_name"].notna()].copy()
    if not mp.empty:
        mp["rdate"] = mp["report_date"].astype(str).str[:10]
        mp["is_prod"] = (mp["mainop_type"].astype(str) == "2").astype(np.int8)
        for c6, grp in mp.groupby("code"):
            pid = prim_pid.get(c6, -1)
            if pid < 0:
                continue
            g2 = grp[grp["pdate"] == grp["pdate"].max()]
            g3 = g2[g2["rdate"] == g2["rdate"].max()]
            if (g3["is_prod"] == 1).any():
                g3 = g3[g3["is_prod"] == 1]
            kws = _get_plate_keywords(all_plates[pid])
            best_m, best_pct = 0.0, 0.0
            for r in g3.itertuples(index=False):
                nm = str(r.item_name)
                pct = float(r.revenue_pct) if pd.notna(r.revenue_pct) else 0.0
                if any(kw in nm for kw in kws):
                    best_m = max(best_m, max(0.05, pct))
                    best_pct = max(best_pct, pct)
            mainop_match[c6] = float(np.float32(min(1.0, best_m)))
            mainop_rev_only[c6] = float(np.float32(min(1.0, best_pct)))

    irm = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"]
    for c6, grp in irm.groupby("code"):
        pid = prim_pid.get(c6, -1)
        if pid < 0:
            continue
        kws = _get_plate_keywords(all_plates[pid])
        terms = grp["item_name"].astype(str).tolist()
        if any(kw in term for term in terms for kw in kws):
            mainop_match[c6] = float(np.float32(min(1.0, mainop_match[c6] + 0.15)))
    return mainop_match, mainop_rev_only


def _compute_notices_and_ir(
    sd: str, target_bd: str, c_list: list[str],
) -> tuple[dict[str, int], dict[str, int], dict[str, float], dict[str, float]]:
    abn_90 = {c6: 0 for c6 in c_list}
    tox_90 = {c6: 0 for c6 in c_list}
    ir_pos_180 = {c6: 0.0 for c6 in c_list}
    ir_neg_90 = {c6: 0.0 for c6 in c_list}
    if not c_list:
        return abn_90, tox_90, ir_pos_180, ir_neg_90

    dt_cut = f"{sd} 23:59:59"
    tbd_d = datetime.date.fromisoformat(target_bd)
    dt_cal = tbd_d.toordinal() - _EPOCH_ORD
    d90_lo, d180_lo = dt_cal - 90, dt_cal - 180
    lo_92 = (tbd_d - datetime.timedelta(days=92)).isoformat()
    lo_182 = (tbd_d - datetime.timedelta(days=182)).isoformat()
    ph = ",".join("?" for _ in c_list)
    all_n_rows: list[tuple[Any, Any, Any]] = []
    if NOTICES_DB.exists():
        con_n = _sqlite_ro(NOTICES_DB)
        try:
            all_n_rows.extend(con_n.execute(
                f"SELECT sec_code, pub_datetime_cst, title FROM notices WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?",
                (*c_list, lo_92, dt_cut),
            ).fetchall())
        finally:
            con_n.close()
    tox_by_code = _load_tox_notices_cached()
    for c6 in c_list:
        for pdt, ttl in tox_by_code.get(c6, ()):
            if lo_92 <= pdt <= dt_cut:
                all_n_rows.append((c6, pdt, ttl))

    seen_not: set[tuple[str, str, str]] = set()
    for sc, pdt, ti in all_n_rows:
        c6 = str(sc).zfill(6)
        ti_s = str(ti or "").strip()
        is_abn = bool(_NOT_ABN_RX.search(ti_s))
        is_tox = bool(_NOT_TOX_RX.search(ti_s))
        if not (is_abn or is_tox):
            continue
        key = (c6, str(pdt)[:10], ti_s[:60])
        if key in seen_not:
            continue
        seen_not.add(key)
        av = _pub_dt_to_avail_cal(str(pdt))
        if d90_lo <= av <= dt_cal:
            if is_abn:
                abn_90[c6] += 1
            if is_tox:
                tox_90[c6] += 1

    if IR_QA_DB.exists():
        con_ir = _sqlite_ro(IR_QA_DB)
        try:
            rows_ir = con_ir.execute(
                f"SELECT sec_code, pub_datetime_cst, title, full_text, fetch_status FROM ir_qa WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?",
                (*c_list, lo_182, dt_cut),
            ).fetchall()
        finally:
            con_ir.close()
        for sc, pdt, ti, ft, fst in rows_ir:
            if str(fst or "") != "DONE":
                continue
            c6 = str(sc).zfill(6)
            txt = f"{ti or ''}\n{ft or ''}"
            pos_sc = neg_sc = 0.0
            for m in _IR_POS_RX.finditer(txt):
                ctx_s = txt[max(0, m.start() - 12) : min(len(txt), m.end() + 8)]
                if _NEG_GUARD_RX.search(ctx_s):
                    neg_sc += 1.0
                else:
                    pos_sc += 1.0
            neg_hits = _IR_NEG_RX.findall(txt)
            if neg_hits:
                neg_sc += float(len(neg_hits))
            av = _pub_dt_to_avail_cal(str(pdt))
            if d180_lo <= av <= dt_cal:
                ir_pos_180[c6] += min(pos_sc, 5.0)
            if d90_lo <= av <= dt_cal:
                ir_neg_90[c6] += min(neg_sc, 5.0)
    return abn_90, tox_90, ir_pos_180, ir_neg_90


def compute_live_s5_features(
    sig_date: str,
    codes: list[str],
    kpl_plates_by_code: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute live strict-PIT (<= sig_date) S5 authenticity & mainop features for candidate codes."""
    sd = _norm_date(sig_date, "sig_date")
    c_list = sorted({str(c).strip().zfill(6) for c in codes if c})
    if not c_list:
        return {}

    full_cal = _get_sfc_calendar_cached()
    cal_le = [d for d in full_cal if d <= sd]
    if sd not in cal_le:
        raise AssertionError(f"sig_date {sd} not in SFC_PQ calendar (latest={full_cal[-1]})")
    idx_sd = len(cal_le) - 1
    target_bd = full_cal[idx_sd + 1] if idx_sd + 1 < len(full_cal) else cn_cal.next_cn_trading_day(sd)

    sfc_ctx = _load_sfc_window_cached(sd, target_bd)
    kinfo = _compute_kpl_prim_and_tape(sd, target_bd, c_list, sfc_ctx, kpl_plates_by_code)
    kidx = _compute_kpl_indices_and_rev_top1(c_list, sfc_ctx, kinfo)
    rev_corr, rev_plate = _compute_rev_top1_kpl_20d(c_list, sfc_ctx, kinfo, kidx)
    sw2_fb = _compute_sw2_fallback(sd, c_list, sfc_ctx)
    m_match, m_rev = _compute_cb_mainop(sd, c_list, kinfo["prim_pid"], kinfo["all_plates"])
    abn_90, tox_90, ir_pos, ir_neg = _compute_notices_and_ir(sd, target_bd, c_list)

    out: dict[str, dict[str, Any]] = {}
    for c6 in c_list:
        kc60, km20 = kidx["kpl_c60_own"][c6], kidx["kpl_mc20_own"][c6]
        ktex, ktzt = kidx["kpl_t15_ex"][c6], kidx["kpl_t15_zt"][c6]
        sf = sw2_fb[c6]
        tc60 = kc60 if np.isfinite(kc60) else sf["c60"]
        tm20 = km20 if np.isfinite(km20) else sf["mc20"]
        tex = ktex if np.isfinite(ktex) else sf["t15_ex"]
        tzt = ktzt if np.isfinite(ktzt) else sf["t15_zt"]

        if np.isfinite(tc60):
            zt_sc = np.float32(np.clip((0.0 if not np.isfinite(tzt) else tzt) / 0.35, 0.0, 1.0) * 40.0)
            ex_sc = np.float32(np.clip((0.0 if not np.isfinite(tex) else tex) / 4.0, 0.0, 1.0) * 30.0)
            cr_max = max(np.float32(tc60), np.float32(0.0 if not np.isfinite(tm20) else tm20))
            cr_sc = np.float32(np.clip(cr_max / 0.65, 0.0, 1.0) * 30.0)
            t_sync = float(np.float32(zt_sc + ex_sc + cr_sc))
        else:
            t_sync = float("nan")

        ir_p, ir_n, abn_c = float(np.float32(ir_pos[c6])), float(np.float32(ir_neg[c6])), int(abn_90[c6])
        falsify = ((ir_n > 0.0) or (abn_c > 0)) and ((0.0 if not np.isfinite(tc60) else tc60) < 0.20) and (ir_p == 0.0)
        cnt180, foc180 = int(kinfo["cnt_180"][c6]), float(kinfo["focus_180"][c6])
        if np.isfinite(tc60):
            k_cnt_n = np.float32(np.clip(cnt180 / 5.0, 0.0, 1.0))
            k_hist = float(np.float32((foc180 * 10.0 + k_cnt_n * 10.0) if cnt180 > 0 else 0.0))
            pos_v = float(np.float32(np.clip(m_match[c6] * 15.0, 0.0, 10.0) + np.clip(ir_p * 2.5, 0.0, 10.0)))
            neg_p = float(np.float32((25.0 if falsify else 0.0) + np.clip(ir_n * 5.0, 0.0, 15.0)))
            nf = float(np.float32(np.clip(np.float32(t_sync) * np.float32(0.65) + k_hist + pos_v - neg_p, 0.0, 100.0)))
        else:
            nf = float("nan")

        pid = kinfo["prim_pid"][c6]
        out[c6] = {
            "sig_date": sd, "buy_date_ref": target_bd,
            "auth_tape_nonfin_score": nf,
            "rev_top1_kpl_corr_20d": float(rev_corr[c6]) if np.isfinite(rev_corr[c6]) else float("nan"),
            "mainop_match_rev_pct": float(m_rev[c6]),
            "kpl_primary_plate": kinfo["all_plates"][pid] if pid >= 0 else "",
            "kpl_theme_cnt_180d": cnt180, "kpl_theme_focus_180d": foc180,
            "kpl_ex_corr_20d": float(kidx["kpl_c20_own"][c6]),
            "kpl_ex_corr_60d": float(kc60), "kpl_max_20d_corr_120d": float(km20),
            "kpl_top15_ex_ret_120d": float(ktex), "kpl_top15_zt_rate_120d": float(ktzt),
            "sw2_ex_corr_60d": float(sf["c60"]), "sw2_max_20d_corr_120d": float(sf["mc20"]),
            "sw2_top15_ex_ret_120d": float(sf["t15_ex"]), "sw2_top15_zt_rate_120d": float(sf["t15_zt"]),
            "tape_corr_60d": float(tc60), "tape_max_20d_corr": float(tm20),
            "tape_top15_ex_ret": float(tex), "tape_top15_zt_rate": float(tzt),
            "tape_main_up_sync_score": t_sync, "rev_top1_kpl_20d": rev_plate[c6],
            "mainop_match_kpl": float(m_match[c6]),
            "ir_pos_supply_180d": ir_p, "ir_neg_coldwater_90d": ir_n,
            "notice_abn_clarify_90d": abn_c, "notice_toxic_90d": int(tox_90[c6]),
            "hard_falsify_flag": int(falsify),
        }
    return out


def apply_s5_2to3_rank1(
    rank1_code6: str,
    base_score: float,
    sig_date: str,
    pass_thr: float = 90.0,
    enable_ref3: bool = True,
    features: dict[str, Any] | None = None,
    kpl_plates_by_code: dict[str, Any] | None = None,
    regime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply S5 ANC + optional REF3 penalty to locked s_2to3 Rank-1 (strict NO_PROMOTE)."""
    c6 = str(rank1_code6).strip().zfill(6)
    sd = _norm_date(sig_date, "sig_date")
    reg = regime if regime is not None else get_s5_turnover_regime(sd)
    w10 = float(reg["w_05_10_10"])
    feat = features if features is not None else compute_live_s5_features(sd, [c6], kpl_plates_by_code=kpl_plates_by_code)[c6]

    nf_val = feat.get("auth_tape_nonfin_score")
    anc_hit = (nf_val is None) or (not np.isfinite(nf_val)) or (float(nf_val) <= ANC_Q25)
    delta_anc = round(-10.0 * w10, 6) if (anc_hit and w10 > 0) else 0.0

    ref3_val = feat.get("rev_top1_kpl_corr_20d")
    ref3_fin = ref3_val is not None and np.isfinite(ref3_val)
    ref3_s_pos = float(np.clip((float(ref3_val) - REF3_Q10) / (REF3_Q90 - REF3_Q10), 0.0, 1.0)) if ref3_fin else 0.0
    ref3_hit = bool(enable_ref3 and (ref3_s_pos >= 0.75))
    delta_ref3 = round(-10.0 * w10, 6) if (ref3_hit and w10 > 0) else 0.0

    base_f, thr_f = float(base_score), float(pass_thr)
    s5_score = float(base_f + delta_anc + delta_ref3)
    s5_score_core = float(base_f + delta_anc)
    s5_passed = bool(s5_score >= thr_f)
    no_promote_blocked = bool((base_f >= thr_f) and (not s5_passed))

    parts = [f"量能{reg['mkt_amt_t']:.4f}T({reg['tier_label']},权重{w10:.1f})"]
    if anc_hit:
        nf_s = f"{float(nf_val):.2f}" if (nf_val is not None and np.isfinite(nf_val)) else "NaN"
        parts.append(f"ANC命中(非财务正宗分{nf_s}<={ANC_Q25:.2f},扣{delta_anc:+.1f})")
    if ref3_hit:
        parts.append(f"REF3命中(20日主线相关{float(ref3_val):.3f}>=0.732,扣{delta_ref3:+.1f})")
    if not anc_hit and not ref3_hit:
        parts.append("ANC与REF3未触发扣分")
    if no_promote_blocked:
        parts.append(f"NO_PROMOTE置空(原分{base_f:.2f}->S5分{s5_score:.2f}<{thr_f:.1f},严禁Rank2顶位)")

    return {
        "sid": "s_2to3", "code6": c6, "sig_date": sd,
        "base_score": base_f, "pass_thr": thr_f,
        "s5_score": s5_score, "s5_score_core": s5_score_core, "s5_passed": s5_passed,
        "delta_anc": delta_anc, "delta_ref3": delta_ref3,
        "anc_hit": bool(anc_hit), "ref3_hit": ref3_hit,
        "no_promote_blocked": no_promote_blocked,
        "auth_tape_nonfin_score": nf_val, "rev_top1_kpl_corr_20d": ref3_val,
        "regime": reg, "reason": " | ".join(parts),
    }


def apply_s5_l4_rank1(
    rank1_code6: str,
    base_score: float,
    sig_date: str,
    pass_thr: float = 70.0,
    features: dict[str, Any] | None = None,
    kpl_plates_by_code: dict[str, Any] | None = None,
    regime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply S5 E02 continuous mainop penalty to locked s_20cm_l4_v11 Rank-1 (strict NO_PROMOTE)."""
    c6 = str(rank1_code6).strip().zfill(6)
    sd = _norm_date(sig_date, "sig_date")
    reg = regime if regime is not None else get_s5_turnover_regime(sd)
    w15 = float(reg["w_05_10_15"])
    feat = features if features is not None else compute_live_s5_features(sd, [c6], kpl_plates_by_code=kpl_plates_by_code)[c6]

    e02_val = feat.get("mainop_match_rev_pct")
    e02_fin = e02_val is not None and np.isfinite(e02_val)
    e02_s_pos = float(np.clip((float(e02_val) - E02_Q10) / (E02_Q90 - E02_Q10), 0.0, 1.0)) if e02_fin else 0.0
    delta_e02 = float(-8.0 * e02_s_pos * w15) if (e02_s_pos > 0 and w15 > 0) else 0.0

    base_f, thr_f = float(base_score), float(pass_thr)
    s5_score = float(base_f + delta_e02)
    s5_passed = bool(s5_score >= thr_f)
    no_promote_blocked = bool((base_f >= thr_f) and (not s5_passed))

    parts = [f"量能{reg['mkt_amt_t']:.4f}T({reg['tier_label']},权重{w15:.1f})"]
    if delta_e02 < -1e-9:
        parts.append(f"E02命中(老主营匹配{float(e02_val):.3f},扣{delta_e02:+.2f})")
    else:
        parts.append("E02未命中(老主营匹配=0)")
    if no_promote_blocked:
        parts.append(f"NO_PROMOTE置空(原分{base_f:.2f}->S5分{s5_score:.2f}<{thr_f:.1f},严禁Rank2顶位)")

    return {
        "sid": "s_20cm_l4_v11", "code6": c6, "sig_date": sd,
        "base_score": base_f, "pass_thr": thr_f,
        "s5_score": s5_score, "s5_passed": s5_passed, "delta_e02": delta_e02,
        "no_promote_blocked": no_promote_blocked,
        "mainop_match_rev_pct": float(e02_val) if e02_fin else 0.0,
        "regime": reg, "reason": " | ".join(parts),
    }


def _query_strict_tox_and_reg10(
    c6: str, t1_dt: str,
) -> tuple[list[tuple[str, str]], bool]:
    lo90 = f"{(datetime.date.fromisoformat(t1_dt) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
    lo10 = f"{(datetime.date.fromisoformat(t1_dt) - datetime.timedelta(days=10)).isoformat()} 00:00:00"
    hi = f"{t1_dt} 09:25:00"
    cand_rows: list[tuple[str, str]] = []
    tox_by_code = _load_tox_notices_cached()
    for pdt, ttl in tox_by_code.get(c6, ()):
        if lo90 <= pdt < hi:
            cand_rows.append((pdt, ttl))
    if NOTICES_DB.exists():
        con = _sqlite_ro(NOTICES_DB)
        try:
            rows = con.execute(
                "SELECT pub_datetime_cst, title FROM notices WHERE sec_code = ? AND pub_datetime_cst >= ? AND pub_datetime_cst < ?",
                (c6, lo90, hi),
            ).fetchall()
            cand_rows.extend((str(p), str(t or "")) for p, t in rows)
        finally:
            con.close()

    tox_hits: list[tuple[str, str]] = []
    seen_t: set[tuple[str, str]] = set()
    reg_10d = False
    for pdt, ttl in cand_rows:
        if _STRICT_TOX_PAT.search(ttl) and not _STRICT_TOX_EXC.search(ttl):
            k = (pdt[:10], ttl[:60])
            if k not in seen_t:
                seen_t.add(k)
                tox_hits.append((pdt, ttl))
        if pdt >= lo10 and _REG_10D_PAT.search(ttl) and not _REG_10D_EXC.search(ttl):
            reg_10d = True
    tox_hits.sort()
    return tox_hits, reg_10d


def _query_xq_cnt_pre(c6: str, bsd: str, t1_dt: str) -> int:
    lo, hi = f"{bsd} 00:00:00", f"{t1_dt} 09:25:00"
    seen_pids: set[str] = set()
    queries = [
        (XQ_DB, "SELECT post_id FROM xueqiu_posts WHERE symbol = ? AND created_time_str >= ? AND created_time_str < ?"),
        (COMM_DB, "SELECT post_id FROM community_posts WHERE source='xueqiu' AND symbol = ? AND pub_datetime_cst >= ? AND pub_datetime_cst < ?"),
    ]
    for dbp, sql in queries:
        if not dbp.exists():
            continue
        con = _sqlite_ro(dbp)
        try:
            for (pid,) in con.execute(sql, (c6, lo, hi)).fetchall():
                s = str(pid or "").strip()
                npid = s[3:] if s.startswith("xq_") else s
                if npid:
                    seen_pids.add(npid)
        finally:
            con.close()
    return len(seen_pids)


def check_s5_1to2_s1c_flag(
    code6: str,
    buy_date: str,
    buy_sig_date: str,
    check_date: str | None = None,
) -> dict[str, Any]:
    """Check S5 G2_1to2_S1c trigger: buy_sig_date mkt_amt_t >= 1.3T AND strict_cleaned_defect pre T+1 09:25."""
    c6 = str(code6).strip().zfill(6)
    bd = _norm_date(buy_date, "buy_date")
    bsd = _norm_date(buy_sig_date, "buy_sig_date")
    full_cal = _get_sfc_calendar_cached()
    if check_date is not None:
        t1_dt = _norm_date(check_date, "check_date")
    elif bd in full_cal:
        idx_b = full_cal.index(bd)
        t1_dt = full_cal[idx_b + 1] if idx_b + 1 < len(full_cal) else cn_cal.next_cn_trading_day(bd)
    else:
        t1_dt = cn_cal.next_cn_trading_day(bd)
    ref_sd = bd if bd in full_cal else ([d for d in full_cal if d <= bd][-1] if full_cal else bsd)

    reg = get_s5_turnover_regime(bsd)
    s1c_active = bool(reg["s1c_active"])
    tox_hits, reg_10d = _query_strict_tox_and_reg10(c6, t1_dt)

    zdjk_map = eng.load_zdjk_pit(ref_sd, t1_dt)
    sfc_row = pq.read_table(
        SFC_PQ, columns=["reg_letter_10d", "zdjk_active"],
        filters=[("date", "==", ref_sd), ("code6", "==", c6)],
    ).to_pandas()
    sfc_rl10 = int(sfc_row["reg_letter_10d"].iloc[0] or 0) if not sfc_row.empty else 0
    sfc_zdjk = bool(sfc_row["zdjk_active"].iloc[0]) if not sfc_row.empty else False

    abn = eng.compute_abn_spaces_batch([c6], ref_sd).get(c6, {})
    sp10 = float(abn.get("space_10d100", 100.0))
    sp30 = float(abn.get("space_30d200", 200.0))
    zdjk_act = bool((c6 in zdjk_map) or sfc_zdjk)
    a1_a4 = bool(zdjk_act or (sfc_rl10 > 0) or (sp10 <= 0.0) or (sp30 <= 18.0))
    sv_org_60d = int(att_helper.load_2to3_survey_org60(ref_sd, [c6]).get(c6, 0))
    xq_cnt = _query_xq_cnt_pre(c6, bsd, t1_dt)

    reasons: list[str] = []
    if tox_hits:
        reasons.append(f"清洗毒丸公告({len(tox_hits)}条,最新{tox_hits[-1][0][:10]})")
    if reg_10d:
        reasons.append("近10日监管/风险提示公告")
    if a1_a4:
        reasons.append(f"A1_A4硬伤(zdjk={zdjk_act},rl10={sfc_rl10},sp10={sp10:.1f}%,sp30={sp30:.1f}%)")
    if sv_org_60d >= 20:
        reasons.append(f"60日机构调研{sv_org_60d}>=20")
    if xq_cnt >= 4:
        reasons.append(f"雪球讨论{xq_cnt}>=4")

    strict_defect = bool(reasons)
    watch_active = bool(s1c_active and strict_defect)
    return {
        "code6": c6, "buy_date": bd, "buy_sig_date": bsd, "t1_check_date": t1_dt,
        "mkt_amt_t": reg["mkt_amt_t"], "tier_label": reg["tier_label"],
        "s1c_active": s1c_active,
        "strict_cleaned_defect": strict_defect,
        "s1c_watch_active": watch_active,
        "should_exit_0935_if_unsealed": watch_active,
        "defect_reasons": reasons,
        "details": {
            "strict_tox_cnt": len(tox_hits),
            "strict_tox_latest": f"{tox_hits[-1][0]}|{tox_hits[-1][1][:40]}" if tox_hits else "",
            "reg_10d": bool(reg_10d),
            "zdjk_active": zdjk_act,
            "reg_letter_10d": sfc_rl10,
            "space_10d100": sp10,
            "space_30d200": sp30,
            "sv_org_60d": sv_org_60d,
            "xq_cnt": xq_cnt,
        },
        "action_hint": (
            f"S1c预警(买日昨额{reg['mkt_amt_t']:.4f}T>=1.3T且命中{'/'.join(reasons)}): T+1 09:35未封涨停则09:40离场"
            if watch_active else
            ("量能<1.3T，S1c关闭(WATCH_SUB)" if not s1c_active else "无清洗硬伤，按S4.5正常10:30/14:30规则盯盘")
        ),
    }


def _load_sw2_map_with_2014_fallback(sd: str) -> dict[str, str]:
    mp = eng._load_sw2_pit_map(sd)
    sw = _load_sw2_cached()
    sw_le = sw[sw["start_date"] <= sd]
    xwalk = _build_sw2014_crosswalk(sw_le)
    if xwalk:
        sub = sw_le[(sw_le["end_date"] >= sd) & sw_le["sw2"].isna() & sw_le["industry_code"].notna()]
        for r in sub.sort_values(["code", "start_date"]).itertuples(index=False):
            if r.code not in mp:
                mapped = xwalk.get(str(r.industry_code))
                if mapped:
                    mp[r.code] = mapped
    return mp


def scan_proto_a_3to4_watch(sig_date: str, buy_date: str) -> dict[str, Any]:
    """Read-only Proto A (PA1_Surge18_NonYZ) 3to4 sector-surge watcher (0 capital until 2027Q1)."""
    sd, bd = eng._assert_pit_order(sig_date, buy_date)
    cols = [
        "code6", "name", "mkt", "is_st", "listed_days", "close", "amt_yi",
        "turn_pct", "real_free_mcap_yi", "is_zt", "is_yizi", "streak",
        "halt_10d", "reg_letter_10d", "zdjk_active", "tox_90d",
    ]
    df = pq.read_table(SFC_PQ, columns=cols, filters=[("date", "==", sd)]).to_pandas()
    if df.empty:
        return {
            "schema": "s5_proto_a_watch_v1", "sid": "s_proto_a_3to4_watch",
            "effective_period": STRATEGY_EFFECTIVE_PERIODS["s_proto_a_3to4_watch"],
            "watch_only": True, "capital_alloc": 0.0,
            "sig_date": sd, "buy_date": bd, "count": 0, "candidates": [],
        }

    df["c6"] = df["code6"].astype(str).str.zfill(6)
    pool = df[
        df["mkt"].isin(["SH10", "SZ10"])
        & (~df["is_st"].fillna(True))
        & (~df["name"].astype(str).str.contains("ST", na=False))
        & (df["listed_days"].fillna(0) > 20)
        & (df["is_zt"].fillna(False))
        & (df["streak"].fillna(0) == 3)
        & (~df["is_yizi"].fillna(True))
        & (~df["zdjk_active"].fillna(False))
        & (df["halt_10d"].fillna(0) == 0)
        & (df["reg_letter_10d"].fillna(0) == 0)
        & (~df["tox_90d"].fillna(False))
    ].copy()

    cands_out: list[dict[str, Any]] = []
    if not pool.empty:
        zdjk_map = eng.load_zdjk_pit(sd, bd)
        reg_map = eng.load_reg_pit(sd)
        c6_list = [
            c for c in pool["c6"].tolist()
            if (c not in zdjk_map)
            and (reg_map.get(c, {}).get("reg_letter_10d", 0) == 0)
            and (reg_map.get(c, {}).get("halt_10d", 0) == 0)
        ]
        if c6_list:
            abn_map = eng.compute_abn_spaces_batch(c6_list, sd)
            sw2_map = _load_sw2_map_with_2014_fallback(sd)
            mr = pq.read_table(
                MLR_PQ, columns=["theme_name", "amt_surge_20d", "F_zt_1d"],
                filters=[("theme_layer", "==", "SW2"), ("trade_date", "==", sd)],
            ).to_pandas()
            mr_lu = {
                str(r.theme_name): (float(r.amt_surge_20d or 0.0), float(r.F_zt_1d or 0.0))
                for r in mr.itertuples(index=False)
            }
            sub = pool[pool["c6"].isin(c6_list)].copy()
            for r in sub.itertuples(index=False):
                c6 = str(r.c6)
                ab = abn_map.get(c6, {})
                min_sp = float(ab.get("min_abn_space", 0.0))
                if min_sp <= 18.0:
                    continue
                sw2_nm = sw2_map.get(c6, "")
                surge_20d, f_zt_1d = mr_lu.get(sw2_nm, (float("nan"), float("nan")))
                if not (np.isfinite(surge_20d) and surge_20d >= 1.8):
                    continue
                rfm = float(r.real_free_mcap_yi or 0.0)
                rturn = float(r.amt_yi or 0.0) / rfm * 100.0 if rfm > 0 else float(r.turn_pct or 0.0)
                cands_out.append({
                    "code6": c6, "name": str(r.name or ""), "close": round(float(r.close or 0.0), 2),
                    "amt_yi": round(float(r.amt_yi or 0.0), 2), "real_turn_pct": round(rturn, 2),
                    "min_abn_space": round(min_sp, 2), "px_93_limit": ab.get("px_93_limit"),
                    "sw2": sw2_nm, "mr_amt_surge_20d": round(surge_20d, 4),
                    "mr_zt_1d": int(f_zt_1d) if np.isfinite(f_zt_1d) else 0,
                })
            cands_out.sort(key=lambda x: (-x["amt_yi"], x["code6"]))

    return {
        "schema": "s5_proto_a_watch_v1",
        "sid": "s_proto_a_3to4_watch",
        "effective_period": STRATEGY_EFFECTIVE_PERIODS["s_proto_a_3to4_watch"],
        "watch_only": True,
        "capital_alloc": 0.0,
        "sig_date": sd,
        "buy_date": bd,
        "count": len(cands_out),
        "candidates": cands_out,
    }


def format_proto_a_cli(res: dict[str, Any]) -> str:
    """Format read-only Proto A 3to4 watch scan output for morning pipeline."""
    if not res:
        return ""
    cands = res.get("candidates") or []
    hdr = (
        f"=== 原型 A 行业放量三进四观察 s_proto_a_3to4_watch "
        f"[2026年7月后有效 · 零资金观察至2027Q1末] "
        f"(sig={res.get('sig_date')} -> buy={res.get('buy_date')} | 命中={len(cands)}只) ==="
    )
    if not cands:
        return hdr + "\n  今日无满足 3连板非一字+SW2放量>=1.8x+空间>18% 的原型A观察标的。"
    lines = [hdr, "  [零资金观察，不进QMT下单] 命中清单:"]
    for x in cands:
        lines.append(
            f"  * {x['code6']} {x['name']:6s} | 昨收{x['close']:.2f} | 昨额{x['amt_yi']:.2f}亿 | "
            f"SW2={x['sw2']}(放量{x['mr_amt_surge_20d']:.2f}x,涨停{x['mr_zt_1d']}家) | 余{x['min_abn_space']:.2f}%"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="S5.0 regime & authenticity engine CLI check")
    ap.add_argument("--sig-date", required=True, help="T-1 close YYYY-MM-DD")
    ap.add_argument("--codes", nargs="*", default=[], help="Optional candidate codes")
    args = ap.parse_args()
    reg_info = get_s5_turnover_regime(args.sig_date)
    print(json.dumps(reg_info, ensure_ascii=False, indent=2))
    if args.codes:
        feats = compute_live_s5_features(args.sig_date, args.codes)
        print(json.dumps(feats, ensure_ascii=False, indent=2))
