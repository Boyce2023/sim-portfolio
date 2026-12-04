#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared hard-number regex parsers, giant-anchor detectors, and PIT mappers for ZSXQ Phase 2A."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import ctypes
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
V1_DIR = SIM / "backtests_astock2/zsxq_pit_upgrade_20261204"
V2_DIR = SIM / "backtests_astock2/zsxq_v2_event_state_machine_20261204"
OUT_V2_PQ = SIM / "data/feature_store/zsxq_v2_event_state_pit.parquet"

for _p in (str(V1_DIR), str(SIM / "backtests_astock2/v4_wave0_data_builders"), str(SIM / "backtests_astock/v3_long_term_strategy")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import zsxq_common as zc  # noqa: E402
import step2_build_pit_feature_stores as s2  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402
import w0_3_scanners as sc_mod  # noqa: E402

GIANT_SPECS: list[tuple[str, re.Pattern[str], bool]] = [
    ("Nvidia", re.compile(r"(?i)(?:nvidia|英伟达|nvda|\bnv\b|gb200|gb300|blackwell|rubin|h100|h200|b200|b300)"), True),
    ("Huawei", re.compile(r"(?:华为|昇腾|海思|鸿蒙|问界|尊界|Mate\s*\d+|Pura)"), False),
    ("Apple", re.compile(r"(?i)(?:\bapple\b|苹果|果链|iphone|ipad|vision\s*pro)"), True),
    ("TSMC", re.compile(r"(?i)(?:\btsmc\b|台积电|cowos)"), True),
    ("Tesla", re.compile(r"(?i)(?:\btesla\b|特斯拉|optimus|fsd|cybercab|megapack)"), True),
    ("Google", re.compile(r"(?i)(?:\bgoogle\b|谷歌|tpu|gemini|deepmind)"), True),
    ("Meta", re.compile(r"(?i)(?:\bmeta\b|llama)"), True),
    ("Microsoft", re.compile(r"(?i)(?:microsoft|微软|azure|copilot)"), True),
    ("OpenAI", re.compile(r"(?i)(?:openai|chatgpt|gpt-?[45o]|sora)"), True),
    ("AWS", re.compile(r"(?i)(?:\baws\b|亚马逊|amazon|trainium|annapurna)"), True),
]

RX_OVERSEAS_MAP = re.compile(
    r"(?i)(?:美股|纳斯达克|纳指|标普|费城半导体|\bsox\b|海外大厂|北美算力|海外算力|海外映射|美国科技|硅谷|华尔街|海外订单|出海)"
)
RX_ORDER_AMT = re.compile(
    r"(?<![投融])(?:中标|中选|签约|签署|签订|新签|在手订单|订单金额|合同金额|合同总额|获得.{0,6}订单|定点|采购|扩产投资|项目投资|拟投资|计划投资|总投资|投资额|募资)"
    r"[^\n。；;]{0,28}?(?:人民币|美元|USD|约合|约|超|达|超过|合计|总计|不超过|不低于)?\s*"
    r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?:[-~至到]\s*\d+(?:\.\d+)?)?\s*"
    r"(亿(?:美元|美金|元|港币|欧元)?|万亿韩元|万(?:美元|美金|元)|千万|百万|e(?![a-zA-Z]))"
)
RX_ORDER_BAD_CTX = re.compile(r"(?:市值|行业空间|市场空间|总盘子|GDP|投资者)")
RX_HIKE_PCT = re.compile(
    r"(?:涨价|提价|调涨|上调报价|出厂价上调|价格上调|售价上调|报价上调|拟将.{0,12}?价格上调|发函涨价)"
    r"[^\n。；;]{0,14}?(?:超|约|达|幅度)?\s*(\d+(?:\.\d+)?)\s*%"
)
RX_UNIT_PRICE = re.compile(
    r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?:元|美元|美金|万元)\s*/\s*(?:吨|kg|千克|公斤|克|平|平米|m2|GWh|Wh|颗|片|台|柜|W|瓦)"
)
RX_EARN_KW = re.compile(
    r"(?:业绩预告|业绩快报|财报|一季报|中报|半年报|三季报|年报|2[4567][QH][1-4]|Q[1-4]业绩|归母净利润|扣非净利润|营业总?收入)"
)
RX_EARN_YOY = re.compile(
    r"(同比|YoY|yoy|预增|增速|增长|大增|暴增|下滑|下降|减少|扭亏|预减|变动)[ \t：:约为超达]*([+-]?[ \t]*\d+(?:\.\d+)?)[ \t]*%"
)
RX_BEAT = re.compile(r"(?:超预期|大超预期|略超预期|远超预期|好于预期|高于预期|上修|上调(?:业绩|盈利|指引|预测))")
RX_MISS = re.compile(r"(?:低于预期|不及预期|弱于预期|逊于预期|下修|下调(?:业绩|盈利|指引|预测)|由盈转亏|大幅下滑|业绩承压|亏损扩大)")
RX_CAP_UTIL = re.compile(r"(?:产能利用率|满产|满负荷|排产|稼动率|良率)")
RX_CAP_PCT = re.compile(r"(?:产能利用率|稼动率|良率)[^\n。；;]{0,12}?(\d+(?:\.\d+)?)\s*%")
RX_LEADTIME = re.compile(r"(?:交期|交付周期|订单排至|在手订单|订单能见度)")
RX_TIME_ANCHOR = re.compile(
    r"(?:202[4-7]年|2[4-7][QH][1-4]|Q[1-4]|第[一二三四]季度|[1-9]月|1[0-2]月|上半年|下半年|今年|明年|本季度|下季度|本月)"
)
RX_VAGUE = re.compile(r"(?:据说|传闻|据传|网传|小作文|可能|有望|或许|或将|潜在|想象空间|市场传言|坊间)")


def _to_yi(num_s: str, unit: str) -> float:
    val = float(num_s.replace(",", ""))
    if unit.startswith("万亿韩元"):
        return val * 52.0
    if unit.startswith("亿美元") or unit.startswith("亿美金"):
        return val * 7.2
    if unit.startswith("亿") or unit == "e":
        return val
    if unit.startswith("万美"):
        return val * 7.2 / 10000.0
    if unit.startswith("万"):
        return val / 10000.0
    if unit == "千万":
        return val * 0.1
    if unit == "百万":
        return val * 0.01
    return 0.0


def parse_post_hard_features(df_valid: pd.DataFrame) -> pd.DataFrame:
    """Extract event-level numeric density, tiers, giants, and fluff flags for valid ZSXQ posts."""
    n = len(df_valid)
    texts = df_valid["full_clean_text"].fillna("").astype(str).tolist()
    is_ph_col = df_valid["is_price_hike"].to_numpy(bool)
    is_oc_col = df_valid["is_order_cat"].to_numpy(bool)

    ord_amt = np.zeros(n, dtype=np.float32)
    ord_tier = np.zeros(n, dtype=np.int8)
    hike_pct = np.zeros(n, dtype=np.float32)
    hike_unit = np.zeros(n, dtype=bool)
    hike_tier = np.zeros(n, dtype=np.int8)
    earn_flag = np.zeros(n, dtype=bool)
    earn_yoy = np.full(n, np.nan, dtype=np.float32)
    earn_beat = np.zeros(n, dtype=bool)
    earn_miss = np.zeros(n, dtype=bool)
    earn_tier = np.zeros(n, dtype=np.int8)
    cap_flag = np.zeros(n, dtype=bool)
    cap_pct = np.full(n, np.nan, dtype=np.float32)
    lead_flag = np.zeros(n, dtype=bool)
    giant_mask = np.zeros(n, dtype=np.uint16)
    giant_cnt = np.zeros(n, dtype=np.int8)
    has_overseas_g = np.zeros(n, dtype=bool)
    overseas_map = np.zeros(n, dtype=bool)
    time_anc = np.zeros(n, dtype=bool)
    vague_w = np.zeros(n, dtype=bool)
    hard_num = np.zeros(n, dtype=bool)
    hard_fact = np.zeros(n, dtype=bool)
    vague_only = np.zeros(n, dtype=bool)
    hard_score = np.zeros(n, dtype=np.float32)
    rx_contract = re.compile(r"(?:中标|中选|签约|签署|签订|新签|在手订单|订单金额|合同金额|合同总额|定点)")
    is_contract = np.zeros(n, dtype=bool)
    rx_oa = re.compile(
        r"(?<![投融])(?:中标|中选|签约|签署|签订|新签|在手订单|订单|合同金额|合同总额|定点|采购|扩产投资|项目投资|拟投资|计划投资|总投资|投资额|募资)"
        r"[^\n。；;]{0,24}?(?:人民币|美元|USD|约合|约|超|达|超过|合计|总计|不超过|不低于)?\s*"
        r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?:[-~至到]\s*\d+(?:\.\d+)?)?\s*"
        r"(亿(?:美元|美金|元|港币|欧元)?|万亿韩元|万(?:美元|美金|元)|千万|百万|e(?![a-zA-Z]))"
    )
    neg_verbs = ("下滑", "下降", "减少", "预减")
    for i, t in enumerate(texts):
        if not t:
            continue
        oa = 0.0
        for m in rx_oa.finditer(t):
            if RX_ORDER_BAD_CTX.search(t[max(0, m.start() - 10):m.start() + 4]):
                continue
            v_yi = _to_yi(m.group(1), m.group(2))
            if 0.001 <= v_yi <= 5000.0 and v_yi > oa:
                oa = v_yi
        if oa > 0.0:
            ord_amt[i] = oa
            ord_tier[i] = 4 if oa >= 20.0 else (3 if oa >= 5.0 else (2 if oa >= 1.0 else 1))
            is_contract[i] = bool(rx_contract.search(t))

        hp = 0.0
        for m in RX_HIKE_PCT.finditer(t):
            v_p = float(m.group(1))
            if 0.5 <= v_p <= 300.0 and v_p > hp:
                hp = v_p
        hu = bool(RX_UNIT_PRICE.search(t)) and (is_ph_col[i] or ("价" in t))
        hike_pct[i] = hp
        hike_unit[i] = hu
        if hp >= 30.0:
            hike_tier[i] = 4
        elif hp >= 10.0:
            hike_tier[i] = 3
        elif hp > 0.0 or hu:
            hike_tier[i] = 2
        elif is_ph_col[i]:
            hike_tier[i] = 1

        ef = bool(RX_EARN_KW.search(t))
        eb = bool(RX_BEAT.search(t))
        em = bool(RX_MISS.search(t))
        earn_flag[i] = ef
        earn_beat[i] = eb
        earn_miss[i] = em
        ey_best = np.nan
        if ef or eb or em:
            for m in RX_EARN_YOY.finditer(t):
                raw_s = re.sub(r"\s+", "", m.group(2))
                val = float(raw_s)
                if m.group(1) in neg_verbs and val > 0:
                    val = -val
                val = max(-100.0, min(1000.0, val))
                if np.isnan(ey_best) or abs(val) > abs(ey_best):
                    ey_best = val
        earn_yoy[i] = ey_best
        has_ey = bool(np.isfinite(ey_best))
        if em or (has_ey and ey_best <= -10.0):
            earn_tier[i] = -1
        elif has_ey and ey_best >= 100.0:
            earn_tier[i] = 3
        elif has_ey and ey_best >= 30.0:
            earn_tier[i] = 2
        elif has_ey and ey_best >= 0.0:
            earn_tier[i] = 1

        cf = bool(RX_CAP_UTIL.search(t))
        lf = bool(RX_LEADTIME.search(t))
        cap_flag[i] = cf
        lead_flag[i] = lf
        has_cp = False
        if cf:
            mc = RX_CAP_PCT.search(t)
            if mc:
                cp = float(mc.group(1))
                if 10.0 <= cp <= 105.0:
                    cap_pct[i] = cp
                    has_cp = True

        gm, gc_v, og = 0, 0, False
        for bi, (_, grx, is_os) in enumerate(GIANT_SPECS):
            if grx.search(t):
                gm |= (1 << bi)
                gc_v += 1
                if is_os:
                    og = True
        giant_mask[i] = gm
        giant_cnt[i] = gc_v
        has_overseas_g[i] = og
        overseas_map[i] = og or bool(RX_OVERSEAS_MAP.search(t))

        ta = bool(RX_TIME_ANCHOR.search(t))
        vw = bool(RX_VAGUE.search(t))
        hn = (oa > 0.0) or (hp > 0.0) or hu or has_ey or has_cp
        hf = hn or (gc_v >= 1 and (is_oc_col[i] or is_ph_col[i] or ef or cf or lf))
        vo = vw and (not hn) and (gc_v == 0) and (not ta)
        time_anc[i] = ta
        vague_w[i] = vw
        hard_num[i] = hn
        hard_fact[i] = hf
        vague_only[i] = vo

        sc = 0.0
        sc += min(3.0, float(ord_tier[i]) * 0.75)
        sc += 2.2 if hp >= 30.0 else (1.5 if hp >= 10.0 else (1.0 if (hp > 0.0 or hu) else 0.0))
        if earn_tier[i] >= 2:
            sc += 1.5 if earn_tier[i] == 2 else 2.2
        elif earn_tier[i] == 1:
            sc += 0.6
        if eb:
            sc += 0.8
        if cf or lf:
            sc += 0.8 + (0.4 if has_cp else 0.0)
        sc += min(2.0, gc_v * 0.9)
        if ta:
            sc += 0.4
        if vw and not hn:
            sc -= 1.0
        hard_score[i] = max(0.0, min(10.0, sc))

    return pd.DataFrame({
        "order_amt_yi": ord_amt, "order_tier": ord_tier, "is_contract_order": is_contract,
        "hike_pct": hike_pct, "hike_unit_flag": hike_unit, "hike_tier": hike_tier,
        "earn_post_flag": earn_flag, "earn_yoy_pct": earn_yoy, "earn_beat_flag": earn_beat,
        "earn_miss_flag": earn_miss, "earn_tier": earn_tier,
        "cap_util_flag": cap_flag, "cap_util_pct": cap_pct, "lead_time_flag": lead_flag,
        "giant_mask": giant_mask, "giant_count": giant_cnt,
        "has_overseas_giant": has_overseas_g, "is_overseas_map": overseas_map,
        "has_time_anchor": time_anc, "has_vague_word": vague_w,
        "has_hard_num": hard_num, "is_hard_fact": hard_fact,
        "is_vague_only": vague_only, "hard_score": hard_score,
    })
def map_posts_to_themes(
    df_valid: pd.DataFrame,
    cal: list[str],
    codes: list[str],
    sw2_list: list[str],
    sub_ids: list[str],
    cutoff: str,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]], list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Map each valid ZSXQ post strictly causally to (ti_eod, ti_pre, sw2_idxs, sub_idxs, stock_js)."""
    d2i = {d: i for i, d in enumerate(cal)}
    c2j = {c: j for j, c in enumerate(codes)}
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    sub_to_idx = {tid: i for i, tid in enumerate(sub_ids)}
    stock_sw2, sub_mask = s2._build_pit_membership(cal, codes, sw2_list, cutoff)

    lib, ac_obj, pat_meta = sc_mod.build_ac_matcher(True, cutoff, set(), sw2_list, include_stock_names=False)
    out_buf = (ctypes.c_int32 * 512)()
    gold_sub_i = sub_to_idx["SUB_GOLD_PRECIOUS"]
    gold_sw2_i = sw2_to_idx["贵金属"]

    n = len(df_valid)
    ti_eod = np.full(n, -1, dtype=np.int32)
    ti_pre = np.full(n, -1, dtype=np.int32)
    sw2_out: list[tuple[int, ...]] = [()] * n
    sub_out: list[tuple[int, ...]] = [()] * n
    st_out: list[tuple[int, ...]] = [()] * n

    eod_col = df_valid["eod_trade_date"].astype(str).tolist()
    pre_col = df_valid["preopen_trade_date"].fillna("").astype(str).tolist()
    txt_col = df_valid["stripped_text"].fillna("").astype(str).tolist()
    tks_col = df_valid["pit_listed_tickers"].fillna("").astype(str).tolist()

    for idx in range(n):
        ti_e = d2i.get(eod_col[idx], -1)
        if ti_e < 0:
            continue
        ti_eod[idx] = ti_e
        p_s = pre_col[idx]
        if p_s:
            ti_pre[idx] = d2i.get(p_s, -1)

        txt = txt_col[idx]
        b = txt.encode("utf-8", errors="ignore")
        n_hits = lib.ac_scan_unique(ac_obj, b, len(b), out_buf, 512)
        sw_set: set[int] = set()
        sb_set: set[int] = set()
        for k_i in range(n_hits):
            s_ids, w_ids, _ = pat_meta[out_buf[k_i]]
            if s_ids:
                sb_set.update(s_ids)
            if w_ids:
                sw_set.update(w_ids)
        if "黄金" in txt and sc_mod.RE_GOLD.search(txt):
            sb_set.add(gold_sub_i)
            sw_set.add(gold_sw2_i)

        tks_s = tks_col[idx]
        j_list = [c2j[c] for c in tks_s.split(",") if c in c2j] if tks_s else []
        for j in j_list:
            w_i = int(stock_sw2[ti_e, j])
            if w_i >= 0:
                sw_set.add(w_i)
            sm = int(sub_mask[ti_e, j])
            while sm:
                lsb = sm & -sm
                sb_set.add(lsb.bit_length() - 1)
                sm ^= lsb

        sw2_out[idx] = tuple(sorted(sw_set))
        sub_out[idx] = tuple(sorted(sb_set))
        st_out[idx] = tuple(j_list)

    lib.ac_free(ac_obj)
    return ti_eod, ti_pre, sw2_out, sub_out, st_out
def build_theme_return_panels(
    hub: dict,
    sw2_list: list[str],
    sub_ids: list[str],
    cutoff: str = "2026-12-03",
) -> dict:
    """Build buyable equal-weight theme excess return panels vs CSI300 (net 30bps) and daily c2c/gap."""
    cal = hub["cal"]
    T, N = hub["T"], hub["N"]
    stock_sw2, sub_mask = s2._build_pit_membership(cal, hub["codes"], sw2_list, cutoff)
    buy, ht = hub["buyable"], hub["ht"]
    ao, ac, ret_d = hub["ao"], hub["ac"], hub["ret_d"]
    c3_o, c3_c = hub["c3_o"], hub["c3_c"]
    cost = 0.0030

    ac_ff = pd.DataFrame(ac).ffill().to_numpy(np.float32)
    pac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
    c3_prev = np.r_[np.nan, c3_c[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        csi_c2c = c3_c / c3_prev - 1.0
        csi_gap = c3_o / c3_prev - 1.0
        stk_gap_ex = np.where(ht & (pac > 0) & np.isfinite(ao), (ao / pac - 1.0) - csi_gap[:, None], np.nan).astype(np.float32)
        stk_c2c_ex = np.where(ht & (~hub["is_st"]) & np.isfinite(ret_d), ret_d - csi_c2c[:, None], np.nan).astype(np.float32)
        stk_o2c_ex = np.where(ht & (~hub["is_st"]) & np.isfinite(ao) & (ao > 0) & np.isfinite(ac) & (ac > 0),
                              (ac / ao - 1.0) - (c3_c / c3_o - 1.0)[:, None], np.nan).astype(np.float32)

    horizons = (0, 1, 2, 4, 5, 9, 10, 19, 20)
    stk_from_open: dict[int, np.ndarray] = {}
    for h in horizons:
        mat = np.full((T, N), np.nan, dtype=np.float32)
        for t in range(T - h):
            xt = t + h
            if not (np.isfinite(c3_o[t]) and np.isfinite(c3_c[xt])):
                continue
            ok = buy[t] & np.isfinite(ao[t]) & (ao[t] > 0) & np.isfinite(ac[xt]) & (ac[xt] > 0)
            if ok.any():
                mat[t, ok] = ((ac[xt, ok] / ao[t, ok] - 1.0 - cost) - (c3_c[xt] / c3_o[t] - 1.0)).astype(np.float32)
        stk_from_open[h] = mat

    K_sw2, K_sub = len(sw2_list), len(sub_ids)
    K_all = K_sw2 + K_sub
    keys = [("SW2", s) for s in sw2_list] + [("SUB_THEME", s) for s in sub_ids]
    k2i = {k: idx for idx, k in enumerate(keys)}

    th_gap = np.full((T, K_all), np.nan, dtype=np.float32)
    th_c2c = np.full((T, K_all), np.nan, dtype=np.float32)
    th_o2c_raw = np.full((T, K_all), np.nan, dtype=np.float32)
    th_open_h = {h: np.full((T, K_all), np.nan, dtype=np.float32) for h in horizons}

    for idx in range(K_all):
        mem = (stock_sw2 == idx) if idx < K_sw2 else ((sub_mask & np.uint64(1 << (idx - K_sw2))) != 0)
        for src, dst in ((stk_gap_ex, th_gap), (stk_c2c_ex, th_c2c), (stk_o2c_ex, th_o2c_raw)):
            m_ok = mem & np.isfinite(src)
            cnt = m_ok.sum(axis=1)
            dst[:, idx] = np.where(cnt >= 3, np.where(m_ok, src, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
        for h in horizons:
            m_ok = mem & np.isfinite(stk_from_open[h])
            cnt = m_ok.sum(axis=1)
            th_open_h[h][:, idx] = np.where(
                cnt >= 3, np.where(m_ok, stk_from_open[h], 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan
            )

    return {
        "keys": keys, "k2i": k2i, "K_sw2": K_sw2, "K_sub": K_sub, "K_all": K_all,
        "th_gap": th_gap, "th_c2c": th_c2c, "th_o2c_raw": th_o2c_raw, "th_open_h": th_open_h,
        "stk_open_h": stk_from_open, "stk_c2c_ex": stk_c2c_ex, "stk_gap_ex": stk_gap_ex, "stk_o2c_ex": stk_o2c_ex,
    }
