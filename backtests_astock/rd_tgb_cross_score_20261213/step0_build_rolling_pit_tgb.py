#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_rolling_pit_tgb.py — Strictly causal day-by-day rolling PIT TGB cross-score & theme table builder."""
from __future__ import annotations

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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/rd_tgb_cross_score_20261213"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SIM / "scripts"))
sys.path.insert(0, str(SIM / "backtests_astock/taoguba_kol_v1_accuracy_audit_20261210"))
sys.path.insert(0, str(SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"))

import run_tgb_v1_4track_audit as aud  # noqa: E402
from tgb_kol_scorecard_lib import agg_bear_ext, agg_bull_ext, agg_regime_ext, classify_bear, classify_bull, classify_regime  # noqa: E402
from _pit_tags import load_sw_pit_intervals  # noqa: E402

SV_PQ = SIM / "data/tgb_kol_structured_views.parquet"
MV_PQ = SIM / "data/tgb_kol_market_theme_views.parquet"
ROSTER_JSON = SIM / "data/tgb_kol_roster.json"
KPL_JSONL = SIM / "data/kpl_plates_5y_2021_2026_complete.jsonl"

THEME_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("机器人", ("机器人", "人形", "减速器", "丝杠", "机器狗", "具身", "物理AI")),
    ("商业航天", ("商业航天", "航天", "卫星", "火箭", "低空", "飞行汽车")),
    ("AI应用与DeepSeek", ("DeepSeek", "Deepseek", "DS", "AI应用", "AI视频", "AI智能体", "智能体", "AI营销", "AI眼镜", "端侧AI", "Kimi", "人工智能", "国产AI", "大模型")),
    ("华为与国产算力", ("华为", "昇腾", "鸿蒙", "国产算力", "国产替代", "算力", "液冷", "数据中心", "AI硬件", "东数西算")),
    ("半导体芯片", ("芯片", "半导体", "存储", "光刻", "先进封装", "玻璃基板", "HBM", "MCU")),
    ("通信光模块PCB", ("PCB", "光通信", "光模块", "CPO", "通信", "铜缆", "5G", "6G")),
    ("大消费与旅游农业", ("消费", "旅游", "白酒", "酿酒", "食品", "饮料", "乳业", "农业", "零售", "冰雪", "免税", "酒店", "餐饮", "商超", "猪肉", "养殖")),
    ("医药创新药", ("医药", "创新药", "中药", "医疗", "减肥药", "CRO", "生物")),
    ("光伏与储能电池", ("光伏", "锂电", "固态电池", "电池", "储能", "新能源", "风电", "钠电")),
    ("电力与电网", ("电力", "电网", "热电", "核电", "可控核聚变", "特高压", "绿色电力")),
    ("化工", ("化工", "化纤", "农药", "磷化工", "氟化工", "染料", "TMA", "化学")),
    ("军工", ("军工", "国防", "无人机", "船舶", "航空装备")),
    ("量子科技与网安", ("量子", "网安", "信创", "网络安全", "数据安全")),
    ("有色与贵金属", ("黄金", "贵金属", "有色", "稀土", "铜", "铝", "小金属", "锂矿")),
    ("煤炭石油", ("石油", "油气", "煤炭", "天然气", "能源")),
    ("传媒游戏", ("传媒", "游戏", "短剧", "影视", "文化", "IP")),
    ("汽车与智驾", ("汽车", "智驾", "无人驾驶", "特斯拉", "汽配", "新能源车")),
    ("脑机接口", ("脑机",)),
    ("海峡两岸", ("海峡", "福建", "两岸")),
    ("老龙与抱团", ("抱团", "羊字辈", "老龙", "玄学", "并购重组")),
    ("数字货币与金融", ("数字货币", "稳定币", "金融", "券商", "互联金融", "多元金融")),
]

SW1_TO_CANON = {
    "食品饮料": "大消费与旅游农业", "商贸零售": "大消费与旅游农业", "社会服务": "大消费与旅游农业",
    "农林牧渔": "大消费与旅游农业", "美容护理": "大消费与旅游农业", "纺织服饰": "大消费与旅游农业",
    "医药生物": "医药创新药", "电力设备": "光伏与储能电池", "公用事业": "电力与电网",
    "基础化工": "化工", "国防军工": "军工", "有色金属": "有色与贵金属",
    "煤炭": "煤炭石油", "石油石化": "煤炭石油", "传媒": "传媒游戏",
    "汽车": "汽车与智驾", "通信": "通信光模块PCB", "电子": "半导体芯片",
    "计算机": "AI应用与DeepSeek", "机械设备": "机器人", "非银金融": "数字货币与金融",
}


def canon_theme_v2(raw_name: str) -> str:
    s = str(raw_name or "").strip()
    if not s:
        return "其他"
    for cname, kws in THEME_RULES:
        if any(w in s for w in kws):
            return cname
    return "其他"


def load_kpl_stock_themes_pit() -> dict[str, list[tuple[str, set[str]]]]:
    """Load strictly PIT daily KPL limit-up themes per code6 from 5Y JSONL."""
    by_code: dict[str, list[tuple[str, set[str]]]] = {}
    if not KPL_JSONL.exists():
        return by_code
    with KPL_JSONL.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            dt_s = str(obj.get("date", ""))[:10]
            if dt_s < "2024-11-01":
                continue
            day_map: dict[str, set[str]] = {}
            for pl in obj.get("plates") or []:
                pname = str(pl.get("plate") or "")
                cp = canon_theme_v2(pname)
                for st in pl.get("stocks") or []:
                    if not st:
                        continue
                    c6 = str(st[0]).zfill(6)
                    s_set = day_map.setdefault(c6, set())
                    if cp != "其他":
                        s_set.add(cp)
                    for piece in st[2:4]:
                        for tok in str(piece or "").replace("(", "+").replace(")", "+").split("+"):
                            ct = canon_theme_v2(tok)
                            if ct != "其他":
                                s_set.add(ct)
            for c6, ths in day_map.items():
                if ths:
                    by_code.setdefault(c6, []).append((dt_s, ths))
    for c6 in by_code:
        by_code[c6].sort(key=lambda x: x[0])
    return by_code


def resolve_stock_themes_pit(
    c6: str, sig_date: str, kpl_map: dict[str, list[tuple[str, set[str]]]], sw_map: dict[str, list[tuple[str, str, str, str]]]
) -> set[str]:
    """Return canonical themes known strictly <= sig_date (trailing 45d KPL + PIT SW1 fallback)."""
    out: set[str] = set()
    min_kpl = (pd.Timestamp(sig_date) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    for dt_s, ths in kpl_map.get(c6, ()):
        if min_kpl <= dt_s <= sig_date:
            out.update(ths)
    if not out:
        for sd, ed, sw1, _sw2 in sw_map.get(c6, ()):
            if sd <= sig_date <= ed:
                ct = SW1_TO_CANON.get(sw1)
                if ct:
                    out.add(ct)
                break
    return out


def resolve_pit_views_strict(sv: pd.DataFrame) -> pd.DataFrame:
    d = sv.copy()
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["target_buy_date"] = d["target_buy_date"].astype(str).str[:10]
    d["pub_dt"] = d["pub_dt"].astype(str).str.strip()
    cutoff = d["target_buy_date"] + " 09:25:00"
    m = (
        d["tradable_at_open"].fillna(False).astype(bool)
        & (~d["is_hindsight_recap"].fillna(True).astype(bool))
        & d["code6"].str.match(r"^(00|60|30|68)\d{4}$")
        & (d["pub_dt"] <= cutoff)
    )
    d = d[m].sort_values(["kol", "target_buy_date", "code6", "pub_dt"], kind="mergesort")
    d = d.drop_duplicates(["kol", "target_buy_date", "code6"], keep="last").reset_index(drop=True)
    return d


def eval_outcomes_causal(df: pd.DataFrame, px_by_c: dict, c300_px: dict[str, float]) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        c6, bd = r.code6, r.target_buy_date
        dc = px_by_c.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        k = dc["d2i"][bd]
        n = len(dc["dates"])
        if k < 1 or dc["amt"][k] <= 0 or dc["open"][k] <= 0 or dc["close"][k] <= 0:
            continue
        op_ret = float(dc["open_ret"][k])
        zt_lim = 0.195 if dc["is_20"] else 0.096
        dt_lim = -0.195 if dc["is_20"] else -0.096
        unbuyable_zt = bool(dc["is_yizi"][k] and dc["is_zt"][k]) or (op_ret >= zt_lim)
        unbuyable_dt = bool(dc["is_yizi"][k] and dc["is_dt"][k]) or (op_ret <= dt_lim)
        ao_k = dc["ac"][k] * (dc["open"][k] / dc["close"][k])
        d0_ret = float(dc["ret"][k]) * 100.0
        d1_hold = (dc["ac"][k + 1] / dc["ac"][k - 1] - 1.0) * 100.0 if k + 1 < n else np.nan
        r_t1, ex300_t1, t1_exit_date = np.nan, np.nan, ""
        if k + 1 < n and ao_k > 0:
            ex_i = k + 1
            while ex_i < n - 1 and bool(dc["is_yizi"][ex_i] and dc["is_dt"][ex_i]):
                ex_i += 1
            t1_exit_date = dc["dates"][ex_i]
            r_t1 = ((dc["ac"][ex_i] / ao_k) * (1.0 - aud.FEE_RT) - 1.0) * 100.0
            d_prev = dc["dates"][k - 1]
            if d_prev in c300_px and t1_exit_date in c300_px and c300_px[d_prev] > 0:
                ex300_t1 = r_t1 - (c300_px[t1_exit_date] / c300_px[d_prev] - 1.0) * 100.0
        tc, tp = str(r.trigger_condition), str(r.trigger_polarity)
        if tc == "strong_to_strong" or tp == "open_up_strong":
            cond_met = (op_ret >= 0.020) and (not unbuyable_zt)
        elif tc == "weak_to_strong" or tp == "open_flat_red":
            cond_met = (op_ret >= 0.0) and (not unbuyable_zt)
        elif tc == "dip_support" or tp == "open_deep_dip":
            cond_met = (op_ret <= 0.0) and (not unbuyable_dt)
        else:
            cond_met = not unbuyable_zt
        rows.append({
            "kol": r.kol, "buy_date": bd, "sig_date": dc["dates"][k - 1], "t1_exit_date": t1_exit_date,
            "pub_dt": r.pub_dt, "code6": c6, "stock_name": r.stock_name, "stance": r.stance,
            "conviction": str(getattr(r, "conviction", "") or ""), "delta_type": str(getattr(r, "delta_type", "") or ""),
            "op_ret%": round(op_ret * 100.0, 2), "buyable": (not unbuyable_zt), "cond_met": bool(cond_met),
            "d0_ret%": round(d0_ret, 2), "d1_hold%": round(d1_hold, 2) if pd.notna(d1_hold) else np.nan,
            "r_t1%": round(r_t1, 2) if pd.notna(r_t1) else np.nan,
            "ex300_t1%": round(ex300_t1, 2) if pd.notna(ex300_t1) else np.nan,
        })
    return pd.DataFrame(rows)


def _shrink_w(dew: float | None, n: int, scale: float, prior_n: float = 8.0) -> float:
    if dew is None or n < 5:
        return 0.0
    return round(float(np.clip(dew / scale, -1.5, 1.5) * (n / (n + prior_n))), 4)


def build_rolling_tables(
    out_df: pd.DataFrame, m_pit: pd.DataFrame, dm: pd.DataFrame,
    kpl_map: dict[str, list[tuple[str, set[str]]]], sw_map: dict[str, list[tuple[str, str, str, str]]],
    cutoff_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    od = out_df[out_df["buy_date"] <= cutoff_date].copy() if cutoff_date else out_df.copy()
    mp = m_pit[m_pit["buy_date"] <= cutoff_date].copy() if cutoff_date else m_pit.copy()
    dm_dts = sorted(d for d in dm.index.astype(str).tolist() if (not cutoff_date) or d <= cutoff_date)
    prev_dt_map = {dm_dts[i]: dm_dts[i - 1] for i in range(1, len(dm_dts))}

    pos_all = od[(od["stance"] == "bullish_buy") | ((od["stance"] == "conditional_watch") & od["cond_met"])].copy()
    pos_settled = pos_all[(pos_all["t1_exit_date"] != "") & pos_all["buyable"] & pos_all["r_t1%"].notna()].copy()
    bear_all = od[od["stance"].isin(["bearish_avoid", "sold_exit"]) & od["d0_ret%"].notna()].copy()

    pos_by_k = {k: g for k, g in pos_settled.groupby("kol", sort=False)}
    bear_by_k = {k: g for k, g in bear_all.groupby("kol", sort=False)}
    reg_by_k = {k: g for k, g in mp.groupby("kol", sort=False)}
    od_by_d = {d: g for d, g in od.groupby("buy_date", sort=False)}
    mp_by_d = {d: g for d, g in mp.groupby("buy_date", sort=False)}
    eval_dates = sorted(set(od_by_d.keys()) | set(mp_by_d.keys()))

    kol_rows, theme_rows, stock_rows = [], [], []
    for t in eval_dates:
        prev_d = prev_dt_map.get(t)
        if not prev_d:
            continue
        rec30_cut = (pd.Timestamp(prev_d) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        active_k = set()
        if t in od_by_d:
            active_k.update(od_by_d[t]["kol"].unique())
        if t in mp_by_d:
            active_k.update(mp_by_d[t]["kol"].unique())

        grades_t: dict[str, dict[str, Any]] = {}
        for k in sorted(active_k):
            pk = pos_by_k.get(k)
            pk_h = pk[pk["t1_exit_date"] < t] if pk is not None else pos_settled.iloc[0:0]
            bk = bear_by_k.get(k)
            bk_h = bk[bk["buy_date"] < t] if bk is not None else bear_all.iloc[0:0]
            rk = reg_by_k.get(k)
            rk_h = rk[rk["buy_date"] < t] if rk is not None else mp.iloc[0:0]

            b_rec, b_all = agg_bull_ext(pk_h[pk_h["buy_date"] >= rec30_cut]), agg_bull_ext(pk_h)
            a_rec, a_all = agg_bear_ext(bk_h[bk_h["buy_date"] >= rec30_cut]), agg_bear_ext(bk_h)
            r_rec, r_all = agg_regime_ext(rk_h[rk_h["buy_date"] >= rec30_cut]), agg_regime_ext(rk_h)
            bc, ac, rc = classify_bull(b_rec, b_all), classify_bear(a_rec, a_all), classify_regime(r_rec, r_all)

            bw = _shrink_w(b_rec["dew_t1_pct"], b_rec["n"], 2.0) if b_rec["n"] >= 5 else _shrink_w(b_all["dew_t1_pct"], b_all["n"], 2.0)
            aw = _shrink_w(-(a_rec["dew_d0_pct"]) if a_rec["dew_d0_pct"] is not None else None, a_rec["n"], 2.0) if a_rec["n"] >= 5 else _shrink_w(-(a_all["dew_d0_pct"]) if a_all["dew_d0_pct"] is not None else None, a_all["n"], 2.0)
            rw = _shrink_w(r_rec["sp_pp"], r_rec["dir_days"], 15.0) if (r_rec["dir_days"] >= 5 and r_rec["sp_pp"] is not None) else _shrink_w(r_all["sp_pp"], r_all["dir_days"], 15.0)
            grades_t[k] = {"bg": bc["grade"], "ag": ac["grade"], "rg": rc["grade"], "bw": bw, "aw": aw, "rw": rw}
            kol_rows.append({
                "buy_date": t, "kol": k, "bull_g": bc["grade"], "bear_g": ac["grade"], "reg_g": rc["grade"],
                "bull_rel_w": bw, "bear_rel_w": aw, "reg_rel_w": rw,
                "bull_rec_n": b_rec["n"], "bear_rec_n": a_rec["n"], "reg_rec_d": r_rec["dir_days"],
            })

        # Market regime consensus + theme scores for day t
        mkt_strict_reg, mkt_rel_reg, mkt_att, mkt_dfn = 0, 0.0, 0, 0
        th_agg: dict[str, dict[str, Any]] = {}
        if t in mp_by_d:
            for r in mp_by_d[t].itertuples(index=False):
                gk = grades_t[r.kol]
                rg, rw = gk["rg"], gk["rw"]
                rcall = str(r.regime_call or "")
                if rcall == "repair_attack":
                    mkt_att += 1
                    mkt_strict_reg += (3 if rg == "A" else (2 if rg == "B" else 0))
                    mkt_rel_reg += max(0.0, rw)
                elif rcall in ("diverge_fade", "ice_defense"):
                    mkt_dfn += 1
                    mkt_strict_reg -= (3 if rg == "A" else (2 if rg == "B" else 0))
                    mkt_rel_reg -= max(0.0, rw)
                raw_j = getattr(r, "theme_views_json", "") or ""
                if len(raw_j) > 2:
                    try:
                        arr = json.loads(raw_j)
                    except Exception:
                        arr = []
                    seen_th: dict[str, tuple[int, float, str]] = {}
                    for tv in arr:
                        cn = canon_theme_v2(tv.get("theme_name", ""))
                        if cn == "其他":
                            continue
                        st = str(tv.get("theme_stance") or "")
                        pts = (3 if st == "attack_mainline" else (1 if st == "defense_transition" else (-3 if st == "accel_fade" else 0))) if rg == "A" else (
                              (2 if st == "attack_mainline" else (1 if st == "defense_transition" else (-2 if st == "accel_fade" else 0))) if rg == "B" else 0)
                        w_dir = 1.0 if st == "attack_mainline" else (0.3 if st == "defense_transition" else (-1.0 if st == "accel_fade" else 0.0))
                        rpts = max(0.0, rw) * w_dir
                        prev_v = seen_th.get(cn)
                        if (not prev_v) or abs(pts) > abs(prev_v[0]):
                            seen_th[cn] = (pts, rpts, st)
                    for cn, (pts, rpts, st) in seen_th.items():
                        rec = th_agg.setdefault(cn, {"s_net": 0, "s_pos_strong": 0, "s_pos": 0, "s_neg": 0, "r_net": 0.0, "raw_att": 0, "raw_dfn": 0, "raw_fade": 0, "n_kol": 0})
                        rec["n_kol"] += 1
                        rec["s_net"] += pts
                        rec["r_net"] += rpts
                        if pts >= 2:
                            rec["s_pos_strong"] += 1
                        if pts > 0:
                            rec["s_pos"] += 1
                        elif pts < 0:
                            rec["s_neg"] += 1
                        if st == "attack_mainline":
                            rec["raw_att"] += 1
                        elif st == "defense_transition":
                            rec["raw_dfn"] += 1
                        elif st == "accel_fade":
                            rec["raw_fade"] += 1

        th_day_lookup: dict[str, dict[str, Any]] = {}
        for cn, rec in th_agg.items():
            if not rec["s_pos"] and not rec["s_neg"]:
                tg = "低置信参考"
            elif (rec["s_net"] >= 5 and rec["s_pos_strong"] >= 2) or (rec["s_net"] >= 4 and rec["s_pos"] >= 2 and not rec["s_neg"]):
                tg = "主攻"
            elif rec["s_net"] <= -4 or (rec["s_net"] <= -2 and not rec["s_pos"]):
                tg = "退潮避坑"
            elif rec["s_pos"] and rec["s_neg"]:
                tg = "分歧"
            else:
                tg = "轮动观察"
            item = {
                "buy_date": t, "canon_theme": cn, "th_strict_grade": tg, "th_strict_net": rec["s_net"],
                "th_rel_net": round(rec["r_net"], 3), "th_raw_n_kol": rec["n_kol"],
                "th_raw_att": rec["raw_att"], "th_raw_dfn": rec["raw_dfn"], "th_raw_fade": rec["raw_fade"],
                "th_raw_net": rec["raw_att"] - rec["raw_fade"],
            }
            theme_rows.append(item)
            th_day_lookup[cn] = item

        if t not in od_by_d:
            continue
        for c6, g in od_by_d[t].groupby("code6", sort=False):
            s_bull, s_avoid, n_ba, n_bb, n_aa, n_ab, n_bd, n_ad = 0, 0, 0, 0, 0, 0, 0, 0
            rel_bull, rel_avoid = 0.0, 0.0
            raw_tot, raw_bull, raw_bbuy, raw_bcm, raw_bear, raw_anc, raw_hconv, raw_new = 0, 0, 0, 0, 0, 0, 0, 0
            for r in g.itertuples(index=False):
                raw_tot += 1
                gk = grades_t[r.kol]
                st = r.stance
                if st in ("bullish_buy", "conditional_watch"):
                    raw_bull += 1
                    if st == "bullish_buy":
                        raw_bbuy += 1
                    if st == "bullish_buy" or r.cond_met:
                        raw_bcm += 1
                    if r.conviction == "high":
                        raw_hconv += 1
                    if r.delta_type == "new_entry":
                        raw_new += 1
                    bg = gk["bg"]
                    if bg == "A":
                        n_ba += 1
                        s_bull += (3 if st == "bullish_buy" else 2)
                    elif bg == "B":
                        n_bb += 1
                        s_bull += (2 if st == "bullish_buy" else 1)
                    elif bg == "D":
                        n_bd += 1
                    rel_bull += gk["bw"] * (1.2 if st == "bullish_buy" else 0.8)
                elif st in ("bearish_avoid", "sold_exit"):
                    raw_bear += 1
                    ag = gk["ag"]
                    if ag == "A":
                        n_aa += 1
                        s_avoid -= 3
                    elif ag == "B":
                        n_ab += 1
                        s_avoid -= 2
                    elif ag == "D":
                        n_ad += 1
                    rel_avoid -= max(0.0, gk["aw"])
                else:
                    raw_anc += 1

            s_net = s_bull + s_avoid
            if s_bull > 0 and s_avoid < 0:
                sgrade = "分歧"
            elif s_avoid < 0:
                sgrade = "避坑"
            elif s_net >= 3 and (n_ba + n_bb) >= 2:
                sgrade = "S"
            elif s_net >= 2:
                sgrade = "A"
            elif s_net == 1:
                sgrade = "B"
            else:
                sgrade = "低置信/锚定"

            ths = resolve_stock_themes_pit(c6, prev_d, kpl_map, sw_map)
            matched_th = [th_day_lookup[x] for x in ths if x in th_day_lookup]
            st_th_snet = max((x["th_strict_net"] for x in matched_th), default=0) if any(x["th_strict_net"] > 0 for x in matched_th) else min((x["th_strict_net"] for x in matched_th), default=0)
            st_th_rnet = sum(x["th_raw_net"] for x in matched_th)
            st_th_att = sum(x["th_raw_att"] for x in matched_th)
            st_th_fade = sum(x["th_raw_fade"] for x in matched_th)
            st_th_main = int(any(x["th_strict_grade"] == "主攻" for x in matched_th))
            st_th_bad = int(any(x["th_strict_grade"] == "退潮避坑" for x in matched_th))

            r0 = g.iloc[0]
            stock_rows.append({
                "buy_date": t, "sig_date": prev_d, "code6": c6, "stock_name": str(r0["stock_name"]),
                "strict_grade": sgrade, "strict_bull_pts": s_bull, "strict_avoid_pts": s_avoid, "strict_net_score": s_net,
                "strict_bull_a": n_ba, "strict_bull_b": n_bb, "strict_avoid_a": n_aa, "strict_avoid_b": n_ab,
                "strict_bull_d": n_bd, "strict_avoid_d": n_ad,
                "rel_bull_score": round(rel_bull, 4), "rel_avoid_score": round(rel_avoid, 4), "rel_net_score": round(rel_bull + rel_avoid, 4),
                "raw_n_kol_total": raw_tot, "raw_n_bull": raw_bull, "raw_n_bull_buy": raw_bbuy, "raw_n_bull_cm": raw_bcm,
                "raw_n_bear": raw_bear, "raw_n_anchor": raw_anc, "raw_net_bull": raw_bull - raw_bear,
                "raw_bull_ratio": round(raw_bull / max(1, raw_tot), 4), "raw_hconv_bull": raw_hconv, "raw_new_bull": raw_new,
                "mkt_strict_regime_net": mkt_strict_reg, "mkt_rel_regime_net": round(mkt_rel_reg, 4),
                "mkt_raw_att": mkt_att, "mkt_raw_dfn": mkt_dfn,
                "stock_th_strict_net": st_th_snet, "stock_th_main": st_th_main, "stock_th_fade_flag": st_th_bad,
                "stock_th_raw_net": st_th_rnet, "stock_th_raw_att": st_th_att, "stock_th_raw_fade": st_th_fade,
                "op_ret%": float(r0["op_ret%"]), "buyable": bool(r0["buyable"]),
                "d0_ret%": float(r0["d0_ret%"]), "d1_hold%": float(r0["d1_hold%"]) if pd.notna(r0["d1_hold%"]) else np.nan,
                "r_t1%": float(r0["r_t1%"]) if pd.notna(r0["r_t1%"]) else np.nan,
                "ex300_t1%": float(r0["ex300_t1%"]) if pd.notna(r0["ex300_t1%"]) else np.nan,
            })
    return pd.DataFrame(stock_rows), pd.DataFrame(theme_rows), pd.DataFrame(kol_rows)


def main() -> None:
    t0 = time.time()
    sv = pd.read_parquet(SV_PQ)
    mv = pd.read_parquet(MV_PQ)
    pit = resolve_pit_views_strict(sv)
    print(f"Strict PIT SV: {len(sv):,} -> {len(pit):,} ({pit['kol'].nunique()} KOLs, {pit['target_buy_date'].min()}..{pit['target_buy_date'].max()})", flush=True)
    min_dt = str(pit["target_buy_date"].min())
    px_by_c, dm, c300_px = aud.load_market_and_prices(min_dt, set(pit["code6"].unique()))
    out_df = eval_outcomes_causal(pit, px_by_c, c300_px)

    m_pit = mv[mv["tradable_at_open"].fillna(False).astype(bool)].copy()
    m_pit["buy_date"] = m_pit["target_buy_date"].astype(str).str[:10]
    m_pit["pub_dt"] = m_pit["pub_dt"].astype(str).str.strip()
    m_pit = m_pit[m_pit["pub_dt"] <= (m_pit["buy_date"] + " 09:25:00")]
    m_pit = m_pit.sort_values(["kol", "buy_date", "pub_dt"]).drop_duplicates(["kol", "buy_date"], keep="last")
    m_pit = m_pit.merge(dm.reset_index().rename(columns={"date": "buy_date"}), on="buy_date", how="inner")

    kpl_map = load_kpl_stock_themes_pit()
    sw_map = load_sw_pit_intervals()
    print(f"Loaded PIT KPL ({len(kpl_map)} codes) & SW ({len(sw_map)} codes); building rolling tables...", flush=True)

    st_df, th_df, kg_df = build_rolling_tables(out_df, m_pit, dm, kpl_map, sw_map)
    st_df.to_parquet(OUT / "rolling_pit_stock_scores.parquet", index=False)
    th_df.to_parquet(OUT / "rolling_pit_theme_scores.parquet", index=False)
    kg_df.to_parquet(OUT / "rolling_pit_kol_grades.parquet", index=False)
    out_df.to_parquet(OUT / "rolling_pit_view_outcomes.parquet", index=False)

    # Gate 0 Physical Truncation Zero-Drift Test at 2026-11-15
    cut = "2026-11-15"
    st_tr, th_tr, kg_tr = build_rolling_tables(out_df, m_pit, dm, kpl_map, sw_map, cutoff_date=cut)
    st_full_c = st_df[st_df["buy_date"] <= cut].reset_index(drop=True)
    kg_full_c = kg_df[kg_df["buy_date"] <= cut].reset_index(drop=True)
    th_full_c = th_df[th_df["buy_date"] <= cut].reset_index(drop=True)
    num_cols = ["strict_bull_pts", "strict_avoid_pts", "strict_net_score", "rel_bull_score", "rel_avoid_score", "raw_n_kol_total", "raw_n_bull", "raw_n_bear", "stock_th_strict_net"]
    max_st_diff = float((st_full_c[num_cols].to_numpy(float) - st_tr[num_cols].to_numpy(float)).__abs__().max())
    max_kg_diff = float((kg_full_c[["bull_rel_w", "bear_rel_w", "reg_rel_w"]].to_numpy(float) - kg_tr[["bull_rel_w", "bear_rel_w", "reg_rel_w"]].to_numpy(float)).__abs__().max())
    grade_mismatch = int((st_full_c["strict_grade"] != st_tr["strict_grade"]).sum() + (kg_full_c["bull_g"] != kg_tr["bull_g"]).sum() + (kg_full_c["bear_g"] != kg_tr["bear_g"]).sum())
    th_mismatch = int((th_full_c["th_strict_net"] != th_tr["th_strict_net"]).sum())

    summary = {
        "as_of_close_date": str(dm.index.max()),
        "stock_rows": len(st_df), "stock_dates": int(st_df["buy_date"].nunique()),
        "stock_min_date": str(st_df["buy_date"].min()), "stock_max_date": str(st_df["buy_date"].max()),
        "long_win_days_20251216": int(st_df[st_df["buy_date"] >= "2025-12-16"]["buy_date"].nunique()),
        "dense_win_days_20261019": int(st_df[st_df["buy_date"] >= "2026-10-19"]["buy_date"].nunique()),
        "theme_rows": len(th_df), "kol_grade_rows": len(kg_df),
        "truncation_cutoff": cut, "max_stock_num_diff": max_st_diff, "max_kol_w_diff": max_kg_diff,
        "grade_mismatch": grade_mismatch, "theme_mismatch": th_mismatch,
        "strict_grade_counts_long": st_df[st_df["buy_date"] >= "2025-12-16"]["strict_grade"].value_counts().to_dict(),
        "strict_grade_counts_dense": st_df[st_df["buy_date"] >= "2026-10-19"]["strict_grade"].value_counts().to_dict(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "gate0_pit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GATE0_SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    assert max_st_diff <= 1e-9 and max_kg_diff <= 1e-9 and grade_mismatch == 0 and th_mismatch == 0, "PIT TRUNCATION DRIFT!"


if __name__ == "__main__":
    main()
