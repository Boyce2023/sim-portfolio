#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s7b_kpl_trackers.py — Dual 8Y strict-PIT KPL trackers for 1to2, 2to3, 3to4, 4to5."""
from __future__ import annotations

import datetime
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _s7b_common import SIM, load_kpl_days

NON_THEME = {
    "其他", "公告", "ST板块", "三季报增长", "业绩增长", "半年报增长",
    "年报增长", "一季报增长", "中报增长", "次新股",
}
EVENT_BASKET_12 = {
    "并购重组", "股权转让", "资产注入", "国企改革", "央企改革",
    "地方国资改革", "业绩增长", "预盈预增", "摘帽", "回购",
    "增持", "次新股", "高送转", "参股新股",
}
BROAD_IND_12 = {
    "通信", "汽车零部件", "医药", "医疗器械", "化工", "机械",
    "房地产", "建筑", "环保", "电力", "纺织", "传媒", "家电",
    "食品", "农业", "交通运输", "有色", "煤炭", "钢铁",
}
MA_PAT = re.compile(r"(重组|收购|股权转让|实控人变更|控制权变更|资产注入|借壳|控股|整合|中标|重大合同)")
TECH_PAT_ORIG = re.compile(
    r"(AI|算力|机器人|芯片|半导体|光刻|低空|商业航天|卫星|太空|固态电池|量子|脑机|大模型|具身智能|"
    r"华为|鸿蒙|无人驾驶|智驾|游戏|影之刃|黑神话|CPO|光模块|液冷|HBM|数据要素|深海|核聚变)"
)
TECH_PAT_TIMELESS = re.compile(
    r"(芯片|半导体|光刻|集成电路|软件|信创|云计算|大数据|人工智能|AI|机器人|智能制造|自动化|"
    r"通信|5G|光通信|卫星|航天|军工|锂电|光伏|储能|风电|氢能|新材料|消费电子|智能驾驶|无人驾驶)"
)
EARN_PAT = re.compile(r"(业绩|预增|扭亏|季报|年报|半年报|分红)")
PIONEER_RE = re.compile(r"[\u4e00-\u9fa5A-Za-z0-9]{2,8}(?:技术|材料|产品|装备|芯片|器件|电池|系统|模块|平台|光模块|算法|模型|协议)")


def split_terms(s: str) -> set[str]:
    out = set()
    for part in re.split(r"[+、,，/；;]", s or ""):
        part = part.strip()
        if not part:
            continue
        out.add(part)
        for x in re.split(r"[()（）]", part):
            x = x.strip()
            if x:
                out.add(x)
    return {t for t in out if 2 <= len(t) <= 20 and t not in NON_THEME}


def norm_term(t: str) -> str:
    t = re.sub(r"（.*?）|\(.*?\)", "", t or "")
    return re.sub(r"[\s·\-_()（）“”\"'《》/]", "", t).lower().removesuffix("概念")


def build_tracker_1to2_3to4(
    kpl_path: Path,
    df_daily: pd.DataFrame,
    max_dt: str = "2026-12-03",
    include_empty_holidays: bool = False,
) -> dict[str, Any]:
    """Exact 8Y KPL Elo / sub_elo / new_term / pioneer / dying_pulse tracker (for 1to2 & 3to4)."""
    kpl_days_map = load_kpl_days(kpl_path, max_dt)
    if include_empty_holidays:
        p5y = SIM / "data/kpl_plates_5y_2021_2026_complete.jsonl"
        if p5y.exists():
            with open(p5y, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        d = json.loads(ln)
                        dt_h = str(d.get("date", ""))[:10]
                        if "2021-01-01" <= dt_h <= max_dt and not d.get("plates"):
                            kpl_days_map.setdefault(dt_h, [])
    kpl_dts = sorted(kpl_days_map.keys())
    sub = df_daily[df_daily["dt_str"].isin(set(kpl_dts))][["dt_str", "c6", "is_zt", "touch_zt", "is_yizi", "pct", "mcap", "is_2b_plus"]]
    day_stock_map = {(r.dt_str, r.c6): (r.is_zt, r.touch_zt, r.is_yizi, r.pct, r.mcap, r.is_2b_plus) for r in sub.itertuples(index=False)}

    elo = defaultdict(lambda: 100.0)
    sub_elo = defaultdict(lambda: 100.0)
    plate_recent_zts = defaultdict(list)
    plate_last_idx, sub_last_idx = {}, {}
    prev_plate_stocks, prev_sub_stocks = {}, {}
    term_seen_days, term_first_dt, term_last_idx = Counter(), {}, {}
    pioneer_word_history = defaultdict(set)
    stock_theme_5y: dict[tuple[str, str], dict[str, Any]] = {}
    elo_day_plate: dict[tuple[str, str], float] = {}
    plate_stocks_day: dict[tuple[str, str], list[str]] = {}
    kpl_by_dt_norm: dict[str, list[dict[str, Any]]] = {}

    for day_idx, dt in enumerate(kpl_dts):
        cutoff_15d = (datetime.date.fromisoformat(dt) - datetime.timedelta(days=15)).isoformat()
        plates = kpl_days_map[dt]
        for pname, c6_list in prev_plate_stocks.items():
            touches = seals = 0
            rets = []
            for c6 in c6_list:
                st = day_stock_map.get((dt, c6))
                if st is not None:
                    rets.append(st[3]); touches += int(st[1]); seals += int(st[0])
            if touches >= 2 and (seals / touches) < 0.50:
                elo[pname] -= 12.0 * ((touches - seals) / touches)
            elif rets and float(np.mean(rets)) < -0.025:
                elo[pname] -= 10.0
            elif seals >= 2 and (seals / max(touches, 1)) >= 0.70:
                elo[pname] += min(10.0, 5.0 + seals * 1.2)
            elif rets and float(np.mean(rets)) > 0.025:
                elo[pname] += 6.0

        for sname, c6_list in prev_sub_stocks.items():
            touches = seals = 0
            rets = []
            for c6 in c6_list:
                st = day_stock_map.get((dt, c6))
                if st is not None:
                    rets.append(st[3]); touches += int(st[1]); seals += int(st[0])
            if touches >= 2 and (seals / touches) < 0.50:
                sub_elo[sname] -= 10.0 * ((touches - seals) / touches)
            elif rets and float(np.mean(rets)) < -0.025:
                sub_elo[sname] -= 8.0
            elif seals >= 1 and (seals / max(touches, 1)) >= 0.70:
                sub_elo[sname] += min(9.0, 4.0 + seals * 1.5)
            elif rets and float(np.mean(rets)) > 0.025:
                sub_elo[sname] += 5.0

        for p_k in list(elo.keys()):
            if day_idx - plate_last_idx.get(p_k, day_idx) > 3:
                elo[p_k] = 100.0 + (elo[p_k] - 100.0) * 0.85
        for s_k in list(sub_elo.keys()):
            if day_idx - sub_last_idx.get(s_k, day_idx) > 3:
                sub_elo[s_k] = 100.0 + (sub_elo[s_k] - 100.0) * 0.85

        new_prev_p, new_prev_sub = {}, defaultdict(list)
        plate_scores, plate_meta, day_terms_to_commit = {}, {}, {}
        for p in plates:
            pname = str(p.get("plate", "") or "")
            if pname in NON_THEME:
                continue
            stocks = p.get("stocks", [])
            sz = len(stocks)
            if sz == 0:
                continue
            c6_list, sub_counts = [], Counter()
            n_ma = n_tech_o = n_tech_t = n_earn = n_big = n_yizi = n_new = n_2b_lead_cnt = 0
            spark_b = 0.0
            for s in stocks:
                r_sh = str(s[2]).strip() if len(s) > 2 else ""
                if r_sh and r_sh not in NON_THEME:
                    sub_counts[r_sh] += 1
            for s in stocks:
                c6 = str(s[0]).strip()[:6].zfill(6)
                c6_list.append(c6)
                st_info = day_stock_map.get((dt, c6))
                if st_info is not None and st_info[5]:
                    n_2b_lead_cnt += 1
                r_sh = str(s[2]).strip() if len(s) > 2 else ""
                r_lg = str(s[3]).strip() if len(s) > 3 else ""
                if r_sh and r_sh not in NON_THEME:
                    new_prev_sub[r_sh].append(c6)
                    sub_last_idx[r_sh] = day_idx
                txt = f"{pname} {r_sh} {r_lg}"
                if MA_PAT.search(txt): n_ma += 1
                if TECH_PAT_ORIG.search(txt): n_tech_o += 1
                if TECH_PAT_TIMELESS.search(txt): n_tech_t += 1
                if EARN_PAT.search(txt): n_earn += 1
                for m in PIONEER_RE.finditer(txt):
                    w = norm_term(m.group(0))
                    if len(w) >= 3 and w not in NON_THEME:
                        pioneer_word_history[w].add(dt)
                for t in (split_terms(pname) | split_terms(r_sh)):
                    prev_cnt = term_seen_days[t]
                    prev_idx = term_last_idx.get(t, -9999)
                    f_dt = term_first_dt.get(t, dt)
                    if prev_cnt == 0 or f_dt >= cutoff_15d:
                        n_new += 1
                    elif 5 <= (day_idx - prev_idx) <= 45 and prev_cnt <= 5:
                        spark_b = max(spark_b, 6.0)
                    day_terms_to_commit[t] = dt
                if st_info is not None:
                    if st_info[4] >= 150.0: n_big += 1
                    if st_info[2]: n_yizi += 1
            new_prev_p[pname] = c6_list
            plate_last_idx[pname] = day_idx
            past_climax_3_8 = any(zc >= 5 for pidx, zc in plate_recent_zts[pname] if (day_idx - 8 <= pidx <= day_idx - 3))
            is_dying_pulse = bool(past_climax_3_8 and (n_2b_lead_cnt == 0))
            r5_zts = sum(cnt for idx_p, cnt in plate_recent_zts[pname] if day_idx - idx_p <= 5)
            plate_recent_zts[pname].append((day_idx, sz))
            sc_base = (
                elo[pname] + min(sz, 15) * 1.8 + min(r5_zts, 30) * 0.35
                + (8.0 if n_ma > 0 else 0.0) + (5.0 if n_new > 0 else 0.0)
                + spark_b + min(n_yizi * 4.0, 8.0) - (n_earn / sz) * 12.0 - (n_big / sz) * 10.0
            )
            sc_orig = sc_base + (6.0 if (TECH_PAT_ORIG.search(pname) or n_tech_o >= max(1, sz // 2)) else 0.0)
            sc_clean = sc_base + (6.0 if (TECH_PAT_TIMELESS.search(pname) or n_tech_t >= max(1, sz // 2)) else 0.0)
            plate_scores[pname] = sc_orig
            plate_meta[pname] = (sc_orig, sc_clean, elo[pname], sz, n_yizi, n_new > 0, spark_b, n_tech_o, n_tech_t, stocks, n_2b_lead_cnt > 0, is_dying_pulse, sub_counts)
            if dt >= "2021-01-01":
                elo_day_plate[(dt, pname)] = float(elo[pname])
                plate_stocks_day[(dt, pname)] = list(c6_list)

        ranked_p = sorted(plate_scores.keys(), key=lambda k: plate_scores[k], reverse=True)
        rk_map = {k: i + 1 for i, k in enumerate(ranked_p)}
        top2_sc = plate_scores[ranked_p[1]] if len(ranked_p) >= 2 else 100.0
        ranked_c = sorted(plate_meta.keys(), key=lambda k: plate_meta[k][1], reverse=True)
        rk_map_c = {k: i + 1 for i, k in enumerate(ranked_c)}
        top2_sc_c = plate_meta[ranked_c[1]][1] if len(ranked_c) >= 2 else 100.0

        if dt >= "2021-01-01":
            for pname, m in plate_meta.items():
                sc_o, sc_c, p_elo, sz, n_yz, has_new, spk, nto, ntt, stocks, has_2b_lead, is_dying_p, sub_counts = m
                rk_o, rk_c = rk_map[pname], rk_map_c[pname]
                gap_o = (sc_o - top2_sc) if rk_o == 1 else 0.0
                gap_c = (sc_c - top2_sc_c) if rk_c == 1 else 0.0
                is_eb, is_bi = bool(pname in EVENT_BASKET_12), bool(pname in BROAD_IND_12)
                for s in stocks:
                    c6 = str(s[0]).strip()[:6].zfill(6)
                    sname = str(s[1]).strip() if len(s) > 1 else ""
                    r_sh = str(s[2]).strip() if len(s) > 2 else ""
                    r_lg = str(s[3]).strip() if len(s) > 3 else ""
                    txt = f"{pname} {r_sh} {r_lg}"
                    own_new = any((term_seen_days[t] == 0 or term_first_dt.get(t, dt) >= cutoff_15d) for t in split_terms(r_sh + "+" + r_lg))
                    s_elo = sub_elo[r_sh] if (r_sh and r_sh not in NON_THEME) else p_elo
                    cur = stock_theme_5y.get((dt, c6))
                    if cur is None or sc_o > cur["t_score_o"]:
                        stock_theme_5y[(dt, c6)] = {
                            "name": sname, "plate": pname, "r_short": r_sh or pname,
                            "rk_o": rk_o, "t_score_o": sc_o, "gap_o": gap_o,
                            "rk_c": rk_c, "t_score_c": sc_c, "gap_c": gap_c,
                            "p_elo": p_elo, "s_elo": s_elo, "p_sz": sz, "n_yizi": n_yz,
                            "has_new": has_new, "own_new": own_new, "spark": spk, "has_2b_lead": has_2b_lead,
                            "is_ma": bool(MA_PAT.search(txt)), "is_tech_o": bool(TECH_PAT_ORIG.search(txt)),
                            "is_tech_c": bool(TECH_PAT_TIMELESS.search(txt)), "is_earn": bool(EARN_PAT.search(txt)),
                            "is_event_basket": is_eb, "is_broad_ind": is_bi,
                            "sub_cluster_cnt": sub_counts.get(r_sh, 1), "is_dying_pulse": is_dying_p,
                        }
        for t, dt_v in day_terms_to_commit.items():
            term_seen_days[t] += 1
            if t not in term_first_dt:
                term_first_dt[t] = dt_v
            term_last_idx[t] = day_idx
        prev_plate_stocks, prev_sub_stocks = new_prev_p, new_prev_sub

    return {
        "stock_theme_5y": stock_theme_5y,
        "pioneer_word_history": pioneer_word_history,
        "elo_day_plate": elo_day_plate,
        "plate_stocks_day": plate_stocks_day,
    }


EVENT_BASKET_23 = {
    "并购重组", "股权转让", "资产注入", "国企改革", "央企改革",
    "地方国资改革", "业绩增长", "预盈预增", "摘帽", "回购",
    "增持", "次新股", "高送转", "参股新股", "三季报增长",
    "半年报增长", "年报增长", "一季报增长", "中报增长",
}


def build_tracker_2to3(kpl_path: Path, df_daily: pd.DataFrame, max_dt: str = "2026-12-03") -> dict[str, Any]:
    """Exact 8Y KPL tracker for 2to3: HHI q25, raw_top1_share, plate_rk_noev, plate_sz, p_elo, s_elo, own_new, dying, plate_3b_cnt_sd."""
    kpl_by_dt = load_kpl_days(kpl_path, max_dt)
    kpl_dts = sorted(kpl_by_dt.keys())
    sub = df_daily[df_daily["dt_str"].isin(set(kpl_dts))][["dt_str", "c6", "pct", "is_zt", "touch_zt", "is_2b_plus", "streak"]]
    stat_map = {(r.dt_str, r.c6): (float(r.pct), bool(r.is_zt), bool(r.touch_zt), bool(r.is_2b_plus), int(r.streak)) for r in sub.itertuples(index=False) if pd.notna(r.pct)}
    day_nonst_zt = df_daily[df_daily["dt_str"].isin(set(kpl_dts)) & df_daily["is_zt"]].groupby("dt_str").size().to_dict()

    elo = defaultdict(lambda: 100.0)
    sub_elo = defaultdict(lambda: 100.0)
    plate_last_idx, sub_last_idx, prev_p, prev_sub = {}, {}, {}, {}
    plate_recent_zts = defaultdict(list)
    hist_hhi, term_seen, term_first = [], Counter(), {}
    rec_hhi, rec_top1_sh, rec_p_elo, rec_s_elo, rec_dying, rec_own = {}, {}, {}, {}, {}, {}
    rec_stk_plate, rec_plate_sz, rec_plate_rk_noev, rec_plate_3b_sd, rec_stk_ma = {}, {}, {}, {}, {}

    for idx, dt in enumerate(kpl_dts):
        cut15 = (datetime.date.fromisoformat(dt) - datetime.timedelta(days=15)).isoformat()
        plates = kpl_by_dt[dt]
        for pn, c6l in prev_p.items():
            t = s = 0
            rs = []
            for c6 in c6l:
                st = stat_map.get((dt, c6))
                if st is not None:
                    rs.append(st[0]); s += int(st[1]); t += int(st[2])
            if t >= 2 and (s / t) < 0.50:
                elo[pn] -= 12.0 * ((t - s) / t)
            elif rs and float(np.mean(rs)) < -0.025:
                elo[pn] -= 10.0
            elif s >= 2 and (s / max(t, 1)) >= 0.70:
                elo[pn] += min(10.0, 5.0 + s * 1.2)
            elif rs and float(np.mean(rs)) > 0.025:
                elo[pn] += 6.0
        for sn, c6l in prev_sub.items():
            t = s = 0
            rs = []
            for c6 in c6l:
                st = stat_map.get((dt, c6))
                if st is not None:
                    rs.append(st[0]); s += int(st[1]); t += int(st[2])
            if t >= 2 and (s / t) < 0.50:
                sub_elo[sn] -= 10.0 * ((t - s) / t)
            elif rs and float(np.mean(rs)) < -0.025:
                sub_elo[sn] -= 8.0
            elif s >= 1 and (s / max(t, 1)) >= 0.70:
                sub_elo[sn] += min(9.0, 4.0 + s * 1.5)
            elif rs and float(np.mean(rs)) > 0.025:
                sub_elo[sn] += 5.0
        for pk in list(elo):
            if idx - plate_last_idx.get(pk, idx) > 3:
                elo[pk] = 100.0 + (elo[pk] - 100.0) * 0.85
        for sk in list(sub_elo):
            if idx - sub_last_idx.get(sk, idx) > 3:
                sub_elo[sk] = 100.0 + (sub_elo[sk] - 100.0) * 0.85

        np_p, np_s = {}, defaultdict(list)
        sz_all, noev_list, stk_pls, day_terms = [], [], defaultdict(list), set()
        stk_ma, plate_3b_cnt = {}, {}
        for p in plates:
            pn = str(p.get("plate", "") or "")
            stks = p.get("stocks", [])
            if not stks or pn in NON_THEME:
                continue
            sz = len(stks)
            sz_all.append(sz)
            if pn not in EVENT_BASKET_23:
                noev_list.append((pn, sz))
            plate_last_idx[pn] = idx
            c6l, n2, n3_sd = [], 0, 0
            for s in stks:
                c6 = str(s[0]).strip()[:6].zfill(6)
                c6l.append(c6)
                st = stat_map.get((dt, c6))
                if st is not None:
                    if st[3]: n2 += 1
                    if st[4] >= 3: n3_sd += 1
                r_sh = str(s[2]).strip() if len(s) > 2 else ""
                r_lg = str(s[3]).strip() if len(s) > 3 else ""
                if r_sh and r_sh not in NON_THEME and r_sh != "无":
                    np_s[r_sh].append(c6)
                    sub_last_idx[r_sh] = idx
                for t_w in (split_terms(pn) | split_terms(r_sh)):
                    day_terms.add(t_w)
                if dt >= "2021-01-01":
                    stk_pls[c6].append((pn, sz))
                    stk_ma[(c6, pn)] = bool(MA_PAT.search(f"{pn} {r_sh} {r_lg}"))
                    se = float(sub_elo[r_sh]) if (r_sh and r_sh not in NON_THEME and r_sh != "无") else float(elo[pn])
                    if (dt, c6) not in rec_p_elo or sz > rec_p_elo[(dt, c6)][0]:
                        rec_p_elo[(dt, c6)] = (sz, float(elo[pn]))
                        rec_s_elo[(dt, c6)] = se
                    if (dt, c6) not in rec_own:
                        rec_own[(dt, c6)] = any((term_seen[t_w] == 0 or term_first.get(t_w, dt) >= cut15) for t_w in split_terms(r_sh + "+" + r_lg))
            dyp = bool(any(z >= 5 for pi, z in plate_recent_zts[pn] if (idx - 8 <= pi <= idx - 3)) and n2 == 0)
            plate_recent_zts[pn].append((idx, sz))
            plate_3b_cnt[pn] = n3_sd
            if dt >= "2021-01-01":
                for c6_d in c6l:
                    if (dt, c6_d) not in rec_dying:
                        rec_dying[(dt, c6_d)] = dyp
            np_p[pn] = c6l

        noev_list.sort(key=lambda x: x[1], reverse=True)
        rk_noev = {pn: i + 1 for i, (pn, _) in enumerate(noev_list)}
        top1_sz = noev_list[0][1] if noev_list else 0
        tot_s = sum(sz_all)
        hhi = sum((x / tot_s) ** 2 for x in sz_all) if tot_s > 0 else 1.0
        if dt >= "2019-12-01":
            win = hist_hhi[-250:]
            hp = float(np.mean([1.0 if x <= hhi else 0.0 for x in win])) if len(win) >= 20 else 0.5
            hist_hhi.append(hhi)
            if dt >= "2021-01-01":
                rec_hhi[dt] = int(hp <= 0.25)
                mkt_zt = max(1, int(day_nonst_zt.get(dt, 1)))
                rec_top1_sh[dt] = float(top1_sz / mkt_zt)
        if dt >= "2021-01-01":
            for c6, pls_c in stk_pls.items():
                best_pn, best_sz = sorted(pls_c, key=lambda x: (-x[1], rk_noev.get(x[0], 99)))[0]
                rec_stk_plate[(dt, c6)] = best_pn
                rec_plate_sz[(dt, c6)] = int(best_sz)
                rec_plate_rk_noev[(dt, c6)] = int(rk_noev.get(best_pn, 99))
                rec_plate_3b_sd[(dt, c6)] = int(plate_3b_cnt.get(best_pn, 0))
                rec_stk_ma[(dt, c6)] = bool(stk_ma.get((c6, best_pn), False))
        for t_w in day_terms:
            term_seen[t_w] += 1
            if t_w not in term_first:
                term_first[t_w] = dt
        prev_p, prev_sub = np_p, np_s

    return {
        "rec_hhi": rec_hhi,
        "rec_top1_sh": rec_top1_sh,
        "rec_p_elo": rec_p_elo,
        "rec_s_elo": rec_s_elo,
        "rec_dying": rec_dying,
        "rec_own": rec_own,
        "rec_stk_plate": rec_stk_plate,
        "rec_plate_sz": rec_plate_sz,
        "rec_plate_rk_noev": rec_plate_rk_noev,
        "rec_plate_3b_sd": rec_plate_3b_sd,
        "rec_stk_ma": rec_stk_ma,
    }


def build_tracker_4to5(kpl_path: Path, b3_codes_by_dt: dict[str, set[str]], max_dt: str = "2026-12-03") -> dict[str, Any]:
    """Exact KPL plate_3b_cnt (on sig_date) + step1_gem1_4to5_polish holding Elo tracker."""
    kpl_by_dt = load_kpl_days(kpl_path, max_dt)
    plate_3b_map: dict[tuple[str, str], int] = {}
    plate_elo: dict[str, float] = {}
    kpl_stock_elo: dict[tuple[str, str], float] = {}
    for dt_k in sorted(kpl_by_dt.keys()):
        pls = kpl_by_dt[dt_k]
        s3 = b3_codes_by_dt.get(dt_k, set())
        seen = set()
        for rk, pl in enumerate(pls):
            pn = str(pl.get("plate", "") or "")
            seen.add(pn)
            cur = plate_elo.get(pn, 100.0)
            target = 145.0 if rk == 0 else (130.0 if rk <= 2 else 110.0)
            plate_elo[pn] = cur * 0.8 + target * 0.2
            pcs = {str(s[0]).strip()[:6].zfill(6) for s in pl.get("stocks", []) if s}
            cnt_3b = len(pcs & s3)
            for c6 in pcs:
                plate_3b_map[(dt_k, c6)] = max(plate_3b_map.get((dt_k, c6), 0), cnt_3b)
                if dt_k >= "2021-10-01":
                    kpl_stock_elo[(c6, dt_k)] = max(kpl_stock_elo.get((c6, dt_k), 100.0), plate_elo[pn])
        for pn in list(plate_elo):
            if pn not in seen:
                plate_elo[pn] = 100.0 + (plate_elo[pn] - 100.0) * 0.85
    return {"plate_3b_map": plate_3b_map, "kpl_stock_elo": kpl_stock_elo}
