#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 2: Parse all 84 BRTV 当红不让 OCR weeks, handle rowspan ties, PIT-match stocks, verify tv_max_ret."""
from __future__ import annotations
import difflib, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_danghongburang_20261209"
OCR_JSON = OUT_DIR / "raw_leaderboard_ocr_2023_2026.json"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
ADEL_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"

CHAR_FIX = str.maketrans({
    "參": "参", "黃": "黄", "選": "选", "東": "东", "華": "华", "國": "国",
    "電": "电", "科": "科", "萬": "万", "業": "业", "龍": "龙", "發": "发",
    "藥": "药", "醫": "医", "達": "达", "實": "实", "創": "创", "聯": "联",
    "銀": "银", "飛": "飞", "雲": "云", "馬": "马", "風": "风", "車": "车",
    "機": "机", "訊": "讯", "網": "网", "體": "体", "製": "制", "進": "进",
    "遠": "远", "興": "兴", "長": "长", "門": "门", "開": "开", "關": "关",
    "陽": "阳", "陰": "阴", "際": "际", "陸": "陆", "陳": "陈", "張": "张",
    "劉": "刘", "趙": "赵", "吳": "吴", "孫": "孙", "鄭": "郑", "馮": "冯",
    "韓": "韩", "楊": "杨", "許": "许", "鄧": "邓", "葉": "叶", "蔣": "蒋",
    "盧": "卢", "蘇": "苏", "藍": "蓝", "廣": "广", "慶": "庆", "應": "应",
    "寶": "宝", "寧": "宁", "漢": "汉", "匯": "汇", "潔": "洁", "濱": "滨",
    "澤": "泽", "濟": "济", "濤": "涛", "鴻": "鸿", "鵬": "鹏", "鶴": "鹤",
    "麗": "丽", "麥": "麦", "齊": "齐", "點": "点", "菜": "莱",
})

PLAYER_ALIASES = {
    "王锡毒": "王锡垚", "王锡圭": "王锡垚", "王锡尧": "王锡垚",
    "续云K": "续云飞", "续云": "续云飞", "续尚洋": "续云飞",
    "卢": "卢丛", "丛": "卢丛", "卢必": "卢丛",
    "黄微": "黄薇",
    "财经生文轩": "王文轩", "主文轩": "王文轩", "生文轩": "王文轩",
}

STOCK_OCR_FIXES = {
    "奥万年青": "万年青", "西安奕材-u": "西安奕材", "西安奕材-U": "西安奕材",
    "寒武纪 U": "寒武纪", "寒武纪-U": "寒武纪", "斯菜克": "斯莱克",
    "傅思软件": "博思软件", "数宇政通": "数字政通", "富乐得": "富乐德",
    "东微半岛": "东微半导", "柯玛科技": "珂玛科技", "塞托生物": "赛托生物",
    "中海油": "中国海油", "赛力医疗": "塞力医疗", "塞力医疗": "塞力医疗",
    "金达菜": "金达莱", "辰新药业": "辰欣药业", "道升天合": "道生天合",
}

def classify_frame(items: list[dict]) -> str:
    txt = " ".join(x["text"] for x in items).translate(CHAR_FIX)
    if "券商机构金股池" in txt or "涨幅前五" in txt or "金股池" in txt:
        return "OTHER_JINGU"
    if "近三周成绩" in txt or "续云飞成绩" in txt or "近两周" in txt:
        return "OTHER_PLAYER_REC"
    if "看好板块" in txt or "得票数" in txt:
        return "SECTOR_OUTLOOK"
    if "下周参赛股" in txt or "选股理由" in txt:
        return "NEXT_WEEK_PICKS"
    if "本周最高收益" in txt or ("参赛者" in txt and "股票名称" in txt):
        return "LEADERBOARD"
    return "OTHER"

def detect_cols(items: list[dict]) -> dict:
    hdrs: dict = {}
    ret_char_xs = []
    for it in items:
        if it["y"] < 0.55:
            continue
        t = it["text"].strip().translate(CHAR_FIX)
        cx = it["x"] + it["w"] * 0.5
        if any(k in t for k in ("参赛者", "奓赛者", "参 者")):
            if "股票名称" in t and "排名" in t:
                hdrs["rank"] = it["x"] + it["w"] * 0.12
                hdrs["player"] = it["x"] + it["w"] * 0.45
                hdrs["stock"] = it["x"] + it["w"] * 0.82
            elif "股票名称" in t:
                hdrs["player"] = it["x"] + it["w"] * 0.25
                hdrs["stock"] = it["x"] + it["w"] * 0.75
            else:
                hdrs["player"] = cx
            hdrs["y_hdr"] = max(hdrs.get("y_hdr", 0.0), it["y"])
        elif "股票名称" in t:
            hdrs["stock"] = cx
            hdrs["y_hdr"] = max(hdrs.get("y_hdr", 0.0), it["y"])
        elif "本周最高收益" in t:
            if "积分" in t:
                hdrs["ret"] = it["x"] + it["w"] * 0.35
                hdrs["pts"] = it["x"] + it["w"] * 0.88
            else:
                hdrs["ret"] = cx
            hdrs["y_hdr"] = max(hdrs.get("y_hdr", 0.0), it["y"])
        elif t in ("本", "周", "最", "高", "收", "益") and cx > 0.55:
            ret_char_xs.append(cx)
            hdrs["y_hdr"] = max(hdrs.get("y_hdr", 0.0), it["y"])
        elif "积分" in t or (t == "排名" and cx > 0.75):
            hdrs["pts"] = cx
            hdrs["y_hdr"] = max(hdrs.get("y_hdr", 0.0), it["y"])
        elif t in ("排名", "挪名", "那名", "都名", "俳白", "开F白", "好F白", "TF士") and cx < 0.25:
            hdrs["rank"] = cx
            hdrs["y_hdr"] = max(hdrs.get("y_hdr", 0.0), it["y"])
    if "ret" not in hdrs and len(ret_char_xs) >= 3:
        hdrs["ret"] = float(np.mean(ret_char_xs))
    return hdrs

def clean_player(s: str) -> tuple[str, int | None]:
    s = s.strip().translate(CHAR_FIX)
    rk = None
    m = re.match(r"^(\d+)(.+)$", s)
    if m:
        rk = int(m.group(1))
        s = m.group(2).strip()
    s = s.replace(" ", "")
    s = PLAYER_ALIASES.get(s, s)
    return s, rk

def parse_ret(s: str | None) -> float | None:
    if not s:
        return None
    s = s.strip().replace(" ", "").replace("％", "%").replace("O", "0").replace("U", "0")
    if s in ("0", "0%", "0.0%", "平"):
        return 0.0
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*%?", s)
    return float(m.group(1)) if m else None

def is_noise_item(it: dict, y_hdr: float) -> bool:
    t = it["text"].strip()
    if not t or it["y"] >= y_hdr - 0.032:
        return True
    if it["y"] > 0.84 and it["x"] < 0.24 and any(k in t for k in ("BR", "财经", "TV", "IV")):
        return True
    if any(k in t for k in ("当红", "天下", "Global", "HEAT", "LIGHT", "RAIN", "雷", "并列", "创出单周", "强市", "成通", "实投", "妥投", "易资", "建者", "必投", "炎投", "勿资")):
        return True
    if it["x"] + it["w"] * 0.5 < 0.04:
        return True
    return False

def parse_frame(fobj: dict) -> list[dict]:
    items = fobj["items"]
    hdrs = detect_cols(items)
    if "y_hdr" not in hdrs or "stock" not in hdrs or "player" not in hdrs:
        return []
    y_hdr = hdrs["y_hdr"]
    x_p, x_s = hdrs["player"], hdrs["stock"]
    x_r = hdrs.get("ret", (x_s + 0.90) * 0.5)
    x_rk = hdrs.get("rank", 0.10)

    valid = [it for it in items if not is_noise_item(it, y_hdr)]
    p_items, s_items, r_items, rk_items = [], [], [], []
    for it in valid:
        cx = it["x"] + it["w"] * 0.5
        t = it["text"].strip()
        if abs(cx - x_p) <= 0.10 and not any(c.isdigit() for c in t.lstrip("0123456789")) and len(t.replace(" ", "")) >= 1:
            # Exclude rank-only numbers in player column
            if not re.fullmatch(r"\d+", t):
                p_items.append(it)
        elif abs(cx - x_s) <= 0.11:
            s_items.append(it)
        elif abs(cx - x_r) <= 0.10:
            if "%" in t or re.fullmatch(r"-?\d+(\.\d+)?", t) or t in ("U", "O", "平"):
                r_items.append(it)
        elif abs(cx - x_rk) <= 0.08:
            rk_items.append(it)

    if not p_items or not s_items:
        return []
    p_items.sort(key=lambda i: -i["y"])
    s_items.sort(key=lambda i: -i["y"])

    # Match each stock item to its return item (within dy < 0.038)
    stock_recs = []
    for s in s_items:
        sy = s["y"] + s["h"] * 0.5
        best_r = None
        best_d = 0.040
        for r in r_items:
            ry = r["y"] + r["h"] * 0.5
            d = abs(sy - ry)
            if d < best_d or (d < 0.040 and "%" in r["text"] and (best_r is None or "%" not in best_r["text"])):
                best_d = d
                best_r = r
        st = s["text"].strip().translate(CHAR_FIX).replace(" ", "")
        st = STOCK_OCR_FIXES.get(st, st)
        stock_recs.append({
            "sy": sy,
            "stock_raw": st,
            "ret_raw": best_r["text"].strip() if best_r else None,
            "tv_max_ret": parse_ret(best_r["text"]) if best_r else None,
        })

    # Assign each player item to closest stock item (supports rowspan ties!)
    out = []
    for idx, p in enumerate(p_items):
        py = p["y"] + p["h"] * 0.5
        best_s = min(stock_recs, key=lambda sr: abs(py - sr["sy"]))
        if abs(py - best_s["sy"]) > 0.16:
            continue
        # Rank lookup: check player's own y first, then stock's y (for rowspan ranks)
        rk_val = None
        pl, rk2 = clean_player(p["text"])
        if rk2 is not None:
            rk_val = rk2
        else:
            cand_rk = [rk for rk in rk_items if abs((rk["y"] + rk["h"] * 0.5) - py) < 0.036]
            if not cand_rk:
                cand_rk = [rk for rk in rk_items if abs((rk["y"] + rk["h"] * 0.5) - best_s["sy"]) < 0.036]
            if cand_rk:
                rt = cand_rk[0]["text"].strip()
                m = re.search(r"\d+", rt)
                if m and 1 <= int(m.group()) <= 15:
                    rk_val = int(m.group())
                elif rt in ("丽", "萸", "上", "J"):
                    rk_val = 2 if rt in ("丽", "萸") else 1
        if len(pl) >= 2 and len(best_s["stock_raw"]) >= 2:
            out.append({
                "row_idx": idx, "rank": rk_val, "player": pl,
                "stock_raw": best_s["stock_raw"], "tv_max_ret": best_s["tv_max_ret"],
                "ret_raw": best_s["ret_raw"], "y_row": py,
            })
    return out

def frame_prio(fname: str) -> int:
    if "_cov_" in fname: return 0
    if "_hd_" in fname: return 1
    if "_fix_" in fname: return 2
    return 3

def merge_week_frames(frames: list[dict]) -> list[dict]:
    lb = [f for f in frames if classify_frame(f["items"]) == "LEADERBOARD"]
    if not lb:
        return []
    lb.sort(key=lambda f: (frame_prio(f["file"]), f["ts"]))
    by_player: dict[str, dict] = {}
    for f in lb:
        rows = parse_frame(f)
        if not rows:
            continue
        if len(rows) >= 2 and rows[0]["rank"] is None and rows[1]["rank"] == 2:
            rows[0]["rank"] = 1
        for i in range(1, len(rows)):
            if rows[i]["rank"] is None and rows[i - 1]["rank"] is not None:
                rows[i]["rank"] = rows[i - 1]["rank"] + 1
        for r in rows:
            pl = r["player"]
            if pl not in by_player:
                by_player[pl] = {**r, "src_file": f["file"]}
            else:
                cur = by_player[pl]
                if cur["tv_max_ret"] is None and r["tv_max_ret"] is not None:
                    by_player[pl] = {**r, "src_file": f["file"]}
                elif cur["rank"] is None and r["rank"] is not None:
                    cur["rank"] = r["rank"]
    res = list(by_player.values())
    res.sort(key=lambda x: (x["rank"] if x["rank"] is not None else 99, -(x["tv_max_ret"] if x["tv_max_ret"] is not None else -999)))
    return res

def load_price_panel(target_codes: set[str]):
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "name", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_yizi", "is_zt", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi", "ret", "open_ret", "ret_5d", "ret_20d", "streak"],
        filters=[("date", ">=", "2022-12-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc["ao"] = sfc["open"] / sfc["qfq_factor"]
    sfc["ah"] = sfc["high"] / sfc["qfq_factor"]
    sfc["al"] = sfc["low"] / sfc["qfq_factor"]
    sfc["ac"] = sfc["close"] / sfc["qfq_factor"]
    # Supplement missing dates from a_daily (e.g. 689009 pre-2026-09)
    ad = pq.read_table(AD_PQ, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"], filters=[("date", ">=", pd.Timestamp("2022-12-01"))]).to_pandas()
    ad["date"] = ad["date"].astype(str).str[:10]
    ad["code6"] = ad["ticker"].astype(str).str[:6].str.zfill(6)
    ad = ad[ad["code6"].isin(target_codes)].copy()
    ad["qfq_factor"] = ad["qfq_factor"].fillna(ad["close"] / ad["adj_close"]).fillna(1.0)
    ad["ao"] = ad["open"] / ad["qfq_factor"]
    ad["ah"] = ad["high"] / ad["qfq_factor"]
    ad["al"] = ad["low"] / ad["qfq_factor"]
    ad["ac"] = ad["close"] / ad["qfq_factor"]
    ad = ad.sort_values(["code6", "date"])
    ad["pre_close"] = ad.groupby("code6")["ac"].shift(1) * ad["qfq_factor"]
    ad["is_yizi"] = (ad["open"] == ad["low"]) & (ad["open"] == ad["high"]) & (ad["close"] > ad["pre_close"] * 1.04)
    # Keep sfc rows primarily, append ad rows where (date, code6) absent in sfc
    sfc_sub = sfc[sfc["code6"].isin(target_codes)].copy()
    existing = set(zip(sfc_sub["date"], sfc_sub["code6"]))
    ad_extra = ad[~ad.apply(lambda r: (r["date"], r["code6"]) in existing, axis=1)].copy()
    panel = pd.concat([sfc_sub, ad_extra], ignore_index=True).sort_values(["code6", "date"]).reset_index(drop=True)
    return sfc[["date", "code6", "name"]].drop_duplicates(), panel, sorted(sfc["date"].unique())

def run_audit():
    ocr = json.load(open(OCR_JSON))
    metas = ocr.get("metas", {})
    # Quick pass 1: load just (date, code6, name) from sfc for exact PIT stock matching
    sfc_meta = pq.read_table(SFC_PQ, columns=["date", "code6", "name"], filters=[("date", ">=", "2022-12-01")]).to_pandas()
    sfc_meta["date"] = sfc_meta["date"].astype(str).str[:10]
    sfc_meta["code6"] = sfc_meta["code6"].astype(str).str.zfill(6)
    sfc_meta["name_clean"] = sfc_meta["name"].astype(str).str.replace(" ", "").str.strip()
    all_dates = sorted(sfc_meta["date"].unique())
    name_to_codes: dict[str, set[str]] = {}
    for c6, nm in sfc_meta[["code6", "name_clean"]].drop_duplicates().itertuples(index=False):
        name_to_codes.setdefault(nm, set()).add(c6)
    all_names = list(name_to_codes.keys())

    # Parse all weeks
    raw_weeks = []
    target_codes: set[str] = set()
    for dt, frames in sorted(ocr["tables"].items()):
        cls_list = [classify_frame(f["items"]) for f in frames]
        if "LEADERBOARD" not in cls_list:
            raw_weeks.append((dt, "NON_LB", [], cls_list))
            continue
        rows = merge_week_frames(frames)
        rks = [r["rank"] for r in rows if r["rank"] is not None]
        has_top = any(k <= 2 for k in rks) or (len(rows) >= 7 and rows[0]["rank"] is None)
        has_bot = any(k >= 7 for k in rks) or len(rows) >= 7
        status = "COMPLETE" if (len(rows) >= 7 and has_top and has_bot) else ("TOP5_ONLY" if any(k <= 2 for k in rks) and max(rks or [0]) <= 6 else "PARTIAL")
        m = metas.get(dt, {})
        ws = "2026-09-29" if dt == "2026-10-09" else m.get("week_start", dt)
        wk_days = [d for d in all_dates if ws <= d <= dt] or [d for d in all_dates if d <= dt][-5:]
        w_start, w_end = wk_days[0], wk_days[-1]
        wk_names = sfc_meta[(sfc_meta["date"] >= w_start) & (sfc_meta["date"] <= w_end)].groupby("name_clean")["code6"].first().to_dict()
        for r in rows:
            st = r["stock_raw"]
            is_cash = ("空仓" in st or st == "无")
            c6, m_nm, m_tp = None, None, "CASH" if is_cash else "UNMATCHED"
            if not is_cash:
                if st in wk_names:
                    c6, m_nm, m_tp = wk_names[st], st, "EXACT_WK"
                elif st in name_to_codes and len(name_to_codes[st]) == 1:
                    c6, m_nm, m_tp = next(iter(name_to_codes[st])), st, "EXACT_ALL"
                else:
                    cand = difflib.get_close_matches(st, list(wk_names.keys()), n=1, cutoff=0.65)
                    if cand:
                        c6, m_nm, m_tp = wk_names[cand[0]], cand[0], "FUZZY_WK"
                    else:
                        cand2 = difflib.get_close_matches(st, all_names, n=1, cutoff=0.70)
                        if cand2:
                            c6, m_nm, m_tp = next(iter(name_to_codes[cand2[0]])), cand2[0], "FUZZY_ALL"
            if c6:
                target_codes.add(c6)
            r.update({"code6": c6, "matched_name": m_nm, "match_type": m_tp, "is_cash": is_cash})
        raw_weeks.append((dt, status, rows, wk_days))

    _, panel, _ = load_price_panel(target_codes)
    by_c = {c: g.sort_values("date").set_index("date") for c, g in panel.groupby("code6")}

    week_summaries, parsed_rows = [], []
    for dt, status, rows, info in raw_weeks:
        if status == "NON_LB":
            week_summaries.append({"week_end": dt, "status": "NON_LB", "classes": str(set(info)), "n_players": 0})
            continue
        wk_days = info
        w_start, w_end = wk_days[0], wk_days[-1]
        rks = [r["rank"] for r in rows if r["rank"] is not None]
        week_summaries.append({"week_end": dt, "week_start": w_start, "week_end_td": w_end, "n_days": len(wk_days), "status": status, "n_players": len(rows), "ranks": f"{min(rks) if rks else '?'}..{max(rks) if rks else '?'}"})
        is_tue_era = (dt <= "2024-04-15")
        for r in rows:
            c6 = r["code6"]
            tv_exp, tv_alt, tv_status = np.nan, np.nan, "CASH" if r["is_cash"] else "NO_DATA"
            if not r["is_cash"] and c6 and len(wk_days) >= 2:
                g = by_c.get(c6)
                sub = g[(g.index >= w_start) & (g.index <= w_end)] if g is not None else pd.DataFrame()
                if len(sub) >= 2:
                    s_idx = 1 if (is_tue_era and len(sub) >= 3) else 0
                    sub_e = sub.iloc[s_idx:]
                    buy_ny = sub_e[~sub_e["is_yizi"].fillna(False)]
                    cands = []
                    # 1. Exact era entry (first non-yizi open -> subsequent high)
                    if not buy_ny.empty:
                        bd = buy_ny.index[0]
                        aft = sub.loc[sub.index > bd]
                        if not aft.empty:
                            cands.append(("STD", (aft["ah"].max() / buy_ny.iloc[0]["ao"] - 1) * 100))
                            # Also check Thu cutoff (if Friday surge not captured)
                            aft_thu = aft.iloc[:-1] if len(aft) >= 2 else aft
                            cands.append(("THU", (aft_thu["ah"].max() / buy_ny.iloc[0]["ao"] - 1) * 100))
                    # 2. If Mon opened at limit-up (open_ret >= 9.5%), Tue open -> Wed..Fri high
                    if not is_tue_era and len(sub) >= 3 and sub.iloc[0]["open"] >= sub.iloc[0]["pre_close"] * 1.095:
                        aft2 = sub.iloc[2:]
                        cands.append(("OPEN_LU_TUE", (aft2["ah"].max() / sub.iloc[1]["ao"] - 1) * 100))
                    # 3. Mon low -> Tue..Fri high (for 2026-04-24 anomaly check)
                    if len(sub) >= 2:
                        cands.append(("MON_LOW", (sub.iloc[1:]["ah"].max() / sub.iloc[0]["al"] - 1) * 100))
                    if cands:
                        tv_exp = cands[0][1]
                        if r["tv_max_ret"] is not None:
                            best_tp, best_val = min(cands, key=lambda x: abs(x[1] - r["tv_max_ret"]))
                            err = abs(best_val - r["tv_max_ret"])
                            tv_alt = best_val
                            if abs(tv_exp - r["tv_max_ret"]) <= 1.5:
                                tv_status = "VERIFIED_STD"
                            elif err <= 1.5:
                                tv_status = f"VERIFIED_{best_tp}"
                            elif r["tv_max_ret"] == 0.0 and len(buy_ny) == 0:
                                tv_status = "VERIFIED_YIZI_0"
                            else:
                                tv_status = f"MISMATCH_err{abs(tv_exp - r['tv_max_ret']):.1f}"
                        else:
                            tv_status = "MISSING_TV_RET"
            parsed_rows.append({
                "week_end": dt, "week_start": w_start, "week_status": status, "n_wk_players": len(rows),
                "rank": r["rank"], "player": r["player"], "stock_raw": r["stock_raw"], "is_cash": r["is_cash"],
                "code6": c6, "matched_name": r["matched_name"], "match_type": r["match_type"],
                "tv_max_ret": r["tv_max_ret"], "tv_exp_std": tv_exp, "tv_exp_best": tv_alt, "tv_status": tv_status,
                "src_file": r["src_file"],
            })

    wdf = pd.DataFrame(week_summaries)
    pdf = pd.DataFrame(parsed_rows)
    wdf.to_csv(OUT_DIR / "audit_week_completeness.csv", index=False)
    pdf.to_csv(OUT_DIR / "audit_parsed_picks_clean.csv", index=False)
    pdf[pdf["week_status"] == "COMPLETE"].to_parquet(OUT_DIR / "verified_complete_picks.parquet", index=False)
    print("WEEKS:", wdf["status"].value_counts().to_dict())
    print("BY YEAR:\n", wdf.assign(yr=wdf["week_end"].str[:4]).groupby(["yr", "status"]).size().unstack(fill_value=0))
    print("PLAYERS:", sorted(pdf["player"].unique()), "count:", pdf["player"].nunique())
    comp = pdf[pdf["week_status"] == "COMPLETE"]
    print(f"\nCOMPLETE PICKS: {len(comp)} rows across {comp['week_end'].nunique()} weeks")
    print("TV VERIFY COUNTS:\n", comp["tv_status"].value_counts().to_dict())
    mism = comp[comp["tv_status"].str.startswith("MISMATCH") | (comp["tv_status"] == "NO_DATA") | (comp["tv_status"] == "MISSING_TV_RET")]
    print(f"\nREMAINING NON-VERIFIED COMPLETE ROWS ({len(mism)}):")
    print(mism[["week_end", "rank", "player", "stock_raw", "code6", "tv_max_ret", "tv_exp_std", "tv_exp_best", "tv_status"]].to_string())

if __name__ == "__main__":
    run_audit()
