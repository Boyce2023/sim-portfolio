#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Four-source strict-PIT governance narrative extractor + top youzi LHB + PIT financial distress."""
from __future__ import annotations
import json, re, sqlite3
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
ND = Path("/Users/huaichuaibeimeng/claude-projects/news-dashboard")

# Strict regexes by governance sub-type (with negative exclusion for pure bearish dumps)
RE_NEG_EX = re.compile(r"(?:减持|质押|冻结|立案|警示函|监管函|问询函|关注函|风险提示|异动|澄清|不存在|未筹划|辞职|离任|仲裁|诉讼|处罚|退市风险)")
RE_G1_OP = re.compile(r"(?:胖东来|调改|爆改|帮扶|店型改革|业态升级|华为智选|鸿蒙智行|深度赋能|战略入股|名创优品|管理变革|组织架构调整|渠道改革|商业模式升级|运营改革|改革转型|降本增效改革)")
RE_G2_CTRL = re.compile(r"(?:控股权变更|控制权变更|实际控制人.*变更|实控人.*变更|无偿划转|协议转让.*控制权|引入战略投资|战略投资者|要约收购|表决权委托|国资入主|民企入主|新任董事长|董事长.*换届|管理层.*换血|易主|第一大股东.*变更|股权转让)")
RE_G3_RESTR = re.compile(r"(?:国企改革|国资改革|央企改革|混合所有制|混改|专业化整合|剥离.*亏损|出售.*亏损|置出.*资产|资产置出|债务重组|破产重整|预重整|重整计划|撤销.*风险警示|摘帽|股权激励|员工持股计划)")

RE_KPL_G1 = re.compile(r"(?:胖东来|调改|鸿蒙智行|华为汽车|智选车|零售改革)")
RE_KPL_G2 = re.compile(r"(?:股权转让|控制权|控股权|实控人|借壳|举牌|入主|战投|无偿划转)")
RE_KPL_G3 = re.compile(r"(?:国企改革|央企改革|国资改革|混改|并购重组|资产重组|重组|破产重整|重整|债转股|摘帽|剥离)")

RE_BR_GOV = re.compile(r"(?:胖东来|胖改|调改|入主|易主|混改|国改|国企改革|重整|剥离|换帅|治理|赋能|转型|轻装上阵|经营拐点|困境反转|渠道改革|管理改善|股权激励)")

# Top tier frontline youzi (famous big-ticket battle seats from 5Y A-share LHB)
RE_TOP_YOUZI = re.compile(
    r"(?:大连黄河路|六一中路|呼家楼|北京东城分公司|上海江苏路|南京太平南路|陕西分公司"
    r"|宁波桑田路|上海溧阳路|宜昌珍珠路|上海宛平南路|上海漕溪北路|杭州上塘路|上海武定路"
    r"|宁波和源路|北京光华路|上海牡丹江路|上海自贸试验区分公司|成都北一环|成都南一环"
    r"|深圳益田路荣超|上海分公司|浙江分公司|深圳福华一路|杭州庆春路|上海银城中路)"
)
RE_LASA = re.compile(r"(?:拉萨|团结路|东环路|金珠西路)")


def load_kpl_governance_tags() -> dict[tuple[str, str], dict]:
    """Return {(date, c6): {g1_kpl, g2_kpl, g3_kpl, plate, reason, gov_plate_sz}}."""
    day_map: dict[str, list] = {}
    for p in (SIM / "data/kpl_plates_5y_2021_2026_complete.jsonl", ND / "output/kpl_plates_v2.jsonl"):
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                dt = str(d.get("date", ""))[:10]
                pls = d.get("plates", [])
                if dt >= "2021-01-01" and pls:
                    if dt not in day_map or len(pls) >= len(day_map[dt]):
                        day_map[dt] = pls
    out: dict[tuple[str, str], dict] = {}
    for dt, pls in day_map.items():
        # Count governance stocks per plate on day dt
        for pl in pls:
            pname = str(pl.get("plate") or pl.get("name") or "")
            stks = pl.get("stocks") or []
            p_is_gov = bool(RE_KPL_G1.search(pname) or RE_KPL_G2.search(pname) or RE_KPL_G3.search(pname))
            gov_cnt = 0
            parsed = []
            for s in stks:
                if isinstance(s, (list, tuple)) and len(s) >= 2:
                    c6 = str(s[0])[-6:].zfill(6)
                    rsn = f"{pname} {s[2] if len(s)>2 else ''} {s[3] if len(s)>3 else ''}"
                elif isinstance(s, dict):
                    c6 = str(s.get("code") or s.get("c6") or "")[-6:].zfill(6)
                    rsn = f"{pname} {s.get('reason','')}"
                else:
                    continue
                g1 = bool(RE_KPL_G1.search(rsn))
                g2 = bool(RE_KPL_G2.search(rsn))
                g3 = bool(RE_KPL_G3.search(rsn))
                if g1 or g2 or g3 or p_is_gov:
                    gov_cnt += 1
                parsed.append((c6, g1, g2, g3, rsn))
            for c6, g1, g2, g3, rsn in parsed:
                prev = out.get((dt, c6))
                if prev is None:
                    out[(dt, c6)] = {"g1_kpl": g1, "g2_kpl": g2, "g3_kpl": g3, "plate": pname, "reason": rsn[:90], "gov_plate_sz": gov_cnt if (g1 or g2 or g3) else 0}
                else:
                    prev["g1_kpl"] |= g1; prev["g2_kpl"] |= g2; prev["g3_kpl"] |= g3
                    prev["gov_plate_sz"] = max(prev["gov_plate_sz"], gov_cnt if (g1 or g2 or g3) else 0)
    return out


def load_notice_governance_events(c6_filter: set[str] | None = None) -> dict[str, list[tuple[str, str, str]]]:
    """Strictly PIT cninfo notices: returns {c6: [(avail_dt, g_type, title), ...]}."""
    con = sqlite3.connect(f"file:{SIM / 'data/cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    # SQL pre-filter for speed (scans 1.05M rows in ~1.2s)
    sql = """
        SELECT sec_code, trade_date_avail, title FROM notices
        WHERE trade_date_avail >= '2020-12-01' AND (
            title LIKE '%控制权%' OR title LIKE '%控股权%' OR title LIKE '%实际控制人%'
            OR title LIKE '%无偿划转%' OR title LIKE '%战略投资%' OR title LIKE '%要约收购%'
            OR title LIKE '%表决权委托%' OR title LIKE '%股权转让%' OR title LIKE '%重整%'
            OR title LIKE '%剥离%' OR title LIKE '%置出%' OR title LIKE '%混改%'
            OR title LIKE '%国企改革%' OR title LIKE '%调改%' OR title LIKE '%胖东来%'
            OR title LIKE '%股权激励%' OR title LIKE '%撤销%' OR title LIKE '%新任董事长%'
            OR title LIKE '%战略入股%' OR title LIKE '%债务重组%'
        )
    """
    ev: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for sc, dt, ti in con.execute(sql):
        c6 = str(sc)[-6:].zfill(6)
        if c6_filter is not None and c6 not in c6_filter:
            continue
        t = str(ti or "")
        if RE_NEG_EX.search(t):
            continue
        gt = ""
        if RE_G1_OP.search(t):
            gt = "G1"
        elif RE_G2_CTRL.search(t):
            gt = "G2"
        elif RE_G3_RESTR.search(t):
            gt = "G3"
        if gt:
            ev[c6].append((str(dt)[:10], gt, t[:80]))
    con.close()
    for c6 in ev:
        ev[c6].sort(key=lambda x: x[0])
    return ev


def load_flash_news_g1_events(name_to_c6: dict[str, str]) -> dict[str, list[tuple[str, str, str]]]:
    """Scan 2.45M 5Y flash_news strictly for high-precision G1/G2 turnaround catalysts (e.g. 胖东来调改/名创入主/华为智选)."""
    con = sqlite3.connect(f"file:{SIM / 'data/flash_news_5y_pit.db'}?mode=ro", uri=True)
    sql = """
        SELECT substr(pub_datetime_cst, 1, 10) AS dt, title, substr(content, 1, 180)
        FROM flash_news
        WHERE pub_datetime_cst >= '2021-01-01' AND (
            title LIKE '%胖东来%' OR content LIKE '%胖东来%'
            OR title LIKE '%调改%' OR title LIKE '%爆改%'
            OR title LIKE '%控制权变更%' OR title LIKE '%控股权变更%' OR title LIKE '%实控人变更%'
            OR title LIKE '%国资入主%' OR title LIKE '%引入战投%' OR title LIKE '%破产重整%'
            OR title LIKE '%剥离亏损%' OR title LIKE '%华为智选%' OR title LIKE '%鸿蒙智行%'
        )
    """
    # Build fast Aho-like check over valid >=3-char stock names
    clean_names = [(nm, c6) for nm, c6 in name_to_c6.items() if len(nm) >= 3 and "ST" not in nm.upper()]
    ev: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    rows = con.execute(sql).fetchall()
    con.close()
    for dt, ti, ct in rows:
        txt = f"{ti or ''} {ct or ''}"
        if RE_NEG_EX.search(ti or ""):
            continue
        gt = "G1" if RE_G1_OP.search(txt) else ("G2" if RE_G2_CTRL.search(txt) else ("G3" if RE_G3_RESTR.search(txt) else ""))
        if not gt:
            continue
        for nm, c6 in clean_names:
            if nm in txt:
                ev[c6].append((str(dt)[:10], gt, str(ti or "")[:70]))
    for c6 in ev:
        ev[c6].sort(key=lambda x: x[0])
    return ev


def load_broker_gov_events() -> dict[str, list[tuple[str, str]]]:
    br = pd.read_parquet(SIM / "data/a_broker_reports_5y_pit.parquet", columns=["publish_date", "code", "title"])
    ev: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in br.itertuples(index=False):
        t = str(r.title or "")
        if RE_BR_GOV.search(t):
            c6 = str(r.code)[-6:].zfill(6)
            ev[c6].append((str(r.publish_date)[:10], t[:65]))
    for c6 in ev:
        ev[c6].sort(key=lambda x: x[0])
    return ev


def load_top_youzi_lhb_map() -> dict[tuple[str, str], dict]:
    """Return {(date, c6): {top_yz_buy_yi, top_yz_cnt, top_yz_names, north_buy_yi, inst_buy_yi}}."""
    lhb = pd.read_parquet(SIM / "data/clean_lhb_5y.parquet", columns=["date", "stock_code", "dept_name", "BUY", "NET", "side", "is_three"])
    lhb = lhb[(lhb["side"] == "B") & (lhb["is_three"].fillna(0).astype(int) == 0)].copy()
    lhb["dt"] = lhb["date"].astype(str).str[:10]
    lhb["c6"] = lhb["stock_code"].astype(str).str[-6:].str.zfill(6)
    lhb["buy_yi"] = lhb["BUY"].fillna(0.0).astype(float) / 1e8
    lhb["dn"] = lhb["dept_name"].astype(str)
    lhb["is_top_yz"] = lhb["dn"].str.contains(RE_TOP_YOUZI) & (~lhb["dn"].str.contains(RE_LASA)) & (lhb["buy_yi"] >= 0.15)
    lhb["is_north"] = lhb["dn"].str.contains("股通专用")
    lhb["is_inst"] = lhb["dn"].str.contains("机构专用")
    out: dict[tuple[str, str], dict] = {}
    for (dt, c6), grp in lhb.groupby(["dt", "c6"], sort=False):
        yz = grp[grp["is_top_yz"]]
        out[(dt, c6)] = {
            "top_yz_buy_yi": float(yz["buy_yi"].sum()),
            "top_yz_cnt": int(len(yz)),
            "top_yz_names": "|".join(yz["dn"].str[-10:].head(2).tolist()),
            "north_buy_yi": float(grp.loc[grp["is_north"], "buy_yi"].sum()),
            "inst_buy_yi": float(grp.loc[grp["is_inst"], "buy_yi"].sum()),
        }
    return out
