#!/opt/homebrew/bin/python3.13
"""Build ZSXQ + PIT total revenue/profit evidence pack for all 987 robotics stocks and scrub financials from KB."""
from __future__ import annotations
import fcntl, json, re, sys
from collections import defaultdict
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq

REPO = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = REPO / "sim-portfolio/data"
sys.path.insert(0, str(REPO / "sim-portfolio/scripts"))
import stock_subsector_kb_ops as kb_ops

ev_rows = json.loads((DATA / "robotics_600_evidence_20261213.json").read_text(encoding="utf-8"))["rows"]
tape = json.loads((DATA / "robotics_987_tape_comovement.json").read_text(encoding="utf-8"))
name_to_code = {r["name"]: r["code6"] for r in ev_rows if len(r.get("name", "")) >= 2}
code_to_name = {r["code6"]: r["name"] for r in ev_rows}
all_codes = set(code_to_name.keys())

# 1. Exact PIT 2025 FY + 2026 latest (Q3/H1) total revenue & parent net profit ONLY (zero gross margin / PE / ROE)
fin = pq.read_table(
    DATA / "a_fundamentals_pit_2015_2026.parquet",
    columns=["SECURITY_CODE", "REPORTDATE", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT"],
).to_pandas()
fin["c6"] = fin["SECURITY_CODE"].astype(str).str.zfill(6)
fin = fin[fin["c6"].isin(all_codes) & (fin["REPORTDATE"].astype(str) >= "2025-12-31")].sort_values(["c6", "REPORTDATE"])

def _fmt_amt(v: float) -> str:
    if pd.isna(v):
        return "未披露"
    if abs(v) >= 1e8:
        return f"{v/1e8:.2f}亿"
    return f"{v/1e4:.1f}万"

fin_map = {}
for c6, g in fin.groupby("c6"):
    parts = []
    fy25 = g[g["REPORTDATE"].astype(str).str.startswith("2025-12")]
    if len(fy25):
        r = fy25.iloc[-1]
        parts.append(f"2025全年总营收{_fmt_amt(r['TOTAL_OPERATE_INCOME'])}、归母净利{_fmt_amt(r['PARENT_NETPROFIT'])}")
    y26 = g[g["REPORTDATE"].astype(str).str.startswith("2026-")]
    if len(y26):
        r = y26.iloc[-1]
        rd = str(r["REPORTDATE"])[:10]
        lbl = "2026前三季" if "09-30" in rd else ("2026上半年" if "06-30" in rd else f"2026({rd})")
        parts.append(f"{lbl}总营收{_fmt_amt(r['TOTAL_OPERATE_INCOME'])}、归母净利{_fmt_amt(r['PARENT_NETPROFIT'])}")
    fin_map[c6] = "；".join(parts)

# 2. Scan ZSXQ 2026 posts using clean_tickers + name regex
zpq = REPO / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet"
zdf = pq.read_table(
    zpq, columns=["date", "parsed_time", "is_minutes", "is_broker_report", "clean_tickers", "full_clean_text"]
).to_pandas()
zdf = zdf[zdf["date"].astype(str) >= "2026-01-01"].copy()

ROB_KW = re.compile(r"机器人|具身|数采|遥操|Ego|丝杠|谐波|减速器|灵巧手|传感器|电子皮肤|仿真|智元|宇树|特斯拉|Optimus|Figure|极佳|银河通用|自变量|T链|字节|华为|觅蜂|行星|铁芯|壳体|电机|轴承|PEEK|腱绳|世界模型|物理AI|订单|供货|送样|量产|定点|客户|份额|独家")
per_code = defaultdict(list)
for _, row in zdf.iterrows():
    txt = str(row["full_clean_text"] or "")
    if not txt or "游资龙虎榜" in txt[:60] or not ROB_KW.search(txt):
        continue
    ct = str(row["clean_tickers"] or "")
    matched = [c for c in re.findall(r"\d{6}", ct) if c in all_codes]
    if not matched:
        continue
    dt = str(row["parsed_time"] or row["date"])[:16]
    is_hi = bool(row["is_minutes"]) or bool(row["is_broker_report"])
    for c6 in set(matched):
        nm = code_to_name.get(c6, "")
        pos = txt.find(nm) if nm else -1
        if pos < 0:
            pos = txt.find(c6)
        if pos < 0:
            continue
        win = txt[max(0, pos - 140):pos + 360].replace("\n", " ").strip()
        kw_hits = len(ROB_KW.findall(win))
        cnt = txt.count(nm) if nm else 1
        score = (3 if is_hi else 1) + min(cnt, 4) * 2 + min(kw_hits, 6) + (2 if dt >= "2026-08" else 0)
        per_code[c6].append((score, dt, win))

zsxq_pack = {}
for c6 in all_codes:
    arr = sorted(per_code.get(c6, []), key=lambda x: (x[0], x[1]), reverse=True)
    dedup, seen = [], set()
    for sc, dt, win in arr:
        k = (dt[:10], win[:45])
        if k in seen:
            continue
        seen.add(k)
        dedup.append({"dt": dt, "score": sc, "snip": win})
        if len(dedup) >= 6:
            break
    zsxq_pack[c6] = {
        "code6": c6, "name": code_to_name[c6],
        "tier": tape.get(c6, {}).get("market_core_tier", ""),
        "fin_totals": fin_map.get(c6, "暂无2025/2026财报数据"),
        "zsxq_2026_rob_hits": len(per_code.get(c6, [])),
        "zsxq_top_snips": dedup,
    }

(DATA / "robotics_zsxq_evidence_20261213.json").write_text(json.dumps(zsxq_pack, ensure_ascii=False, indent=1), encoding="utf-8")

# 3. Immediately update KB: scrub gross margin chatter & inject exact PIT totals + ZSXQ hit counts
with open(kb_ops.LOCK_PATH, "w") as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    kb = kb_ops.load_kb()
    scrubbed = 0
    for c6, v in kb["stocks"].items():
        if c6 in fin_map and fin_map[c6]:
            v["fin_totals"] = fin_map[c6]
            if "毛利" in str(v.get("main_business", "")) or c6 != "688787":
                v["main_business"] = re.sub(r"\s*毛利[0-9.\-%]+", "", str(v.get("main_business", "")))
                scrubbed += 1
        for fld in ("exact_part_work", "revenue_note"):
            old = str(v.get(fld) or "")
            if "毛利" in old:
                v[fld] = re.sub(r"[，,、]?\s*毛利[率]?[约]?[0-9.\-%~至极高偏低]+", "", old)
        v["zsxq_2026_rob_hits"] = zsxq_pack.get(c6, {}).get("zsxq_2026_rob_hits", 0)
        snips = zsxq_pack.get(c6, {}).get("zsxq_top_snips", [])
        if snips and not v.get("zsxq_verified_at"):
            v["zsxq_latest_evidence"] = " | ".join(f"[{s['dt'][:10]}] {s['snip'][:180]}" for s in snips[:3])
    kb_ops._atomic_save(kb)
    fcntl.flock(lf, fcntl.LOCK_UN)

core_c = [c for c, t in tape.items() if t.get("market_core_tier") in ("持续核心联动", "近期切入核心")]
core_with_z = sum(1 for c in core_c if zsxq_pack[c]["zsxq_2026_rob_hits"] > 0)
all_with_z = sum(1 for c in all_codes if zsxq_pack[c]["zsxq_2026_rob_hits"] > 0)
print(f"BUILT_ZSXQ_PACK: total=987, with_zsxq_rob={all_with_z}, core291={len(core_c)}, core291_with_zsxq={core_with_z}, kb_scrubbed={scrubbed}")
