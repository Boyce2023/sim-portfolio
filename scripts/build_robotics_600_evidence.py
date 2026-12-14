#!/opt/homebrew/bin/python3.13
"""Stage 1: Build firsthand evidence pack for full ~650-stock A-share robotics concept universe."""
from __future__ import annotations
import json, re, sqlite3, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

REPO = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = REPO / "sim-portfolio/data"
OUT = DATA / "robotics_600_evidence_20261213.json"
sys.path.insert(0, str(REPO))
from infra.common_ops import direct_opener
from infra.google_ai.live_voice_web.tools import fetch_f10_profile

OP = direct_opener()
HDR = {"User-Agent": "Mozilla/5.0"}

def fetch_em_bk(bk: str) -> dict[str, tuple[str, float]]:
    res: dict[str, tuple[str, float]] = {}
    for pn in range(1, 15):
        url = f"https://push2.eastmoney.com/api/qt/clist/get?pn={pn}&pz=100&po=1&np=1&fltt=2&invt=2&fid=f20&fs=b:{bk}+f:!50&fields=f12,f14,f20"
        try:
            d = json.loads(OP.open(urllib.request.Request(url, headers=HDR), timeout=6).read().decode("utf-8"))
            diff = (d.get("data") or {}).get("diff") or []
            if not diff: break
            for x in diff:
                c = str(x.get("f12", ""))
                if len(c) == 6 and not c.startswith(("8", "4", "9")):
                    mv = float(x["f20"]) / 1e8 if isinstance(x.get("f20"), (int, float)) else 0.0
                    res[c] = (str(x.get("f14", c)), round(mv, 1))
            if len(diff) < 100: break
        except Exception:
            break
    return res

def main() -> None:
    # 1. Union of Eastmoney robotics boards + ZSXQ robotics + wide map + must-include checks
    boards_map: dict[str, list[str]] = {}
    names: dict[str, str] = {}
    mvs: dict[str, float] = {}
    for bk, lbl in [("BK1184", "人形机器人"), ("BK1145", "机器人执行器"), ("BK1103", "减速器"), ("BK0578", "机器人概念"), ("BK0891", "机器人概念2")]:
        got = fetch_em_bk(bk)
        for c, (nm, mv) in got.items():
            boards_map.setdefault(c, []).append(lbl)
            names[c] = nm
            if mv > 0: mvs[c] = mv

    ov = pd.read_parquet(DATA / "feature_store/zsxq_pit_theme_overlay.parquet")
    ov["code6"] = ov["code6"].astype(str).str.zfill(6)
    ov_lu = ov.set_index("code6").to_dict("index")
    for c in ov[ov["zsxq_all_k3_subs"].astype(str).str.contains("HUMANOID_ROBOT", na=False)]["code6"]:
        boards_map.setdefault(c, []).append("ZSXQ机器人")
    for extra in ("300308", "688787", "002242", "000030", "603370"):
        boards_map.setdefault(extra, []).append("重点对照")
    all_codes = sorted(boards_map.keys())
    print(f"[Universe] total={len(all_codes)} A-shares (ex-BJ)", flush=True)

    # 2. Price action & turnover from a_daily (2026-07-01..2026-12-11)
    ad = pq.read_table(DATA / "cn_hk_price_db/a_daily.parquet", columns=["date", "ticker", "close", "adj_close", "amount"],
                       filters=[("date", ">=", pd.Timestamp("2026-06-25"))]).to_pandas()
    ad["c6"] = ad["ticker"].astype(str).str[:6]
    ad = ad[ad["c6"].isin(boards_map)].copy()
    ad["date"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad.sort_values(["c6", "date"])
    ad["prev"] = ad.groupby("c6")["adj_close"].shift(1)
    ad["r1"] = ad["adj_close"] / ad["prev"] - 1.0
    ad["amt_yi"] = ad["amount"] / 1e8

    px_stats: dict[str, dict] = {}
    for c, g in ad.groupby("c6", sort=False):
        g5 = g[g["date"] >= "2026-07-01"]; g1 = g[g["date"] >= "2026-11-11"]; gd = g[g["date"] >= "2026-12-01"]
        if g5.empty: continue
        def _ret(sub):
            if sub.empty: return 0.0
            bp = sub["prev"].iloc[0] if pd.notna(sub["prev"].iloc[0]) else sub["adj_close"].iloc[0]
            return round((float(sub["adj_close"].iloc[-1]) / float(bp) - 1.0) * 100.0, 1) if bp > 0 else 0.0
        px_stats[c] = {
            "close": round(float(g5["close"].iloc[-1]), 2),
            "ret_5m": _ret(g5), "ret_1m": _ret(g1), "ret_dec": _ret(gd),
            "avg_amt_1m": round(float(g1["amt_yi"].mean()), 2) if len(g1) else 0.0,
            "max_amt_5m": round(float(g5["amt_yi"].max()), 2),
            "zt_5m": int((g5["r1"] >= 0.095).sum()), "zt_1m": int((g1["r1"] >= 0.095).sum()),
        }

    # 3. Local IR Q&A & Notices (read-only SQLite)
    ir_lu: dict[str, list[str]] = {}
    ir_db = REPO / "sim-portfolio/backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db"
    if not ir_db.exists(): ir_db = DATA / "cninfo_ir_qa_5y_pit.db"
    if ir_db.exists():
        con = sqlite3.connect(f"file:{ir_db}?mode=ro", uri=True)
        for c, dt_s, txt in con.execute("SELECT sec_code, pub_datetime_cst, substr(coalesce(full_text,''),1,260) FROM ir_qa WHERE pub_datetime_cst>='2025-01-01' AND (full_text LIKE '%机器人%' OR full_text LIKE '%丝杠%' OR full_text LIKE '%减速器%' OR full_text LIKE '%灵巧手%' OR full_text LIKE '%具身%') ORDER BY pub_datetime_cst DESC"):
            c6 = str(c)[:6].zfill(6)
            if c6 in boards_map and len(ir_lu.get(c6, [])) < 2:
                ir_lu.setdefault(c6, []).append(f"[{str(dt_s)[:10]}] {re.sub(r'\\s+',' ',txt)[:220]}")
        con.close()

    # Fill missing names from sanity panel or Tencent batch quote
    mp = pd.read_parquet(REPO / "sim-portfolio/backtests_astock2/l50_ground_up_20261209/l50_sanity_20261208.parquet", columns=["code6", "name", "sw1", "sw2"]).drop_duplicates("code6")
    sw_lu = mp.set_index("code6").to_dict("index")
    for c in all_codes:
        if c not in names and c in sw_lu: names[c] = str(sw_lu[c]["name"])

    # 4. Concurrent Eastmoney F10 fetch (revenue split + core concept)
    f10_lu: dict[str, dict] = {}
    def _one_f10(c: str) -> tuple[str, dict]:
        pfx = "SH" if c.startswith(("6", "9")) else "SZ"
        return c, fetch_f10_profile(c, pfx)

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_one_f10, c) for c in all_codes]
        for f in as_completed(futs):
            c, d = f.result()
            f10_lu[c] = d

    rows = []
    for c in all_codes:
        ov_r = ov_lu.get(c, {})
        sw_r = sw_lu.get(c, {})
        px = px_stats.get(c, {"ret_5m": 0, "ret_1m": 0, "ret_dec": 0, "avg_amt_1m": 0, "max_amt_5m": 0, "zt_5m": 0, "zt_1m": 0})
        f10 = f10_lu.get(c, {})
        rob_concepts = [x for x in (f10.get("concepts") or []) if any(k in x for k in ("机器人", "丝杠", "减速", "灵巧手", "传感", "具身", "电机", "轴承", "PEEK", "仿真", "数据"))]
        is_active = (px["ret_5m"] >= 15 or px["ret_1m"] >= 12 or px["ret_dec"] >= 8 or px["zt_1m"] >= 1 or px["avg_amt_1m"] >= 6.0 or mvs.get(c, 0) >= 300)
        rows.append({
            "code6": c, "name": names.get(c, c), "sw1": sw_r.get("sw1", ""), "sw2": sw_r.get("sw2", ""),
            "mcap_yi": mvs.get(c, 0.0), "em_boards": boards_map[c], "is_active": is_active,
            "px": px,
            "zsxq_primary": ov_r.get("zsxq_primary_name", ""),
            "zsxq_share": round(float(ov_r.get("zsxq_primary_share", 0.0)), 2) if ov_r else 0.0,
            "zsxq_cnt": int(ov_r.get("zsxq_primary_cnt", 0)) if ov_r else 0,
            "f10_rev": (f10.get("revenue_split") or [])[:4],
            "f10_rob_concepts": (rob_concepts or (f10.get("concepts") or [])[:2])[:3],
            "f10_boards": (f10.get("boards") or [])[:8],
            "ir_qa": ir_lu.get(c, []),
        })
    OUT.write_text(json.dumps({"n": len(rows), "active_n": sum(1 for r in rows if r["is_active"]), "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[DONE] Saved {len(rows)} stocks (active={sum(1 for r in rows if r['is_active'])}) -> {OUT}")

if __name__ == "__main__":
    main()
