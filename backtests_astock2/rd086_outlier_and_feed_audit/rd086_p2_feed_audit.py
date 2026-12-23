#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD086 Part 2: Full 2-Year Forensic Audit of ALL 6 Information Feeds & Overnight Coverage."""
from __future__ import annotations
import json, re, sqlite3, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD_DIR = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"
sys.path.insert(0, str(PROD_DIR))
from rd074_sources import (
    BROKER_REP_PQ, CNINFO_DB, EM_REP_DELTA_PQ, FLASH_BUCKETS, FLASH_DB,
    FLASH_DELTA_PQ, FLASH_NOISE_RE, ORG_SPEAKER_ALLOW, POLICY_LIVE_JSON,
    POLICY_PQ, TGB_PQ, ZSXQ_SSOT_PQ, FlashNewsExtractor, TGBExtractor,
    is_zs_noise, load_l3_pools,
)
from l3_packet_builder import RD074DataStore

OUT_DIR = Path(__file__).resolve().parent

MAJOR_OV_RE = re.compile(
    r"(?:特朗普|白宫|美国国会|众议院|参议院|商务部|芯片出口|出口管制|关税|反制|制裁|"
    r"英伟达|NVIDIA|马斯克|SpaceX|星舰|火箭回收|OpenAI|Anthropic|台积电|ASML|美光|博通|"
    r"美联储|降息|加息|CPI|非农|OPEC|原油|氧化镨钕|氧化镝|稀土|锂矿|停产|断供|涨价|提价|配额|"
    r"重大合同|中标.*亿|拟收购|重组|资产注入|业绩预增|净利润.*增长)"
)
FOREIGN_JUNK_RE = re.compile(
    r"(?:菲律宾|奥巴马|医保补贴|欧盟.*乳制品|爱尔兰|阿根廷|乌克兰|委内瑞拉|巴西|智利|秘鲁|墨西哥|"
    r"土耳其|波兰|南非|尼日利亚|以色列|加沙|胡塞|伊朗|叙利亚|黎巴嫩|也门|苏丹)"
)


def audit_flash_news(cal: list[str], stock_names: set[str]) -> dict:
    ext = FlashNewsExtractor(stock_names=stock_names, date_max="2026-12-22", overnight_cutoff_ts="2026-12-23 09:10:00")
    con = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
    # 1) Full delta era (2026-11-12 .. 2026-12-23, ~30 trading days) overnight forensic
    fdf = pl.read_parquet(FLASH_DELTA_PQ, columns=["pub_datetime_cst", "title", "content"])
    delta_dts = [d for d in cal if d >= "2026-11-12"] + ["2026-12-23"]
    kill_reasons = Counter()
    killed_major_samples: dict[str, list[str]] = {"noise_re": [], "stock_rx": [], "l271_china": [], "no_bucket": [], "cap5_dropped": []}
    days_zero_am, days_with_junk, total_days_d = 0, 0, 0
    am_tot_cnt, am_kept_cnt, am_major_tot, am_major_kept = 0, 0, 0, 0

    for i in range(1, len(delta_dts)):
        prev_td, cur_td = delta_dts[i - 1], delta_dts[i]
        sub = fdf.filter((pl.col("pub_datetime_cst") >= f"{prev_td} 00:00:00") & (pl.col("pub_datetime_cst") <= f"{cur_td} 09:10:00")).to_pandas()
        if sub.empty:
            continue
        total_days_d += 1
        am_mask = sub["pub_datetime_cst"] >= f"{cur_td} 00:00:00"
        am_tot_cnt += int(am_mask.sum())
        # Simulate current extractor with overnight merged into prev_td
        scored_am, scored_day = [], []
        for r in sub.itertuples(index=False):
            raw_s = str(r.title or r.content or "").strip()
            s = " ".join(raw_s.split())
            is_am = str(r.pub_datetime_cst) >= f"{cur_td} 00:00:00"
            is_maj = bool(MAJOR_OV_RE.search(s))
            if is_am and is_maj:
                am_major_tot += 1
            reason = None
            if len(s) < 16 or len(s) > 220:
                reason = "len"
            elif FLASH_NOISE_RE.search(s):
                reason = "noise_re"
            elif ext.stock_rx and ext.stock_rx.search(s):
                reason = "stock_rx"
            else:
                res = ext._score_and_bucket(s)
                if res is None:
                    # distinguish L271 vs no_bucket vs speaker
                    best_b = max(FLASH_BUCKETS, key=lambda b: sum(1 for k in FLASH_BUCKETS[b] if k in s))
                    best_c = sum(1 for k in FLASH_BUCKETS[best_b] if k in s)
                    if best_c == 0:
                        reason = "no_bucket"
                    elif best_b == "宏观政策":
                        reason = "l271_china"
                    else:
                        reason = "speaker_filter"
            if reason is not None:
                if is_am:
                    kill_reasons[reason] += 1
                    if is_maj and reason in killed_major_samples and len(killed_major_samples[reason]) < 6:
                        killed_major_samples[reason].append(f"{str(r.pub_datetime_cst)[5:16]} | {s[:75]}")
            else:
                sc, b = ext._score_and_bucket(s)
                (scored_am if is_am else scored_day).append((sc, b, s, is_am, is_maj, str(r.pub_datetime_cst)))
        # Run exact round-robin 5-line cap
        by_b = {b: [] for b in FLASH_BUCKETS}
        for item in scored_day + scored_am:
            by_b[item[1]].append(item)
        for b in by_b:
            by_b[b].sort(key=lambda x: x[0], reverse=True)
        picked = []
        order = ("消费农林", "医药", "周期资源", "宏观政策", "科技电新")
        ptrs = {b: 0 for b in order}
        while len(picked) < 5:
            prog = False
            for b in order:
                if len(picked) >= 5: break
                if ptrs[b] < len(by_b[b]):
                    picked.append(by_b[b][ptrs[b]]); ptrs[b] += 1; prog = True
            if not prog: break
        am_in = sum(1 for x in picked if x[3])
        am_kept_cnt += am_in
        am_major_kept += sum(1 for x in picked if x[3] and x[4])
        if am_in == 0:
            days_zero_am += 1
        if any(FOREIGN_JUNK_RE.search(x[2]) for x in picked):
            days_with_junk += 1
        # Check major AM items that passed scoring but were dropped by 5-line cap
        picked_set = {x[2] for x in picked}
        for x in sorted(scored_am, key=lambda t: t[0], reverse=True):
            if x[4] and x[2] not in picked_set and len(killed_major_samples["cap5_dropped"]) < 6:
                killed_major_samples["cap5_dropped"].append(f"{x[5][5:16]} [{x[1]} sc={x[0]}] | {x[2][:70]}")

    # 2) Full 2Y SQLite era (2025-01-02 .. 2026-11-11): overnight news count & L282 cutoff bug
    ov_sql = con.execute("""
        SELECT substr(pub_datetime_cst,1,10) AS dt,
               SUM(CASE WHEN substr(pub_datetime_cst,12,8) < '09:10:00' THEN 1 ELSE 0 END) AS am_cnt,
               SUM(CASE WHEN substr(pub_datetime_cst,12,8) >= '15:00:00' THEN 1 ELSE 0 END) AS pm_cnt,
               COUNT(*) AS tot
        FROM flash_news WHERE pub_datetime_cst >= '2025-01-01' AND pub_datetime_cst <= '2026-11-11 23:59:59'
        GROUP BY 1
    """).fetchall()
    con.close()
    am_2y = [r[1] for r in ov_sql if r[0] in set(cal)]
    return {
        "sqlite_2y_days": len(am_2y),
        "sqlite_2y_avg_am_00_0910_per_day": round(float(np.mean(am_2y)), 1) if am_2y else 0,
        "sqlite_2y_l282_overnight_cutoff_ignored": True,
        "delta_era_days": total_days_d,
        "delta_am_total_items": am_tot_cnt,
        "delta_am_kept_in_5lines": am_kept_cnt,
        "delta_am_major_total": am_major_tot,
        "delta_am_major_kept": am_major_kept,
        "delta_am_major_drop_rate_pct": round((1 - am_major_kept / max(am_major_tot, 1)) * 100, 1),
        "delta_days_with_ZERO_am_news_in_packet": f"{days_zero_am}/{total_days_d} ({days_zero_am/max(total_days_d,1)*100:.1f}%)",
        "delta_days_with_foreign_junk_in_5lines": f"{days_with_junk}/{total_days_d} ({days_with_junk/max(total_days_d,1)*100:.1f}%)",
        "delta_am_kill_reasons": dict(kill_reasons),
        "killed_major_samples": killed_major_samples,
    }


def audit_other_5_feeds(cal: list[str], code_to_l3: dict[str, list[str]]) -> dict:
    # 2) ZSXQ: overnight (00:00..09:10) drown-out rate across all days with ZSXQ
    zdf = pl.scan_parquet(ZSXQ_SSOT_PQ).select(
        ["eod_trade_date", "parsed_time", "is_empty_or_ad", "is_recap", "cluster_size",
         "is_price_hike", "is_order_cat", "is_minutes", "is_broker_report", "is_policy_macro", "full_clean_text"]
    ).filter((pl.col("eod_trade_date") >= "2025-02-13") & (~pl.col("is_empty_or_ad")) & (~pl.col("is_recap"))).collect().to_pandas()
    zdf["pt"] = zdf["parsed_time"].astype(str)
    zdf["pt_dt"] = zdf["pt"].str[:10]
    zdf["pt_tm"] = zdf["pt"].str[11:16]
    # Check how eod_trade_date maps 00:00..09:10 posts
    am_posts = zdf[(zdf["pt_tm"] >= "00:00") & (zdf["pt_tm"] <= "09:10")]
    same_dt = int((am_posts["pt_dt"] == am_posts["eod_trade_date"].astype(str)).sum())
    prev_dt = int((am_posts["pt_dt"] > am_posts["eod_trade_date"].astype(str)).sum())
    # On recent 40 trade days, check how often top3_lines (sorted by cluster_size, cat_score) contain ANY 00:00-09:10 post
    recent_z_dts = sorted(zdf["eod_trade_date"].astype(str).unique())[-40:]
    z_days_has_am, z_days_top3_zero_am, z_am_total = 0, 0, 0
    for d in recent_z_dts:
        sub = zdf[zdf["eod_trade_date"].astype(str) == d].copy()
        sub = sub[~sub["full_clean_text"].astype(str).map(is_zs_noise)]
        is_am = (sub["pt_dt"] > d) & (sub["pt_tm"] <= "09:10")
        if not is_am.any():
            continue
        z_days_has_am += 1
        z_am_total += int(is_am.sum())
        sub["cs"] = (sub["is_price_hike"].astype(int)*3 + sub["is_order_cat"].astype(int)*3 +
                     sub["is_minutes"].astype(int)*2 + sub["is_broker_report"].astype(int) + sub["is_policy_macro"].astype(int)*2)
        sub["is_am"] = is_am
        top3 = sub.sort_values(["cluster_size", "cs"], ascending=[False, False]).head(3)
        if not top3["is_am"].any():
            z_days_top3_zero_am += 1

    # 3) EM Broker Reports: morning reports dropped by `if d > trade_date: continue`
    em_d = pl.read_parquet(EM_REP_DELTA_PQ, columns=["publish_date", "code"]).to_pandas()
    em_d["c6"] = em_d["code"].astype(str).str.strip().str.zfill(6)
    em_in_pool = em_d[em_d["c6"].isin(code_to_l3)]
    em_1223 = int((em_in_pool["publish_date"].astype(str).str[:10] == "2026-12-23").sum())

    # 4) CNINFO Notices: overnight non-streak3 major sector-moving notices invisible to model
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    cn_rows = con.execute("""
        SELECT substr(pub_datetime_cst,1,10) AS dt, substr(pub_datetime_cst,12,8) AS tm, sec_code, title
        FROM notices WHERE pub_datetime_cst >= '2026-11-12 00:00:00'
    """).fetchall()
    con.close()
    cat_re = re.compile(r"(?:重大合同|中标|收购|资产注入|重组|业绩预告|业绩快报|预增|停产|复产|涨价|战略合作|扩产|投产)")
    cn_ov_tot, cn_ov_pool_cat, cn_1223_am = 0, 0, 0
    cn_1223_samples = []
    for dt, tm, sc, ttl in cn_rows:
        c6 = str(sc).zfill(6)
        if tm >= "15:00:00" or tm <= "09:10:00":
            cn_ov_tot += 1
            if c6 in code_to_l3 and cat_re.search(str(ttl or "")):
                cn_ov_pool_cat += 1
                if dt == "2026-12-23" and tm <= "09:10:00":
                    cn_1223_am += 1
                    if len(cn_1223_samples) < 5:
                        cn_1223_samples.append(f"{dt} {tm[:5]} {c6} {str(ttl)[:55]}")

    # 5) TGB KOL views: unmapped drop rate & timing
    tgb = pl.read_parquet(TGB_PQ, columns=["pub_dt", "theme_views_json"]).to_pandas()
    tgb_ext = TGBExtractor(stock_names=set())
    raw_th, mapped_th, unmapped_cnt = 0, 0, Counter()
    for tv in tgb["theme_views_json"].fillna("[]"):
        try:
            for it in json.loads(tv):
                nm = str(it.get("theme_name") or "").strip()
                if not nm: continue
                raw_th += 1
                if tgb_ext._norm_theme(nm) is not None:
                    mapped_th += 1
                else:
                    unmapped_cnt[nm] += 1
        except Exception:
            pass
    tgb_am = int((tgb["pub_dt"].astype(str).str[11:16] <= "09:10").sum())

    # 6) Policy events: duplicates & freshness
    pol = pl.read_parquet(POLICY_PQ, columns=["event_date", "speaker_or_body", "title_or_occasion"]).to_pandas()
    pol_live = json.loads(POLICY_LIVE_JSON.read_text()) if POLICY_LIVE_JSON.exists() else {}
    return {
        "zsxq": {
            "total_clean_posts": int(len(zdf)),
            "am_00_0910_mapped_to_same_eod_date": same_dt,
            "am_00_0910_mapped_to_prev_eod_date": prev_dt,
            "recent40_days_with_am_posts": z_days_has_am,
            "recent40_days_top3_had_ZERO_am_posts": f"{z_days_top3_zero_am}/{z_days_has_am} ({z_days_top3_zero_am/max(z_days_has_am,1)*100:.1f}%)",
            "recent40_total_am_posts": z_am_total,
        },
        "em_reports": {
            "delta_total_in_pool": int(len(em_in_pool)),
            "delta_2026_12_23_dropped_by_d_gt_trade_date_bug": em_1223,
        },
        "cninfo_notices": {
            "since_1112_overnight_total": cn_ov_tot,
            "since_1112_overnight_in_pool_major_catalyst": cn_ov_pool_cat,
            "today_1223_am_major_catalyst_missed": cn_1223_am,
            "today_1223_samples": cn_1223_samples,
            "sync_time_bug": "09:12 sync is 2min AFTER 09:10 morning run + query hardcodes <=trade_date 23:59:59 + only streak>=3 stocks",
        },
        "tgb": {
            "total_posts": int(len(tgb)), "am_00_0910_posts": tgb_am,
            "theme_mapped_pct": round(mapped_th / max(raw_th, 1) * 100, 1),
            "top_unmapped": unmapped_cnt.most_common(12),
        },
        "policy": {
            "parquet_max_date": str(pol["event_date"].max()),
            "live_json_count": len(pol_live.get("events", [])),
            "live_json_max_date": max((str(e.get("event_date", "")) for e in pol_live.get("events", [])), default="NONE"),
            "sync_schedule": "19:45 only (zero morning refresh) + exact-title dedup misses 中国证监会 vs 证监会",
        },
    }


def main() -> None:
    _, _, code_to_l3 = load_l3_pools()
    st0 = RD074DataStore(target_dates=["2026-12-22"], load_text_sources=True, overnight_cutoff_ts="2026-12-23 09:10:00")
    cal = [d for d in st0.cal if d >= "2025-01-01"]
    res_flash = audit_flash_news(cal, st0.stock_names)
    res_other = audit_other_5_feeds(cal, code_to_l3)
    out = {"flash_news": res_flash, "other_5_feeds": res_other}
    (OUT_DIR / "rd086_p2_feed_forensics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
