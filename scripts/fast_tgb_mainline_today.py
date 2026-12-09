#!/opt/homebrew/bin/python3.13
"""fast_tgb_mainline_today.py — 09:15/09:25 pre-market merger: astock3 TGB Core-4 + astock2 Mainline/News + astock Tape/Abn."""
import argparse, json, sys
from pathlib import Path
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
sys.path.insert(0, str(SIM / "scripts"))

TGB_JSON = SIM / "data/tgb_kol_today_latest.json"
NEWS_JSON = SIM / "backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
OUT_CARD = SIM / "data/tgb_mainline_today_card.json"

def load_latest_tape(codes: list[str]) -> dict[str, dict]:
    if not codes or not SFC_PQ.exists():
        return {}
    cols = ["date", "code6", "close", "ret", "intraday_ret", "is_zt", "reopen_cnt", "streak",
            "amt_yi", "real_free_mcap_yi", "zdjk_active", "reg_letter_10d", "reg_risk_10d"]
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    sub = df[df["code6"].isin(set(codes))].sort_values(["code6", "date"])
    out = {}
    def _f(v, d=0.0): return float(v) if pd.notna(v) else d
    def _i(v, d=0): return int(v) if pd.notna(v) else d
    def _b(v): return bool(v) if pd.notna(v) else False
    for c6, g in sub.groupby("code6"):
        last = g.iloc[-1]
        g20 = g.tail(20)
        rfm, amt = _f(last["real_free_mcap_yi"]), _f(last["amt_yi"])
        rturn = (amt / rfm * 100.0) if rfm > 0 else 0.0
        izt = _b(last["is_zt"])
        out[c6] = {
            "last_dt": str(last["date"])[:10], "ret": _f(last["ret"]),
            "intra_ret": _f(last["intraday_ret"]),
            "is_zt": izt, "is_zb": (not izt) and _i(last["reopen_cnt"]) > 0,
            "streak": _i(last["streak"]), "max_stk20": _i(g20["streak"].max()),
            "amt_yi": amt, "real_turn": rturn,
            "zdjk": _i(last["zdjk_active"]), "reg_let": _i(last["reg_letter_10d"]),
            "reg_risk": _i(last["reg_risk_10d"]),
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="Fetch live 09:25 prices via astock_data_layer")
    args = ap.parse_args()
    tgb = json.loads(TGB_JSON.read_text()) if TGB_JSON.exists() else {}
    news = json.loads(NEWS_JSON.read_text()) if NEWS_JSON.exists() else {}

    # Aggregate Core-4 signals by code6
    by_code: dict[str, dict] = {}
    for s in tgb.get("core4_strict_signals", []):
        c6 = str(s["c6"]).zfill(6)
        e = by_code.setdefault(c6, {"c6": c6, "name": s.get("stock_name", ""), "kols": [], "plans": 0})
        if s["kol"] not in e["kols"]:
            e["kols"].append(s["kol"])
        if s.get("is_tomorrow_plan"):
            e["plans"] += 1

    # Map astock2 mainline & risk alerts
    news_stk = {str(x["code6"]).zfill(6): x for x in news.get("core_linked_stocks", [])}
    risk_map = {str(x["code6"]).zfill(6): x.get("reason", "风险警报") for x in news.get("risk_alerts", [])}
    tape = load_latest_tape(list(by_code.keys()))

    live_px = {}
    if args.live and by_code:
        import astock_data_layer as adl
        live_px = adl.get_batch_prices(list(by_code.keys())) or {}

    items = []
    for c6, e in by_code.items():
        tp = tape.get(c6, {})
        ns = news_stk.get(c6, {})
        tags = []
        if tp.get("is_zt"): tags.append(f"昨{tp.get('streak',1)}连板")
        elif tp.get("is_zb") and tp.get("ret", 0) > 0: tags.append("昨炸板收红")
        elif tp.get("max_stk20", 0) >= 3: tags.append(f"断板老龙(20日最高{tp['max_stk20']}板)")
        if tp.get("zdjk"): tags.append("重点监控红灯")
        if tp.get("reg_let", 0) > 0: tags.append("近10日发函")
        if ns.get("strong_catalyst"): tags.append(f"主线强催化:{ns.get('theme','')}")
        elif ns.get("theme"): tags.append(f"主线:{ns.get('theme','')}")
        if c6 in risk_map: tags.append(f"避雷:{risk_map[c6][:18]}")
        gap_pct = None
        if c6 in live_px and live_px[c6].get("pre_close"):
            op = live_px[c6].get("open") or live_px[c6].get("price") or 0
            pc = live_px[c6]["pre_close"]
            if op > 0 and pc > 0:
                gap_pct = round((op / pc - 1.0) * 100.0, 2)
        items.append({
            "c6": c6, "name": e["name"], "n_kol": len(e["kols"]), "kols": e["kols"],
            "n_plan": e["plans"], "theme": ns.get("theme", ""), "strong_cat": bool(ns.get("strong_catalyst")),
            "risk_alert": risk_map.get(c6, ""), "amt_yi": round(tp.get("amt_yi", 0.0), 1),
            "real_turn": round(tp.get("real_turn", 0.0), 1), "prev_ret_pct": round(tp.get("ret", 0.0) * 100, 2),
            "gap_pct": gap_pct, "tags": tags,
        })
    items.sort(key=lambda x: (-x["n_kol"], -int(x["strong_cat"]), -x["amt_yi"]))
    card = {
        "target_buy_d": tgb.get("target_buy_d", ""), "news_date": news.get("date", ""),
        "news_summary": news.get("one_paragraph_summary_cn", ""),
        "top_themes": [t["theme_name"] for t in news.get("mainline_themes", [])[:5]],
        "core4_post_status": tgb.get("core4_post_status", {}),
        "items": items,
    }
    OUT_CARD.write_text(json.dumps(card, ensure_ascii=False, indent=2))
    print(f"=== TGB Core-4 x astock2 主线融合盘前卡 (buy_d={card['target_buy_d']} | news={card['news_date']}) ===")
    print("主线前5:", " / ".join(card["top_themes"]))
    print(f"Core-4 点名共 {len(items)} 只 | >=2人共振 {sum(x['n_kol']>=2 for x in items)} 只:")
    for x in items[:15]:
        gstr = f" gap={x['gap_pct']:+.2f}%" if x["gap_pct"] is not None else ""
        print(f"  {x['c6']} {x['name']:6s} | {x['n_kol']}人({','.join(x['kols'])}) | 额{x['amt_yi']:5.1f}亿 昨{x['prev_ret_pct']:+5.1f}%{gstr} | {' / '.join(x['tags'])}")

if __name__ == "__main__":
    main()
