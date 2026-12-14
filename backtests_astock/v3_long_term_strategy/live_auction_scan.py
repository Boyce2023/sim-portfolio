#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""L5.4 长线策略 常驻 Mon-Fri 09:25 实时集合竞价扫描脚本（L54_POL_HYB_POLPURE_15D 单仓 100% + 2026-2027 节假日门）."""
import argparse, csv, datetime, json, os, subprocess, sys, time, urllib.request
from decimal import Decimal, ROUND_HALF_UP
from zoneinfo import ZoneInfo

for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TZ_CST = ZoneInfo("Asia/Shanghai")
ROOT = "/Users/huaichuaibeimeng/claude-projects"
DIR = os.path.join(ROOT, "sim-portfolio/backtests_astock/v3_long_term_strategy")
SCRIPTS_DIR = os.path.join(ROOT, "sim-portfolio/scripts")
for _p in (DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
from _atomic_io import atomic_write_text
from cn_trading_calendar import is_cn_trading_day
from l46_rules import CONS_SW1_L47, compute_a1c_0925_ranks, load_full_market_0925_for_a1c, score_a1c_candidates, verify_catalog_factor_coverage
from l53_track_guard import check_0925_nonpol_miss2_veto
import mainline_news_helper as mnh
REPORT_PATH = os.path.join(DIR, "latest_eod_report.json")
CSV_DEFAULT = os.path.join(DIR, "monday_20261130_all42_policy_v3.csv")
OUT_PATH = os.path.join(DIR, "latest_0925_result.txt")
FS_REPLY = "/Users/huaichuaibeimeng/.claude/session-remote/fs-reply.sh"
INBOX_PATH = "/Users/huaichuaibeimeng/.claude/session-inbox/astock2.jsonl"
LOG_DIR = "/Users/huaichuaibeimeng/.claude/nexus/logs"


def is_20cm(code: str) -> bool:
    return str(code).zfill(6).startswith(("300", "301", "688", "689"))


def _calc_limit_prices(prev_close: float, code: str, name: str = "", trade_date: str = "") -> tuple[float, float]:
    """Exact A-share tick-rounded limit-up / limit-down prices using Decimal ROUND_HALF_UP."""
    pc = Decimal(str(round(float(prev_close), 4)))
    c6 = str(code).zfill(6)
    nm = str(name or "").strip().upper()
    td = str(trade_date or datetime.datetime.now(TZ_CST).strftime("%Y-%m-%d"))[:10]
    if is_20cm(c6):
        up_m, dn_m = Decimal("1.20"), Decimal("0.80")
    elif nm.startswith(("ST", "*ST", "S*ST", "SST")) and td < "2026-07-06":
        up_m, dn_m = Decimal("1.05"), Decimal("0.95")
    else:
        up_m, dn_m = Decimal("1.10"), Decimal("0.90")
    zt_px = float((pc * up_m).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    dt_px = float((pc * dn_m).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return zt_px, dt_px


def _safe_f(val) -> float | None:
    try:
        v = float(val)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def _fetch_qt_rich_quotes(codes: list[str], amt20_map: dict[str, float] | None = None) -> dict[str, dict]:
    """Direct qt.gtimg.cn batch query returning full 09:25 fields (open, prev_close, open_gap_pct, turnover, turnover_rate, volume, volume_ratio)."""
    if not codes:
        return {}
    out: dict[str, dict] = {}
    failed_chunks: list[str] = []
    for i in range(0, len(codes), 200):
        chunk = [str(c).zfill(6) for c in codes[i:i + 200]]
        q_str = ",".join(("sh" if c[0] == "6" else ("bj" if c.startswith(("4", "8", "92")) else "sz")) + c for c in chunk)
        raw = ""
        last_exc = None
        for _try in range(2):
            try:
                raw = _DIRECT_OPENER.open(f"http://qt.gtimg.cn/q={q_str}", timeout=8).read().decode("gbk", errors="ignore")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
        if last_exc is not None:
            failed_chunks.append(f"chunk_{i}:{str(last_exc)[:80]}")
            print(f"[09:25-QT-ERR] chunk {i}..{i+len(chunk)} failed: {last_exc}")
            continue
        for line in raw.strip().split(";"):
            if "~" not in line:
                continue
            f = line.split("~")
            if len(f) < 46 or not f[2]:
                continue
            c = str(f[2]).strip().zfill(6)
            px = _safe_f(f[3])
            prev_c = _safe_f(f[4])
            open_p = _safe_f(f[5])
            vol = _safe_f(f[6])
            amt_wan = _safe_f(f[37])
            turn_pct = _safe_f(f[38])
            vr = _safe_f(f[49]) if len(f) > 49 and f[49] else None
            turn_yi = round((amt_wan or 0.0) / 10000.0, 4) if amt_wan is not None else None
            gap_pct = round((open_p / prev_c - 1.0) * 100.0, 2) if (open_p and open_p > 0 and prev_c and prev_c > 0) else None
            if vr is None and turn_yi is not None and amt20_map and amt20_map.get(c, 0.0) > 0:
                vr = round(turn_yi / amt20_map[c], 4)
            out[c] = {
                "code": c, "name": f[1], "price": px, "prev_close": prev_c,
                "open": open_p, "open_gap_pct": gap_pct,
                "volume": vol, "turnover": turn_yi, "turnover_rate": turn_pct,
                "volume_ratio": vr, "source": "tencent_qt",
                "quote_date": (str(f[30]).strip()[:8] if len(f) > 30 and f[30] else ""),
                "fetch_failed": bool(failed_chunks),
            }
    if failed_chunks:
        out["__fetch_errors__"] = {"errors": failed_chunks}
    return out


def _fetch_mkt_open_yizi_cnt() -> tuple[float, dict]:
    """Fetch full-market 09:25 open limit-up count (`t1o_m4_mkt_yizi`) via Tencent batch (~1.1s)."""
    uni_path = os.path.join(ROOT, "sim-portfolio/data/cn_hk_price_db/universe_codes.json")
    if not os.path.exists(uni_path):
        return 8.0, {"ok": False, "reason": "missing_universe_codes", "count": 8.0}
    try:
        u = json.load(open(uni_path, encoding="utf-8"))
        all_codes = [str(c).zfill(6) for c in (u.get("codes") or []) if not str(c).zfill(6).startswith(("4", "8", "92"))]
    except Exception as e:
        return 8.0, {"ok": False, "reason": f"load_uni_err:{e}", "count": 8.0}
    cnt, valid_open = 0, 0
    for i in range(0, len(all_codes), 450):
        chunk = all_codes[i:i + 450]
        q_str = ",".join(("sh" if c[0] == "6" else "sz") + c for c in chunk)
        try:
            raw = _DIRECT_OPENER.open(f"http://qt.gtimg.cn/q={q_str}", timeout=8).read().decode("gbk", errors="ignore")
        except Exception:
            continue
        for line in raw.strip().split(";"):
            if "~" not in line:
                continue
            f = line.split("~")
            if len(f) < 10 or not f[2]:
                continue
            c = str(f[2]).strip().zfill(6)
            nm = str(f[1] or "")
            if "ST" in nm.upper() or "退" in nm:
                continue
            prev_c = _safe_f(f[4])
            open_p = _safe_f(f[5])
            if open_p and prev_c and open_p > 0 and prev_c > 0:
                valid_open += 1
                lim = 0.20 if is_20cm(c) else 0.10
                if (open_p / prev_c - 1.0) >= lim - 0.003:
                    cnt += 1
    if valid_open < 3500:
        return 8.0, {"ok": False, "reason": f"low_coverage:{valid_open}", "count": 8.0}
    return float(cnt), {"ok": True, "valid_open": valid_open, "count": float(cnt)}


def fetch_fresh_quotes(
    codes: list[str], close_map: dict[str, float], dry_run: bool,
    amt20_map: dict[str, float] | None = None, preloaded_quotes: dict[str, dict] | None = None,
    today_ymd: str = "",
) -> tuple[dict, bool]:
    if not codes:
        return {}, True
    quotes, fresh_ok = {}, False
    min_need = max(1, min(20, len(close_map) // 2)) if close_map else 1
    for attempt in range(1 if dry_run else 4):
        quotes = {c: dict(preloaded_quotes[c]) for c in codes if preloaded_quotes and c in preloaded_quotes}
        need_rich = [
            c for c in codes
            if not quotes.get(c)
            or quotes[c].get("open") is None
            or quotes[c].get("prev_close") is None
            or quotes[c].get("volume") is None
        ]
        if need_rich:
            qt_rich = _fetch_qt_rich_quotes(need_rich, amt20_map=amt20_map)
            for c, qr in qt_rich.items():
                if str(c).startswith("__"):
                    quotes[c] = dict(qr) if isinstance(qr, dict) else qr
                    continue
                cur = dict(quotes.get(c) or {})
                for fld in ("open", "prev_close", "price", "open_gap_pct", "volume", "turnover", "turnover_rate", "volume_ratio", "quote_date"):
                    if cur.get(fld) is None and qr.get(fld) is not None:
                        cur[fld] = qr[fld]
                cur.setdefault("code", c)
                cur.setdefault("name", qr.get("name", c))
                if not cur.get("source") or cur.get("source") == "tencent":
                    cur["source"] = qr.get("source", "tencent_qt")
                quotes[c] = cur
        for c, q in quotes.items():
            if str(c).startswith("__") or (not isinstance(q, dict)):
                continue
            if q.get("open_gap_pct") is None:
                op = float(q.get("open") or 0.0)
                pc = float(q.get("prev_close") or close_map.get(c) or 0.0)
                if op > 0 and pc > 0:
                    q["open_gap_pct"] = round((op / pc - 1.0) * 100.0, 2)
        fresh, opened = 0, 0
        for c, c_prev in close_map.items():
            q = quotes.get(c)
            if not q:
                continue
            if float(q.get("open") or 0.0) > 0:
                opened += 1
            pclose = float(q.get("prev_close") or 0.0)
            q_dt = str(q.get("quote_date") or "").strip()[:8]
            date_ok = (not today_ymd) or dry_run or (not q_dt) or (q_dt == today_ymd)
            if date_ok and pclose > 0 and c_prev > 0 and abs(pclose - c_prev) / c_prev < 0.025:
                fresh += 1
        fresh_ok = (fresh >= min_need) and (opened >= 1)
        if dry_run or fresh_ok:
            break
        if attempt < 3:
            time.sleep(3)
    return quotes, fresh_ok


def _zsxq_tag_str(code: str, zsxq_shadow: dict, fallback_tags: list[str] | None = None) -> str:
    by_code = zsxq_shadow.get("by_code") or {}
    hit = by_code.get(str(code).zfill(6))
    tags = (hit.get("tags") if hit else None) or fallback_tags or []
    return f" [ZSXQ+:{'+'.join(tags)}]" if tags else ""


def _zsxq_summary_line(zsxq_shadow: dict) -> str:
    if not zsxq_shadow:
        return "【ZSXQ+ 影子(0权重)】未加载。"
    st = str(zsxq_shadow.get("status") or "UNKNOWN")
    if st == "OK":
        hits = zsxq_shadow.get("hits") or []
        cnt = int(zsxq_shadow.get("hit_count", len(hits)))
        top_s = "、".join(f"{h['name']}({'/'.join(h['tags'])})" for h in hits[:4]) if hits else "无涨价/断供命中"
        cache_s = "缓存" if zsxq_shadow.get("from_cache") else "实时"
        return f"【ZSXQ+ 影子(0权重/{cache_s})】第1页{zsxq_shadow.get('topic_count', 0)}条，命中 {cnt} 只（{top_s}）。"
    return f"【ZSXQ+ 影子(0权重)】状态={st}（{zsxq_shadow.get('reason', '仅08:40早盘读取')}）。"


def _indep_summary_line(rep: dict) -> str:
    ind = rep.get("independent_strategies") or {}
    ver = str(rep.get("strategy_version") or "L4.1")
    if ver in ("L4.1", "L4.5") or any(k in ind for k in ("POL", "US", "SG", "PB", "ROT")):
        brs = ("POL", "US", "SG", "PB") if ver in ("L5.0", "L5.1", "L5.2", "L5.3", "L5.4") else ("POL", "US", "SG", "PB", "ROT")
        segs = []
        for k in brs:
            d = ind.get(k) or {}
            top1 = d.get("top1") or {}
            t1_s = f"#1 {top1.get('name', '-')}({float(top1.get('score', 0)):.2f}分)" if top1 else "无候选"
            m1_s = f",M1拦{d.get('n_m1_blocked', 0)}" if (k == "POL" and d.get("n_m1_blocked", 0) > 0) else ""
            segs.append(f"{k}(入围{d.get('n_eligible', 0)},过线{d.get('n_passed', 0)}{m1_s},{t1_s})")
        if ver in ("L5.0", "L5.1", "L5.2", "L5.3", "L5.4"):
            l5s = rep.get("l50_summary") or {}
            l53s = rep.get("l53_summary") or {}
            l54s = rep.get("l54_filler_summary") or {}
            lw = l5s.get("pol_lone_wolf_blocked") or []
            v1 = l5s.get("nonpol_vol1d_blocked") or []
            lw_s = f" | POL独苗拦{len(lw)}只" if lw else ""
            v1_s = f" | 首爆量拦{len(v1)}只" if v1 else ""
            m2_s = " | L5.3掉队老龙拦1只" if l53s.get("nonpol_miss2_veto") else ""
            t4_s = f" | POL_T4降权{len(l53s.get('pol_t4_penalized') or [])}只" if l53s.get("pol_t4_penalized") else ""
            fl_s = f" | L5.4补位{l54s.get('n_passed', 0)}只" if ver == "L5.4" else ""
            return f"【{ver} 四路主线(无ROT)】" + " | ".join(segs) + lw_s + v1_s + m2_s + t4_s + fl_s + "。"
        tag = ver if ver in ("L4.5", "L4.6", "L4.6.1", "L4.7", "L4.8") else "L4.1"
        return f"【{tag} 五路嵌套】" + " | ".join(segs) + "。"
    if not ind:
        gates = rep.get("macro_gates") or {}
        return (
            f"【四策略独立状态】政策V3(open={gates.get('S1', {}).get('gate_open')}) | "
            f"轮动V3(open={gates.get('S2', {}).get('gate_open')}) | "
            f"主升浪V3(open={gates.get('S3', {}).get('gate_open')}) | "
            f"美股映射V3(open={gates.get('S4', {}).get('gate_open')})。"
        )
    segs = []
    for k in ("S1", "S2", "S3", "S4"):
        d = ind.get(k) or {}
        top1 = d.get("top1") or {}
        t1_s = f"#1 {top1.get('name', '-')}({top1.get('score', 0)}分)" if top1 else "无候选"
        kick_s = f"/踢{d.get('n_s5a_filtered_passed', 0)}" if k in ("S1", "S2", "S3") else "/补位"
        segs.append(f"{d.get('strategy_cn', k)}(open={d.get('gate_open')},过线{d.get('n_passed', 0)}{kick_s},{t1_s})")
    s5a_f = (rep.get("s5a_strict_filter") or {}).get("passed_kicked") or []
    kick_line = ""
    if s5a_f:
        ks = "、".join(f"{x.get('strategy_cn')}#{x.get('orig_rank')} {x.get('code')}{x.get('name')}" for x in s5a_f[:5])
        kick_line = f"【s5a_strict避雷剔除】{ks}。"
    return "【四策略独立】" + " | ".join(segs) + "。" + kick_line


def pick_0925_slot(
    cands: list[dict], quotes: dict,
    l53_enabled: bool = False, l53_mkt_amt_yi: float = 0.0,
    l53_mkt_amt_ge: float = 13000.0, l53_miss_ge: int = 2,
    trade_date: str = "",
) -> tuple[dict | None, list[tuple], list[tuple], dict]:
    """Select 09:25 buy candidate with strict open_px>0, Decimal ROUND_HALF_UP limits, top1 quote-miss fail-closed, and post-skip L5.3 re-check."""
    picked, skipped, deferred = None, [], []
    meta: dict = {
        "red_fault": False, "fault_reason": "", "quote_missing_top1": "",
        "l53_0925_veto": False, "l53_0925_blocked": None,
    }
    ordered = sorted(cands, key=lambda x: int(x["rank"]))
    for idx, r in enumerate(ordered):
        code, name, rank = str(r["code"]).zfill(6), str(r["name"]), int(r["rank"])
        hi_cap = float(r.get("sweet_hi_pct", r["ban_cap_pct"]))
        lo_cap = float(r.get("sweet_lo_pct", -3.0))
        c_prev = float(r["close_raw"])
        q = quotes.get(code)
        if not q:
            if idx == 0:
                meta["red_fault"] = True
                meta["fault_reason"] = f"RED_SCAN_FAULT: buys[0] {code} {name} 行情缺失，阻断顺延"
                meta["quote_missing_top1"] = f"{code} {name}"
                skipped.append((rank, code, name, "RED_SCAN_FAULT:无行情阻断顺延"))
                return None, skipped, deferred, meta
            skipped.append((rank, code, name, "无行情"))
            continue
        open_px = float(q.get("open") or 0.0)
        prev_px = float(q.get("prev_close") or 0.0)
        base = prev_px if prev_px > 0 else c_prev
        if base <= 0:
            if idx == 0:
                meta["red_fault"] = True
                meta["fault_reason"] = f"RED_SCAN_FAULT: buys[0] {code} {name} 昨收缺失，阻断顺延"
                meta["quote_missing_top1"] = f"{code} {name} (base<=0)"
                skipped.append((rank, code, name, "RED_SCAN_FAULT:昨收缺失"))
                return None, skipped, deferred, meta
            skipped.append((rank, code, name, "昨收无效"))
            continue
        if open_px <= 0:
            skipped.append((rank, code, name, "停牌或无开盘成交"))
            continue
        zt_px, dt_px = _calc_limit_prices(base, code, name, trade_date=trade_date)
        gap = (open_px / base - 1.0) * 100.0
        if open_px >= zt_px - 1e-6:
            skipped.append((rank, code, name, f"一字涨停({gap:+.2f}%,封板{zt_px:.2f})"))
            continue
        if open_px <= dt_px + 1e-6:
            skipped.append((rank, code, name, f"一字跌停({gap:+.2f}%,跌停{dt_px:.2f})"))
            continue
        if gap > hi_cap + 1e-6:
            skipped.append((rank, code, name, f"超+{hi_cap:.1f}%上限({gap:+.2f}%)"))
            continue
        if gap < lo_cap - 1e-6:
            rsn = f"深水低开({gap:+.2f}%<{lo_cap:+.1f}%)"
            skipped.append((rank, code, name, rsn))
            deferred.append((rank, code, name, gap, open_px, rsn))
            continue

        if l53_enabled:
            vetoed, blk = check_0925_nonpol_miss2_veto(
                r, mkt_amt_yi=l53_mkt_amt_yi, mkt_amt_ge=l53_mkt_amt_ge, miss_ge=l53_miss_ge, enabled=True,
            )
            if vetoed:
                if isinstance(blk, dict) and blk.get("red_fault"):
                    meta["red_fault"] = True
                    meta["fault_reason"] = str(blk.get("fault_reason") or "RED_SCAN_FAULT: L5.3 09:25 缺失风控字段")
                    skipped.append((rank, code, name, meta["fault_reason"]))
                    return None, skipped, deferred, meta
                meta["l53_0925_veto"] = True
                meta["l53_0925_blocked"] = blk
                skipped.append((rank, code, name, f"L5.3_0925掉队老龙拦截(miss={blk['miss_streak']},整日CASH)"))
                return None, skipped, deferred, meta

        picked = {
            "slot": r.get("slot", "slot1"), "strat": r["strat"], "strategy_cn": r["strategy_cn"], "rank": rank, "code": code,
            "ticker": r["ticker"], "name": name, "score": r["score"], "px": round(open_px, 2), "base": round(base, 2),
            "zt_px": zt_px, "dt_px": dt_px,
            "gap": round(gap, 2), "cap": hi_cap, "lo_cap": lo_cap, "ban_px": r["ban_px"], "source": q.get("source", ""),
            "tier": r.get("tier"), "a1c_flag": r.get("a1c_flag"), "non_dead": r.get("non_dead"), "best_comp_rk": r.get("best_comp_rk"),
            "wave_elo_miss_streak": r.get("wave_elo_miss_streak"), "mainline_core_tier": r.get("mainline_core_tier"),
            "zsxq_tags": r.get("zsxq_tags") or [],
        }
        break
    return picked, skipped, deferred, meta


def _pick_for_slot(cands: list[dict], quotes: dict) -> tuple[dict | None, list[tuple], list[tuple]]:
    picked, skipped, deferred, _ = pick_0925_slot(cands, quotes, l53_enabled=False)
    return picked, skipped, deferred


def _format_hold_advisory(adv: dict, zsxq_shadow: dict, quotes: dict) -> str:
    c6 = str(adv.get("code") or "").zfill(6)
    zt = _zsxq_tag_str(c6, zsxq_shadow, adv.get("zsxq_tags"))
    q = quotes.get(c6) or {}
    live_px = float(q.get("open") or q.get("price") or 0.0)
    live_s = ""
    if live_px > 0 and float(adv.get("entry_px") or 0) > 0:
        live_ret = (live_px / float(adv["entry_px"]) - 1.0) * 100.0
        live_s = f"，实时价 {live_px:.2f}({live_ret:+.2f}%)"
    return (
        f"单仓100%持仓【{adv['strategy_cn']} {adv['code']} {adv['name']}】"
        f"第 {adv['hold_days']} 天，入场 {adv['entry_px']:.2f} -> 上日收 {adv['close_raw']:.2f}({adv['cur_ret_pct']:+.2f}%){live_s}，"
        f"持仓最高 {adv['peak_h_pct']:+.2f}% / 最大浮亏 {adv['max_loss_pct']:+.2f}%，"
        f"{adv['advisory_text']}{zt}。"
    )


def _rescore_s4_watch_0925(
    s4_watch: list[dict], quotes: dict, today_cst: str, dry_run: bool,
) -> tuple[list[dict], dict]:
    """Complete exact Wave 2B S4 Stage2B scoring at 09:25 (t1o_m4_mkt_yizi + t1o_us_drop_x_low_open + t1o_us_1d_ret)."""
    import v34_stage2b_feed as s2b

    mkt_yizi, yizi_meta = _fetch_mkt_open_yizi_cnt()
    us_ctx = None
    try:
        us_ctx = s2b.load_us_s4_thermometer_ctx(cutoff=today_cst, allow_live_fetch=(not dry_run))
    except Exception:
        us_ctx = None

    passed: list[dict] = []
    rejected: list[dict] = []
    for r in s4_watch:
        bd = dict(r.get("breakdown") or {})
        code = str(r.get("code") or "").zfill(6)
        eod_sc = float(bd.get("eod_score", r.get("score") or 0.0))
        q = quotes.get(code) or {}
        open_px = float(q.get("open") or q.get("price") or 0.0)
        prev_px = float(q.get("prev_close") or r.get("close_raw") or 0.0)
        g1 = (open_px / prev_px - 1.0) if (open_px > 0 and prev_px > 0) else float("nan")

        us_sec = str(bd.get("us_sec") or "")
        s4_cid = int(bd.get("s4_cid", -1))
        if us_ctx is not None and (us_sec or s4_cid >= 0):
            u1, drop3, us_dt, _, _ = s2b.query_us_s4_t1o(us_ctx, us_sec, s4_cid, today_cst)
        else:
            u1 = float(bd["t1o_us_1d_ret"]) if bd.get("t1o_us_1d_ret") is not None else 0.0
            drop3 = float(bd.get("t1o_us_drop_lt3") or 0.0)
            us_dt = str(bd.get("us_t1o_date") or "")

        udx = drop3 * float(g1 < -0.01) if (g1 == g1) else 0.0
        t1o_adj, t1o_parts = s2b.score_s4_stage2b_t1o_terms(mkt_yizi, udx, u1)
        final_sc = round(eod_sc + t1o_adj, 4)

        row_new = dict(r)
        row_new["score"] = final_sc
        row_new["thr"] = 118
        row_new["excess"] = round(final_sc - s2b.S4_STAGE2B_THR, 4)
        row_new["passed"] = bool(final_sc >= s2b.S4_STAGE2B_THR)
        row_new["breakdown"] = {
            **bd, "s4_stage": "LIVE_0925_STAGE2B",
            "t1o_m4_mkt_yizi": mkt_yizi, "t1o_us_drop_lt3": drop3,
            "t1o_us_drop_x_low_open": udx, "t1o_us_1d_ret": round(float(u1), 6) if (u1 == u1) else 0.0,
            "us_t1o_date": us_dt, **t1o_parts,
        }
        if row_new["passed"]:
            passed.append(row_new)
        else:
            rejected.append({"code": code, "name": r.get("name"), "eod_score": eod_sc, "final_score": final_sc})

    passed.sort(key=lambda x: (-float(x["score"]), int((x.get("breakdown") or {}).get("orig_j", x.get("rank", 999)))))
    for rk, row in enumerate(passed, 1):
        row["rank"] = rk
    meta = {
        "mkt_yizi": mkt_yizi, "yizi_meta": yizi_meta,
        "n_watch": len(s4_watch), "n_passed": len(passed), "rejected": rejected[:5],
    }
    return passed, meta


def scan_daily(report_path: str, args) -> tuple[str | None, dict]:
    if not os.path.exists(report_path):
        print("[09:25] latest_eod_report.json missing, skip silently.")
        return None, {}
    with open(report_path, encoding="utf-8") as f:
        rep = json.load(f)
    now_dt = datetime.datetime.now(TZ_CST)
    today_cst = now_dt.strftime("%Y-%m-%d")
    as_of = str(rep.get("as_of_date") or "")
    buys = rep.get("pending_buys") or []
    sells = rep.get("pending_sells") or []
    upgrades = rep.get("pending_upgrades") or []
    yields = rep.get("pending_yields") or []
    s4_watch_eligible = bool(rep.get("s4_watch_eligible"))
    s4_watch_cands = rep.get("s4_watch_cands") or []
    advisories = rep.get("hold_advisories") or []
    zsxq_shadow = rep.get("zsxq_shadow") or {}
    has_review_due = any(a.get("review_due") for a in advisories)
    eod_red_fault = (rep.get("status") == "RED_SCAN_FAULT") or bool(rep.get("critical_feed_errors"))
    if eod_red_fault:
        buys = []
        upgrades = []
        yields = []
        s4_watch_cands = []

    if (not args.force) and (not args.dry_run) and (not is_cn_trading_day(today_cst)):
        print(f"[09:25] non-trading day / CN holiday ({today_cst}), skip cleanly.")
        return None, {"time": now_dt.strftime("%Y/%m/%d %H:%M:%S"), "holiday_skip": True, "today_cst": today_cst}

    if (not eod_red_fault) and (not buys and not sells and not upgrades and not yields and not (s4_watch_eligible and s4_watch_cands)) and (not args.dry_run) and (not has_review_due):
        quiet_msg = f"[09:25] quiet day (as_of={as_of}, slot1={rep.get('slot1_action', 'CASH')}, no pending_buys/sells/upgrades/yields/s4_watch/review_due), exit silently."
        print(quiet_msg)
        atomic_write_text(OUT_PATH, quiet_msg + "\n" + json.dumps({"time": now_dt.strftime("%Y/%m/%d %H:%M:%S"), "as_of_date": as_of, "quiet_day": True, "slot1_action": rep.get("slot1_action", "CASH")}, ensure_ascii=False) + "\n")
        return None, {}
    if not args.force:
        if (not is_cn_trading_day(today_cst)) and (not args.dry_run):
            print(f"[09:25] non-trading day / CN holiday ({today_cst}), skip.")
            return None, {}
        if (not args.dry_run) and (not as_of or as_of >= today_cst):
            print(f"[09:25] stale/same-day report (as_of={as_of} vs {today_cst}), skip silently.")
            return None, {}
        age_d = (now_dt.date() - datetime.date.fromisoformat(as_of)).days
        if age_d > 12:
            print(f"[09:25] report too old ({age_d}d > 12d), skip silently.")
            return None, {}

    flag_path = os.path.join(LOG_DIR, f"v3_0925_{today_cst}.done")
    if args.notify and not args.dry_run and not args.force and os.path.exists(flag_path):
        print("[09:25] already notified today, skip.")
        return None, {}
    if args.wait_sec > 0 and not args.dry_run:
        time.sleep(args.wait_sec)

    upg_codes, upg_cmap = [], {}
    for u in upgrades:
        upg_codes.append(str(u["old_code"]))
        upg_cmap[str(u["old_code"])] = float(u["old_close_raw"])
        for rc in u.get("candidates") or []:
            upg_codes.append(str(rc["code"]))
            upg_cmap[str(rc["code"])] = float(rc["close_raw"])
    yield_codes, yield_cmap, yield_all_cands = [], {}, []
    for y in yields:
        oc6 = str(y["old_code"]).zfill(6)
        yield_codes.append(oc6)
        yield_cmap[oc6] = float(y.get("old_close_raw") or y.get("old_entry_px") or 0.0)
        for rc in y.get("candidates") or []:
            rc6 = str(rc["code"]).zfill(6)
            yield_codes.append(rc6)
            yield_cmap[rc6] = float(rc["close_raw"])
            yield_all_cands.append(rc)
    s4_codes = [str(r["code"]) for r in s4_watch_cands] if s4_watch_eligible else []
    s4_cmap = {str(r["code"]): float(r["close_raw"]) for r in s4_watch_cands} if s4_watch_eligible else {}
    amt20_map = {str(r["code"]): float((r.get("breakdown") or {}).get("amt20_yi") or 0.0) for r in (buys + s4_watch_cands + yield_all_cands)}
    adv_codes = [str(a["code"]) for a in advisories]
    adv_cmap = {str(a["code"]): float(a["close_raw"]) for a in advisories}
    is_l46 = (rep.get("strategy_version") in ("L4.6", "L4.6.1", "L4.7", "L4.8", "L5.0", "L5.1", "L5.2", "L5.3", "L5.4"))
    is_l45 = (rep.get("strategy_version") in ("L4.5", "L4.6", "L4.6.1", "L4.7", "L4.8", "L5.0", "L5.1", "L5.2", "L5.3", "L5.4"))
    is_l41 = (rep.get("strategy_version") == "L4.1")
    if rep.get("strategy_version") in ("L5.0", "L5.1", "L5.2", "L5.3", "L5.4") and buys:
        buys = [b for b in buys if str(b.get("branch") or "") != "ROT"]
    is_filler_buy_day = bool(buys and (buys[0].get("is_filler") or str(buys[0].get("branch") or "") == "L6_POL_PURE"))
    a1c_ctx = rep.get("l45_a1c_ctx") if is_l45 else None
    preloaded_q: dict[str, dict] | None = None
    a1c_src_meta: dict | None = None
    l45_0925_preview: list[dict] = []
    today_ymd = today_cst.replace("-", "")
    if is_l45 and a1c_ctx and (buys or yield_all_cands or args.dry_run):
        op_a, pv_a, vl_a, preloaded_q, a1c_src_meta = load_full_market_0925_for_a1c(a1c_ctx, today_ymd, allow_tencent_fallback=True)
        a1c_ranks = compute_a1c_0925_ranks(a1c_ctx, op_a, pv_a, vl_a)
        if buys and (not buys[0].get("is_t2_catchup")) and (not is_filler_buy_day):
            buys, _ = score_a1c_candidates(buys, a1c_ctx, a1c_ranks)
            if rep.get("strategy_version") in ("L4.7", "L4.8") and buys and str(buys[0].get("branch")) == "ROT" and str(buys[0].get("sw1") or "") in CONS_SW1_L47:
                buys = []
        for y in yields:
            if y.get("candidates"):
                y["candidates"], _ = score_a1c_candidates(y["candidates"], a1c_ctx, a1c_ranks)
        top_l45 = [r for r in (((rep.get("top_candidates") or {}).get("L46") or (rep.get("top_candidates") or {}).get("L45")) or []) if r.get("passed")]
        if top_l45:
            prev_ranked, _ = score_a1c_candidates(top_l45, a1c_ctx, a1c_ranks)
            for pr in prev_ranked[:5]:
                qpr = (preloaded_q or {}).get(str(pr["code"]).zfill(6)) or {}
                l45_0925_preview.append({
                    "rank": pr["rank"], "ticker": pr["ticker"], "name": pr["name"], "branch": pr["branch"],
                    "score": pr["score"], "tier": pr["tier"], "a1c_flag": pr["a1c_flag"],
                    "non_dead": pr["non_dead"], "best_comp_rk": pr["best_comp_rk"],
                    "open_gap_pct": qpr.get("open_gap_pct"), "open": qpr.get("open"),
                })

    codes = list(dict.fromkeys([str(r["code"]) for r in buys + sells] + upg_codes + yield_codes + s4_codes + adv_codes))
    close_map = {**adv_cmap, **upg_cmap, **yield_cmap, **s4_cmap, **{str(r["code"]): float(r["close_raw"]) for r in buys + sells}}
    quotes, fresh_ok = fetch_fresh_quotes(codes, close_map, dry_run=args.dry_run, amt20_map=amt20_map, preloaded_quotes=preloaded_q, today_ymd=today_ymd)
    fetch_errs = (quotes.get("__fetch_errors__") or {}).get("errors") or []
    if (not args.dry_run) and (not args.force) and (not fresh_ok) and (not eod_red_fault) and (not fetch_errs):
        print("[09:25] stale prev_close or market closed (holiday/lag), skip Feishu push.")
        return None, {"time": now_dt.strftime("%Y/%m/%d %H:%M:%S"), "stale_skip": True}

    s4_0925_meta: dict | None = None
    if (not is_l41) and (not is_l45) and s4_watch_eligible and s4_watch_cands and (not sells) and (not upgrades):
        buys, s4_0925_meta = _rescore_s4_watch_0925(s4_watch_cands, quotes, today_cst, dry_run=args.dry_run)

    raw_news, _news_load_st = mnh.load_news_catalyst_raw()
    news_cands_top3 = buys[:3] if buys else (yields[0].get("candidates") or [])[:3] if yields else []
    if raw_news is not None:
        news_brief = mnh.build_mainline_news_brief(
            as_of_date=today_cst,
            pending_top3=news_cands_top3,
            hold_positions=advisories,
        )
    elif isinstance(rep.get("mainline_news_brief"), dict):
        news_brief = dict(rep.get("mainline_news_brief") or {})
    else:
        news_brief = mnh.build_mainline_news_brief(as_of_date=today_cst)

    parts, slot_res = [], {}
    sell_by_slot = {s["slot"]: s for s in sells}
    upg_by_slot = {u["slot"]: u for u in upgrades}
    yield_by_slot = {y["slot"]: y for y in yields}
    buy_by_slot = {}
    for b in buys:
        buy_by_slot.setdefault(b.get("slot", "slot1"), []).append(b)

    sk = "slot1"
    pick_meta: dict = {"red_fault": False, "fault_reason": "", "quote_missing_top1": "", "l53_0925_veto": False, "l53_0925_blocked": None}
    if sk in sell_by_slot:
        sr = sell_by_slot[sk]
        sig_t = str(sr.get("signal_type") or "HARD_RISK_ALERT")
        sc6 = str(sr["code"]).zfill(6)
        q = quotes.get(sc6) or quotes.get(str(sr["code"])) or {}
        open_px = float(q.get("open") or 0.0)
        base = float(q.get("prev_close") or sr["close_raw"] or 0.0)
        zt_s = _zsxq_tag_str(sr["code"], zsxq_shadow)
        ver_lbl = str(rep.get("strategy_version") or "L4.6.1") if is_l46 else ("L4.5" if is_l45 else "L4.1")
        lbl = "硬风控撤离预警 HARD_RISK_ALERT" if sig_t == "HARD_RISK_ALERT" else f"{ver_lbl} 卖出信号 {sig_t}"
        if not q:
            gap = 0.0
            px_txt = "行情缺失(RED_QUOTE_MISSING)"
            dt_locked = False
            sell_state = "QUOTE_MISSING"
        elif open_px <= 0:
            gap = 0.0
            px_txt = "停牌或无开盘成交(暂停卖出)"
            dt_locked = False
            sell_state = "SUSPENDED_NO_OPEN"
        else:
            _, dt_px = _calc_limit_prices(base, sc6, str(sr.get("name") or ""), trade_date=today_cst) if base > 0 else (0.0, 0.0)
            gap = (open_px / base - 1.0) * 100.0 if base > 0 else 0.0
            dt_locked = bool(dt_px > 0 and open_px <= dt_px + 1e-6)
            px_txt = f"一字跌停封死 {gap:+.2f}%（{open_px:.2f} 元 <= 跌停价 {dt_px:.2f} 元，无法卖出）" if dt_locked else f"开盘 {gap:+.2f}%（{open_px:.2f} 元）"
            sell_state = "DT_LOCKED" if dt_locked else "SELLABLE"
        parts.append(f"【单仓100% {lbl}】{sr['code']} {sr['name']}（{sr['strategy_cn']}），{px_txt}，原因 {sr['reason']}{zt_s}。")
        slot_res[sk] = {"action": sig_t, **sr, "open_px": round(open_px, 2) if open_px > 0 else None, "open_gap": round(gap, 2), "dt_locked": dt_locked, "sell_state": sell_state}
    elif eod_red_fault:
        crit_s = ", ".join(rep.get("critical_feed_errors") or ["EOD_RED_SCAN_FAULT"])
        parts.append(f"【RED_SCAN_FAULT 红色故障告警】昨夜 EOD 扫描故障（{crit_s}），已强制阻断今日全部买单与换仓，严禁出票！")
        slot_res[sk] = {"action": "RED_SCAN_FAULT", "critical_feed_errors": rep.get("critical_feed_errors") or []}
    elif sk in upg_by_slot:
        u = upg_by_slot[sk]
        qo = quotes.get(str(u["old_code"]).zfill(6)) or quotes.get(str(u["old_code"])) or {}
        opx = float(qo.get("open") or 0.0)
        ob = float(qo.get("prev_close") or u["old_close_raw"] or 0.0)
        _, odt_px = _calc_limit_prices(ob, str(u["old_code"]), str(u.get("old_name") or ""), trade_date=today_cst) if ob > 0 else (0.0, 0.0)
        old_dt_locked = bool(opx > 0 and odt_px > 0 and opx <= odt_px + 1e-6)
        ogap = (opx / ob - 1.0) * 100.0 if (opx > 0 and ob > 0) else 0.0
        picked, skipped, deferred, pick_meta = pick_0925_slot(u["candidates"], quotes, l53_enabled=False, trade_date=today_cst)
        if old_dt_locked or opx <= 0:
            picked = None
            rsn_old = "一字跌停封死" if old_dt_locked else "停牌或无开盘成交"
            parts.append(f"【单仓100% 政策 V3 高分换股】旧持仓 {u['old_code']} {u['old_name']} {rsn_old}，放弃换股。")
        elif picked:
            dir_w = "高开" if picked["gap"] >= 0 else "低开"
            zt = _zsxq_tag_str(picked["code"], zsxq_shadow, picked.get("zsxq_tags"))
            parts.append(
                f"【单仓100% 政策 V3 高分换股（限 1 次）】卖旧 {u['old_code']} {u['old_name']}（原分 {u['old_entry_score']}，开盘 {ogap:+.2f}%/{opx:.2f} 元）"
                f"-> 买新第 {picked['rank']} 名 {picked['code']} {picked['name']}（{picked['score']} 分，{dir_w} {picked['gap']:+.2f}%/{picked['px']:.2f} 元，红线 +{picked['cap']:.0f}%）{zt}。"
            )
        else:
            parts.append(f"【单仓100% 政策 V3 高分换股】更高分新候选均超红线或深水暂缓，放弃换股继续持有 {u['old_code']} {u['old_name']}。")
        slot_res[sk] = {"action": "UPGRADE_SWITCH" if picked else "HOLD_KEEP", "old": u["old_ticker"], "picked": picked, "deferred": deferred, "skipped": skipped[:8]}
    elif sk in yield_by_slot:
        y = yield_by_slot[sk]
        old_c6 = str(y["old_code"]).zfill(6)
        old_nm = str(y.get("old_name") or old_c6)
        qo = quotes.get(old_c6) or quotes.get(str(y["old_code"])) or {}
        opx = float(qo.get("open") or 0.0)
        ob = float(qo.get("prev_close") or y.get("old_close_raw") or 0.0)
        l53_sum = rep.get("l53_summary") or {}
        l53_mkt_yi = float(l53_sum.get("mkt_amt_yi") or 0.0)
        is_l53_family = str(rep.get("strategy_version") or "") in ("L5.3", "L5.4")
        picked, skipped, deferred, pick_meta = pick_0925_slot(
            y.get("candidates") or [], quotes, l53_enabled=is_l53_family, l53_mkt_amt_yi=l53_mkt_yi, trade_date=today_cst,
        )
        if (not qo) or ob <= 0:
            picked = None
            pick_meta["red_fault"] = True
            pick_meta["fault_reason"] = pick_meta.get("fault_reason") or f"RED_SCAN_FAULT: 因果让路旧补位股 {old_c6} {old_nm} 09:25 行情/昨收缺失"
            pick_meta["quote_missing_top1"] = pick_meta.get("quote_missing_top1") or f"{old_c6} {old_nm}"
            parts.append(f"【RED_SCAN_FAULT 红色故障告警】{pick_meta['fault_reason']}。")
            slot_res[sk] = {"action": "RED_SCAN_FAULT", "old": y["old_ticker"], "picked": None, "old_sellable": False, "old_block_reason": "QUOTE_MISSING", "pick_meta": pick_meta}
        else:
            _, odt_px = _calc_limit_prices(ob, old_c6, old_nm, trade_date=today_cst)
            old_dt_locked = bool(opx > 0 and odt_px > 0 and opx <= odt_px + 1e-6)
            old_susp = bool(opx <= 0)
            ogap = (opx / ob - 1.0) * 100.0 if (opx > 0 and ob > 0) else 0.0
            if pick_meta.get("red_fault"):
                picked = None
                parts.append(f"【RED_SCAN_FAULT 红色故障告警】{pick_meta['fault_reason']}。")
                slot_res[sk] = {"action": "RED_SCAN_FAULT", "old": y["old_ticker"], "picked": None, "pick_meta": pick_meta}
            elif old_dt_locked or old_susp:
                picked = None
                rsn_old = f"一字跌停封死({ogap:+.2f}%/{opx:.2f}元<=跌停{odt_px:.2f}元)" if old_dt_locked else "停牌或无开盘成交"
                parts.append(f"【L5.4 因果让路拦截】旧补位 {old_c6} {old_nm} 09:25 {rsn_old}，无法卖出，继续持有旧补位。")
                slot_res[sk] = {
                    "action": "HOLD_KEEP", "old": y["old_ticker"], "picked": None,
                    "old_sellable": False, "old_block_reason": ("DT_LOCKED" if old_dt_locked else "SUSPENDED_NO_OPEN"),
                    "old_open_px": round(opx, 2) if opx > 0 else None, "old_dt_px": odt_px,
                    "deferred": deferred, "skipped": skipped[:8], "pick_meta": pick_meta,
                }
            elif pick_meta.get("l53_0925_veto"):
                blk = pick_meta.get("l53_0925_blocked") or {}
                picked = None
                parts.append(
                    f"【L5.4 因果让路暂缓】旧补位 {old_c6} {old_nm} 可卖（{ogap:+.2f}%/{opx:.2f}元），"
                    f"但新 L5.3 头名 {blk.get('code')} {blk.get('name')} 触发 09:25 掉队老龙空仓拦截（miss={blk.get('miss_streak')}），继续持有旧补位。"
                )
                slot_res[sk] = {
                    "action": "HOLD_KEEP", "old": y["old_ticker"], "picked": None,
                    "old_sellable": True, "old_open_px": round(opx, 2), "old_dt_px": odt_px,
                    "deferred": deferred, "skipped": skipped[:8], "pick_meta": pick_meta,
                }
            elif picked and str(picked["code"]).zfill(6) == old_c6:
                dir_w = "高开" if picked["gap"] >= 0 else "低开"
                zt = _zsxq_tag_str(picked["code"], zsxq_shadow, picked.get("zsxq_tags"))
                parts.append(
                    f"【L5.4 同股就地升级 HOLD_UPGRADE_SAME_STOCK】旧补位 {old_c6} {old_nm} 即为今日新 L5.3 主线 {picked['strat']} 第 {picked['rank']} 名"
                    f"（{float(picked['score']):.2f} 分，09:25 {dir_w} {picked['gap']:+.2f}%/{picked['px']:.2f} 元），不卖出直接就地升级为主线持仓{zt}。"
                )
                slot_res[sk] = {
                    "action": "HOLD_UPGRADE_SAME_STOCK", "old": y["old_ticker"],
                    "old_sellable": True, "old_open_px": round(opx, 2), "old_dt_px": odt_px,
                    "picked": picked, "deferred": deferred, "skipped": skipped[:8], "pick_meta": pick_meta,
                }
            elif picked:
                dir_w = "高开" if picked["gap"] >= 0 else "低开"
                zt = _zsxq_tag_str(picked["code"], zsxq_shadow, picked.get("zsxq_tags"))
                parts.append(
                    f"【L5.4 单仓100% 因果让路换仓】09:25 卖旧补位 {old_c6} {old_nm}（开盘 {ogap:+.2f}%/{opx:.2f} 元，非跌停可卖）"
                    f"-> 09:30/09:35 换买新 L5.3 主线 {picked['strat']} 第 {picked['rank']} 名 {picked['code']} {picked['name']} "
                    f"（{float(picked['score']):.2f} 分，09:25 {dir_w} {picked['gap']:+.2f}%/{picked['px']:.2f} 元，甜区 [{picked['lo_cap']:+.1f}%, +{picked['cap']:.1f}%]）{zt}。"
                )
                slot_res[sk] = {
                    "action": "CAUSAL_YIELD_SWAP", "old": y["old_ticker"],
                    "old_sellable": True, "old_open_px": round(opx, 2), "old_dt_px": odt_px,
                    "picked": picked, "deferred": deferred, "skipped": skipped[:8], "pick_meta": pick_meta,
                }
            else:
                parts.append(f"【L5.4 因果让路暂缓】旧补位 {old_c6} {old_nm} 可卖（{ogap:+.2f}%/{opx:.2f}元），但 L5.3 新候选均涨停、停牌或超甜区，放弃换仓继续持有旧补位。")
                slot_res[sk] = {
                    "action": "HOLD_KEEP", "old": y["old_ticker"],
                    "old_sellable": True, "old_open_px": round(opx, 2), "old_dt_px": odt_px,
                    "picked": None, "deferred": deferred, "skipped": skipped[:8], "pick_meta": pick_meta,
                }
    elif sk in buy_by_slot:
        l53_sum = rep.get("l53_summary") or {}
        l53_mkt_yi = float(l53_sum.get("mkt_amt_yi") or 0.0)
        is_l53 = str(rep.get("strategy_version") or "") in ("L5.3", "L5.4")
        is_filler_b = bool(buy_by_slot[sk] and (buy_by_slot[sk][0].get("is_filler") or str(buy_by_slot[sk][0].get("branch") or "") == "L6_POL_PURE"))
        picked, skipped, deferred, pick_meta = pick_0925_slot(
            buy_by_slot[sk], quotes, l53_enabled=(is_l53 and not is_filler_b), l53_mkt_amt_yi=l53_mkt_yi, trade_date=today_cst,
        )
        strat_cn = buy_by_slot[sk][0]["strategy_cn"]
        if pick_meta.get("red_fault"):
            parts.append(f"【RED_SCAN_FAULT 红色故障告警】{pick_meta['fault_reason']}。")
        elif pick_meta.get("l53_0925_veto"):
            blk = pick_meta.get("l53_0925_blocked") or {}
            parts.append(
                f"【L5.3 09:25 后置复核整日空仓】剔除超甜区/涨停后剩余头名 {blk.get('code')} {blk.get('name')}（{blk.get('branch')}）"
                f"连续缺席 {blk.get('miss_streak')} 波且全A成交 {float(blk.get('mkt_amt_yi', 0)):.0f} 亿 >= 1.3T，触发 L5.3 掉队老龙不顶位空仓！"
            )
        elif picked:
            dir_w = "高开" if picked["gap"] >= 0 else "低开"
            warn = f"（第{deferred[0][0]}名{deferred[0][2]}深水{deferred[0][3]:+.2f}%暂缓）" if deferred else ""
            rk_txt = "第 1 名" if picked["rank"] == 1 else f"顺延第 {picked['rank']} 名"
            zt = _zsxq_tag_str(picked["code"], zsxq_shadow, picked.get("zsxq_tags"))
            tier_s = f"Tier={picked['tier']}(A1c={picked['a1c_flag']},ND={picked['non_dead']})," if picked.get("tier") is not None else ""
            if buy_by_slot[sk][0].get("is_t2_catchup"):
                gap_tip = "平高开(历史胜率78.6%)" if picked["gap"] >= 0 else "低开(历史胜率57.7%)"
                ver_t2 = str(rep.get("strategy_version") or "L4.8")
                parts.append(f"【{ver_t2} 单仓100% 空仓大盘带砸补买(T+2)】{picked['code']} {picked['name']}（{strat_cn}，分={float(picked['score']):.2f}），{dir_w} {picked['gap']:+.2f}%（{picked['px']:.2f} 元，{gap_tip}，甜区 [{picked['lo_cap']:+.1f}%, +{picked['cap']:.1f}%]）{zt}。")
            elif is_filler_b:
                parts.append(f"【L5.4 单仓100% 空仓补位买入 L6_POL_PURE 15D】{rk_txt} {picked['code']} {picked['name']}（分={float(picked['score']):.2f}），{dir_w} {picked['gap']:+.2f}%（{picked['px']:.2f} 元，甜区 [{picked['lo_cap']:+.1f}%, +{picked['cap']:.1f}%]，l52_trail 15d，主线出信号次日让路）{warn}{zt}。")
            else:
                parts.append(f"【单仓100% 优先顺位买入】{strat_cn} {rk_txt} {picked['code']} {picked['name']}（{tier_s}分={float(picked['score']):.2f}），{dir_w} {picked['gap']:+.2f}%（{picked['px']:.2f} 元，甜区 [{picked['lo_cap']:+.1f}%, +{picked['cap']:.1f}%]）{warn}{zt}。")
        elif deferred:
            d0 = deferred[0]
            parts.append(f"【单仓100% 暂缓买】{strat_cn} 第 {d0[0]} 名 {d0[1]} {d0[2]} 深水低开 {d0[3]:+.2f}%（{d0[4]:.2f} 元，{d0[5]}）。")
        else:
            parts.append(f"【单仓100% 观望】{strat_cn} 全部 {len(buy_by_slot[sk])} 只过线股均涨停、停牌或超甜区，今日空仓观望。")
        top3_b = sorted(buy_by_slot[sk], key=lambda x: int(x["rank"]))[:3]
        if raw_news is not None and top3_b:
            mnh.attach_mainline_themes_to_picks(top3_b, raw_news)
        t3_segs = []
        for bx in top3_b:
            bc = str(bx["code"]).zfill(6)
            qb = quotes.get(bc) or {}
            bpx = float(qb.get("open") or 0.0)
            bbase = float(qb.get("prev_close") or bx["close_raw"] or 0.0)
            bgap = (bpx / bbase - 1.0) * 100.0 if (bpx > 0 and bbase > 0) else float("nan")
            bamt = float(bx.get("amt_yi") or 0.0)
            lo_c, hi_c = float(bx.get("sweet_lo_pct", -3.0)), float(bx.get("sweet_hi_pct", bx["ban_cap_pct"]))
            in_sw = (bgap == bgap) and (lo_c - 1e-6 <= bgap <= hi_c + 1e-6)
            gap_s = f"{bgap:+.2f}%/{bpx:.2f}元({'甜区内' if in_sw else '区间外'})" if bgap == bgap else ("停牌/无开盘" if qb else "无行情")
            l48_dt = bx.get("l48_detail") or (bx.get("breakdown") or {}).get("l48_detail") or {}
            l48_d = float(bx.get("l48_delta", (bx.get("breakdown") or {}).get("l48_delta", 0.0)) or 0.0)
            zg = int(l48_dt.get("zsxq_gap", 9999)) if l48_dt else 9999
            zc = int(l48_dt.get("zsxq_cnt30", 0)) if l48_dt else 0
            zg_s = f"{zg}d" if zg < 9999 else "无"
            l48_s = f",星球{zg_s}/{zc}条,Attn:{l48_d:+.1f}" if l48_dt else ""
            th_list = bx.get("matched_mainline_themes") or []
            th_s = f",主线[{'/'.join(th_list[:2])}]" if th_list else ""
            rk_s = f",新闻避雷" if bx.get("news_risk_alert") else ""
            t3_segs.append(f"#{bx['rank']} {bc}{bx['name']}({float(bx['score']):.2f}分,{gap_s},昨额{bamt:.1f}亿{l48_s}{th_s}{rk_s})")
        if t3_segs:
            parts.append(f"【过线前{len(t3_segs)}名竞价】" + " | ".join(t3_segs) + "。")
        act_str = "RED_SCAN_FAULT" if pick_meta.get("red_fault") else ("CASH_L53_0925_VETO" if pick_meta.get("l53_0925_veto") else (("BUY_L54_FILLER" if is_filler_b else "BUY") if picked else "SKIP"))
        slot_res[sk] = {"action": act_str, "picked": picked, "top3_passed": top3_b, "deferred": deferred, "skipped": skipped[:8], "pick_meta": pick_meta}
    elif advisories:
        parts.append(_format_hold_advisory(advisories[0], zsxq_shadow, quotes))
        slot_res[sk] = {"action": "HOLD_ADVISORY", "advisory": advisories[0]}
    elif s4_0925_meta is not None:
        parts.append(f"单仓100%空仓观望（美股映射 V3 09:25 结合市场一字 {s4_0925_meta['mkt_yizi']:.0f} 家与隔夜美股重算后无人>=118.0，今日空仓观望）。")
        slot_res[sk] = {"action": "S4_0925_FILTERED_OUT", "s4_0925": s4_0925_meta}
    else:
        lw_list = (rep.get("l50_summary") or {}).get("pol_lone_wolf_blocked") or []
        if lw_list:
            lw0 = lw_list[0]
            parts.append(
                f"单仓100%当前空仓，今日无新买入信号（L5.0 POL独苗拦截: {lw0.get('code','')} {lw0.get('name','')} "
                f"原分 {float(lw0.get('score_before_gate') or lw0.get('score_before_npol') or lw0.get('score') or 0.0):.2f}）。"
            )
        else:
            parts.append("单仓100%当前空仓，今日无新买入信号。")
        slot_res[sk] = {"action": rep.get("slot1_action", "CASH")}

    a1c_needed = bool(is_l45 and ((buys and (not buys[0].get("is_t2_catchup")) and (not is_filler_buy_day)) or yield_all_cands))
    a1c_has_ctx = bool(a1c_ctx and len(a1c_ctx.get("codes") or []) > 0)
    a1c_failed_chunks = list((a1c_src_meta or {}).get("failed_chunks") or [])
    a1c_ok = (not a1c_needed) or (a1c_has_ctx and int((a1c_src_meta or {}).get("valid_open", 0)) >= 3500 and not a1c_failed_chunks)
    if not a1c_has_ctx:
        a1c_err_s = "MISSING_A1C_EOD_CTX"
    elif a1c_failed_chunks:
        a1c_err_s = f"A1C_CHUNK_FAIL:{len(a1c_failed_chunks)}"
    else:
        a1c_err_s = f"A1C_VALID_OPEN:{(a1c_src_meta or {}).get('valid_open', 0)}<3500"
    fc_0925 = verify_catalog_factor_coverage(
        {"strategy_version": rep.get("strategy_version"), "factor_stats": rep.get("factor_stats"), "a1c_ctx": rep.get("l45_a1c_ctx"), "l53_meta": rep.get("l53_summary")},
        rep.get("feed_status"), as_of=as_of, stage="0925",
        extra_0925={"a1c_ok": a1c_ok, "a1c_err": a1c_err_s, "quote_missing_top1": pick_meta.get("quote_missing_top1", "")},
    )
    print(fc_0925["log_line"])
    if (not fc_0925["ok"]) or eod_red_fault or pick_meta.get("red_fault") or fetch_errs:
        cur_act = str((slot_res.get("slot1") or {}).get("action") or "")
        if sk not in sell_by_slot and cur_act != "HOLD_ADVISORY":
            slot_res.setdefault("slot1", {})["action"] = "RED_SCAN_FAULT"
            if "picked" in slot_res["slot1"]:
                slot_res["slot1"]["picked"] = None
        fault_reasons = []
        if eod_red_fault:
            fault_reasons.extend(rep.get("critical_feed_errors") or ["EOD_RED_SCAN_FAULT"])
        if pick_meta.get("red_fault") and pick_meta.get("fault_reason"):
            fault_reasons.append(str(pick_meta["fault_reason"]))
        if not fc_0925["ok"]:
            fault_reasons.append(str(fc_0925.get("status") or "FACTOR_COV_FAIL"))
        if fetch_errs:
            fault_reasons.append(f"QUOTE_CHUNK_ERR:{len(fetch_errs)}")
        slot_res.setdefault("slot1", {})["fault_reasons"] = fault_reasons
        fault_banner = f"【RED_SCAN_FAULT 红色故障告警】09:25 因子/行情自检未通过（{' | '.join(fault_reasons)}），已强制阻断全部买单与换股建议，严禁出票！"
        if sk in sell_by_slot:
            parts = [parts[0], fault_banner] if parts else [fault_banner]
        elif cur_act == "HOLD_ADVISORY" and parts:
            parts = [fault_banner, parts[0]]
        else:
            parts = [fault_banner]
    parts.append(_indep_summary_line(rep))
    parts.append(_zsxq_summary_line(zsxq_shadow))
    parts.append(mnh.format_mainline_news_text(news_brief, compact=False))
    if is_l46:
        ver = str(rep.get("strategy_version") or "L5.4")
        if ver in ("L5.0", "L5.1", "L5.2", "L5.3", "L5.4"):
            tag_cn = (
                "L54_POL_HYB_POLPURE_15D: L5.3核心+空仓L6_POL_PURE 15D补位+因果次日让路" if ver == "L5.4" else (
                    "L53_POL_HYB: L5.2+>=1.3T非POL掉队老龙空仓避坑+POL边缘T4降权10分" if ver == "L5.3" else (
                        "L52_CORE_CLEAN: 四路无ROT+严选POL+调研大宗+星球U形+POL>=2+非POL首爆量观望+PB20日线单区间" if ver == "L5.2" else (
                            "L51_CORE_CLEAN: 四路无ROT+严选POL+调研大宗+星球U形+POL>=2+非POL首爆量观望" if ver == "L5.1" else "L5_CORE_CLEAN: POL/US/SG/PB无ROT+严选POL+调研大宗+星球U形+POL>=2"
                        )
                    )
                )
            )
            msg = f"【{ver} 长线 09:25 竞价（100%单仓 {tag_cn}）】" + "".join(parts)
            ver_notes = rep.get("version_notes", f"{ver} {tag_cn}")
            arch = rep.get("architecture", "SINGLE_SLOT_100_L54_POL_HYB_POLPURE_15D" if ver == "L5.4" else ("SINGLE_SLOT_100_L53_POL_HYB" if ver == "L5.3" else ("SINGLE_SLOT_100_L52_CORE_CLEAN" if ver == "L5.2" else ("SINGLE_SLOT_100_L51_CORE_CLEAN" if ver == "L5.1" else "SINGLE_SLOT_100_L50_CORE_CLEAN"))))
        elif ver == "L4.8":
            msg = "【L4.8 长线 09:25 竞价（100%单仓 全仓终版: L4.7+五分支定制资金关注度）】" + "".join(parts)
            ver_notes = rep.get("version_notes", "L4.8 全仓终版: L4.7 + 五分支定制资金关注度(星球沉寂让位/研报/机构榜/公募/户数避坑)")
            arch = rep.get("architecture", "SINGLE_SLOT_100_L48_FULL")
        else:
            msg = f"【{ver} 长线 09:25 竞价（100%单仓 终版: W2C+细分题材+美股反抽+防闪烁+托底反攻门）】" + "".join(parts)
            ver_notes, arch = rep.get("version_notes", f"{ver} T10_Lean4_Spread_PF7b"), rep.get("architecture", "SINGLE_SLOT_100_L461_T10_PF7B")
    elif is_l45:
        msg = "【L4.5 长线 09:25 竞价（100%单仓 S3: M1+A1c+ROT防死水）】" + "".join(parts)
        ver, ver_notes, arch = "L4.5", rep.get("version_notes", "L4.5 S3_C2_Rot"), rep.get("architecture", "SINGLE_SLOT_100_L45_S3_M1_A1C_ROT")
    elif is_l41:
        msg = "【L4.1 长线 09:25 竞价（100%单仓 B1五路）】" + "".join(parts)
        ver, ver_notes, arch = "L4.1", rep.get("version_notes", "L4.1 B1: 5路嵌套 + 4D共振>=95 + 甜区[-2.0%,+4.5%]"), rep.get("architecture", "SINGLE_SLOT_100_L41_B1_5CORE_NO_IGN")
    else:
        msg = "【V3.4 长线 09:25 竞价（100%单仓模式A/P1）】" + "".join(parts)
        ver, ver_notes, arch = "V3.4", "V3.4 = P1: S1 15d + S2/S4 Wave2B Stage2B + 零同日YIELD_R2让位", "SINGLE_SLOT_100_P_S1S3S2S4_NO_R2_S5A_MODE_A"
    detail = {
        "strategy_version": ver,
        "version_notes": ver_notes,
        "architecture": arch,
        "time": now_dt.strftime("%Y/%m/%d %H:%M:%S"),
        "as_of_date": as_of,
        "dry_run": args.dry_run,
        "l45_a1c_source": a1c_src_meta,
        "l45_0925_preview": l45_0925_preview,
        "factor_coverage_0925": fc_0925,
        "s4_0925": s4_0925_meta,
        "slots": slot_res,
        "hold_advisories": advisories,
        "zsxq_shadow": {"status": zsxq_shadow.get("status"), "hit_count": zsxq_shadow.get("hit_count", 0), "hits": (zsxq_shadow.get("hits") or [])[:5]},
        "mainline_news_brief": news_brief,
        "msg": msg,
    }
    return msg, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", action="store_true")
    ap.add_argument("--csv", nargs="?", const=CSV_DEFAULT, default=None)
    ap.add_argument("--report", default=REPORT_PATH)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait-sec", type=int, default=0)
    args = ap.parse_args()
    if args.csv:
        with open(args.csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cands = [{"slot": "slot1", "strat": "POL", "strategy_cn": "政策底部反转 (POL)", "rank": r["rank"], "code": r["ticker"].split(".")[0], "ticker": r["ticker"], "name": r["name"], "score": r["score"], "ban_cap_pct": r["cap_pct"], "close_raw": r["close_1127"], "ban_px": r["ban_redline"]} for r in rows]
        quotes, _ = fetch_fresh_quotes([c["code"] for c in cands], {c["code"]: float(c["close_raw"]) for c in cands}, args.dry_run)
        picked, skipped, deferred = _pick_for_slot(cands, quotes)
        msg = f"【L4.1 CSV 09:25 实扫】{picked['code']} {picked['name']} {picked['gap']:+.2f}%（{picked['px']:.2f} 元）" if picked else "【L4.1 CSV 09:25 实扫】无合适标的。"
        detail = {"time": datetime.datetime.now(TZ_CST).strftime("%Y/%m/%d %H:%M:%S"), "picked": picked, "deferred": deferred, "skipped": skipped, "msg": msg}
    else:
        msg, detail = scan_daily(args.report, args)
    if not msg:
        return
    print(msg)
    if args.dry_run:
        print(json.dumps(detail, ensure_ascii=False, indent=2)[:1500])
        return
    atomic_write_text(OUT_PATH, msg + "\n\n" + json.dumps(detail, ensure_ascii=False, indent=2) + "\n")
    if args.notify and (not args.no_push) and (not args.no_notify):
        today_cst = datetime.datetime.now(TZ_CST).strftime("%Y-%m-%d")
        os.makedirs(LOG_DIR, exist_ok=True)
        if os.path.exists(FS_REPLY):
            subprocess.run(["bash", FS_REPLY, "--force-push", msg], check=False, timeout=45)
        os.makedirs(os.path.dirname(INBOX_PATH), exist_ok=True)
        with open(INBOX_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": detail["time"], "from": "launchd-v3-0925", "msg": msg}, ensure_ascii=False) + "\n")
        atomic_write_text(os.path.join(LOG_DIR, f"v3_0925_{today_cst}.done"), detail["time"] + "\n")


if __name__ == "__main__":
    main()
