#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""morning_0935_veto_accuracy.py — Daily 09:35 accuracy tracker for strictly theoretically-passable candidates."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import math
import os
import sys
import threading
import urllib.request
import uuid
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
SIM_DIR = SCRIPT_DIR.parent
DATA_DIR = SIM_DIR / "data"
LEDGER_PATH = DATA_DIR / "morning_0935_accuracy_ledger.jsonl"
SIGNAL_JSON = SIM_DIR / "qmt/qmt_bridge/daily_order_signal.json"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

_direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STRAT_META = {
    "s_5ban": ("P0.1", "独立五板"), "s_duli_kayidong": ("P0.2", "独立卡异动"),
    "s_3to4": ("P1.0", "三进四"), "s_high": ("P2.0", "高标首阴"),
    "s_2to3": ("P4.0", "二进三"), "s_4to5": ("P4.5", "四进五"), "s_1to2": ("P5.0", "一进二"),
    "s_20cm_l4_v11": ("P13.1", "20cm深水L4"), "s_20cm_l2_inst": ("P13.2", "20cm真公募L2"),
    "s_20cm_l1_lowopen": ("P13.3", "20cm低开L1"), "s_abn12": ("P14.0", "控异动"),
}
PRIO_LABEL = STRAT_META


def _fetch_tx_quotes(codes: list[str]) -> dict[str, dict[str, Any]]:
    c_list = sorted({str(c).strip().zfill(6) for c in codes if c})
    if not c_list:
        return {}
    syms = [("sh" if c.startswith("6") else "sz") + c for c in c_list]
    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(syms), 40):
        url = "https://qt.gtimg.cn/q=" + ",".join(syms[i : i + 40])
        raw = _direct_opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=6).read().decode("gbk", errors="ignore")
        for ln in raw.strip().splitlines():
            if '="' not in ln:
                continue
            f = ln.split('="', 1)[1].rstrip('";').split("~")
            if len(f) <= 35:
                continue
            c6 = str(f[2]).strip().zfill(6)
            px, pc, op = float(f[3] or 0), float(f[4] or 0), float(f[5] or 0)
            is_20 = c6.startswith(("30", "68"))
            zt = round(pc * (1.20 if is_20 else 1.10), 2) if pc > 0 else 0.0
            out[c6] = {
                "name": str(f[1] or ""), "price": px, "pre_close": pc, "open": op, "zt_px": zt,
                "tick_ts": str(f[30] or ""),
                "open_pct": round((op / pc - 1.0) * 100.0, 2) if pc > 0 and op > 0 else 0.0,
                "now_pct": round((px / pc - 1.0) * 100.0, 2) if pc > 0 and px > 0 else 0.0,
                "vs_open_pct": round((px / op - 1.0) * 100.0, 2) if op > 0 and px > 0 else 0.0,
                "is_zt_now": bool(zt > 0 and px >= zt - 0.005),
            }
    return out


def _is_yizi_open(code6: str, open_pct: float) -> bool:
    return float(open_pct) >= (19.5 if str(code6).startswith(("30", "68")) else 9.5)


def _load_today_buy_code(trade_date: str) -> str:
    if not SIGNAL_JSON.exists():
        return ""
    try:
        obj = json.loads(SIGNAL_JSON.read_text(encoding="utf-8"))
        if str(obj.get("trade_date") or "") != trade_date:
            return ""
        buy = obj.get("buy") or {}
        return "" if str(buy.get("BUY_MODE") or "NONE") == "NONE" else str(buy.get("BUY_CODE") or "")[:6]
    except Exception:
        return ""


def _collect_theoretical_pool(sig_date: str, buy_date: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    """Build strictly theoretically-passable premarket pool + near-miss reference list, with exact strategy rank & score."""
    import fast_v22_shadow_today as fv22
    import fast_20cm_ranglu_today as f20
    import fast_duli_kayidong_today as fkd
    import fast_five_board_today as f5b
    import fast_s44_abn12_today as fabn

    with contextlib.redirect_stdout(io.StringIO()):
        ns = argparse.Namespace(premarket=False, strict=False, refresh_cache=False, mock_open="", threshold=114)
        v22 = fv22.run_v22_shadow(ns, return_details=True)
        r20 = f20.evaluate_20cm_ranglu_today(asof_date=sig_date, premarket=False)
        r5b = f5b.evaluate_five_board_today(sig_date=sig_date, buy_date=buy_date, live=True) if hasattr(f5b, "evaluate_five_board_today") else {}
        rkd = fkd.scan_duli_kayidong(buy_date=buy_date, sig_date=sig_date, premarket=True)
        rabn = fabn.evaluate_abn12_today(sig_date=sig_date, buy_date=buy_date, mode="live") if hasattr(fabn, "evaluate_abn12_today") else {}

    det = (v22 or {}).get("_details") or {}
    passed_codes: set[str] = set()
    bc = _load_today_buy_code(buy_date)
    if bc:
        passed_codes.add(bc)

    # Exact L4 open-window max bonus ([-7%, -3%] adds +4.0 raw -> +6.32 uni pts)
    l4_p = f20.PARAMS_L4_V11
    l4_max_open_bonus = float(l4_p["w_l4_v11"]) * 4.0 / float(l4_p["sd_v11_dev"]) * 10.0

    rows: list[dict[str, Any]] = []
    # 1. Tier0 独立五板
    c5 = sorted((r5b.get("candidates") or []) if isinstance(r5b, dict) else [], key=lambda x: -(float(x.get("score") or 0)))
    for idx, x in enumerate(c5, 1):
        c6 = str(x.get("code6") or x.get("code") or "").zfill(6)
        rows.append({"sid": "s_5ban", "prio": 0.1, "rank": idx, "code6": c6, "name": str(x.get("name") or ""), "score": x.get("score"), "thr": None, "max_score": x.get("score"), "can_pass": True, "near_ref": False, "passed": bool(x.get("passed")), "reason": str(x.get("reason") or "")[:36]})

    # 1.5 Tier0 P0.2 独立卡异动
    if isinstance(rkd, dict) and rkd.get("vol_gate_ok") and (not rkd.get("manually_paused")):
        kd_cands = sorted(rkd.get("premarket_candidates") or [], key=lambda x: (-float(x.get("t_amt_yi") or 0.0), str(x.get("code6") or "")))
        kd_quotes: dict[str, dict[str, Any]] = {}
        if kd_cands:
            try:
                kd_quotes = _fetch_tx_quotes([str(x.get("code6") or "").zfill(6) for x in kd_cands])
            except Exception as exc_kd:
                print(f"[WARN morning_0935_veto_accuracy] kd live quotes failed: {type(exc_kd).__name__}: {exc_kd}", file=sys.stderr)
        buy_ymd = buy_date.replace("-", "")
        for idx, x in enumerate(kd_cands, 1):
            c6 = str(x.get("code6") or "").zfill(6)
            q = kd_quotes.get(c6) or {}
            op = float(q.get("open") or 0.0)
            pc = float(q.get("pre_close") or x.get("pre_close") or x.get("close_sig") or 0.0)
            nm_live = str(q.get("name") or x.get("name") or "")
            is_st_live = ("ST" in nm_live.upper()) or ("退" in nm_live)
            zt = fkd.zt_px_half_up(pc, "SH10", is_st=is_st_live) if pc > 0.0 else float(x.get("zt_px") or 0.0)
            dt = fkd.dt_px_half_up(pc, "SH10", is_st=is_st_live) if pc > 0.0 else float(x.get("dt_px") or 0.0)
            open_ret = (op / pc - 1.0) if (op > 0.0 and pc > 0.0) else None
            tick_ts = str(q.get("tick_ts") or "")
            fresh = (not tick_ts) or (tick_ts[:8] == buy_ymd)
            live_passed = bool(
                fresh
                and op > 0.0
                and pc > 0.0
                and (not is_st_live)
                and (not bool(x.get("blocked_exclude")))
                and open_ret is not None
                and math.isfinite(zt)
                and math.isfinite(dt)
                and (0.0 < op < zt - 0.005)
                and (open_ret < 0.095)
                and (op > dt + 0.005)
            )
            if live_passed:
                passed_codes.add(c6)
            t_amt_yi = round(float(x.get("t_amt_yi") or 0.0), 2)
            rsn = f"{int(x.get('streak') or 0)}B/{x.get('pw_sub', '')} 10d余{float(x.get('sp10_t') or 0):.1f}% 95%={float(x.get('px_95_limit') or 0):.2f}"
            rows.append({
                "sid": "s_duli_kayidong",
                "prio": 0.2,
                "rank": idx,
                "code6": c6,
                "name": str(x.get("name") or ""),
                "score": t_amt_yi,
                "thr": None,
                "max_score": t_amt_yi,
                "can_pass": True,
                "near_ref": False,
                "passed": live_passed,
                "reason": rsn[:36],
            })

    # 2. 三进四 (pure static score, thr=90; only static_ok & score>=90 can pass)
    t34 = sorted(det.get("t34_eval") or [], key=lambda r: -(float(r.get("cf_score") if r.get("cf_score") is not None else (r.get("sc_base") or -999))))
    static_veto_34 = ("三板首封未炸板", "三板一字", "A1_", "发函", "异动空间", "毒瘤", "非连板", "ST", "减持", "立案")
    for idx, r in enumerate(t34, 1):
        c6 = str(r.get("code") or "").zfill(6)
        bstr = str(r.get("breakdown_str") or "")
        sc = r.get("cf_score") if r.get("cf_score") is not None else r.get("sc_base")
        sc_f = float(sc) if sc is not None and float(sc) > -500 else None
        st_ok = not any(t in bstr for t in static_veto_34)
        can = bool(st_ok and sc_f is not None and sc_f >= 90.0)
        near = bool((not can) and st_ok and sc_f is not None and sc_f >= 70.0)
        if r.get("passed"): passed_codes.add(c6)
        rows.append({"sid": "s_3to4", "prio": 1.0, "rank": idx, "code6": c6, "name": str(r.get("name") or ""), "score": sc_f, "thr": 90.0, "max_score": sc_f, "can_pass": can, "near_ref": near, "passed": bool(r.get("passed")), "reason": str(r.get("tier") or "")[:36]})

    # 3. 高标首阴 (thr=88; open bonus up to ~10)
    hd = sorted(det.get("hd_eval") or [], key=lambda r: -(float(r.get("score") or r.get("v51_raw") or 0)))
    for idx, r in enumerate(hd, 1):
        c6 = str(r.get("code") or "").zfill(6)
        sc = float(r.get("score") or r.get("v51_raw") or 0)
        st = float(r.get("static_score") or sc)
        if r.get("passed"): passed_codes.add(c6)
        rows.append({"sid": "s_high", "prio": 2.0, "rank": idx, "code6": c6, "name": str(r.get("name") or ""), "score": sc, "thr": 88.0, "max_score": round(st + 10.0, 1), "can_pass": (st + 10.0 >= 88.0), "near_ref": (78.0 <= st + 10.0 < 88.0), "passed": bool(r.get("passed")), "reason": str(r.get("tier") or "")[:36]})

    # 4. 二进三 (thr=90; ONLY P5_1 green open adds +5 above static_score!)
    e23 = [r for r in (det.get("e23_eval") or []) if not (r.get("prev_is_yizi") or r.get("has_tox_90d") or r.get("has_reg_10d") or r.get("zdjk_active"))]
    e23.sort(key=lambda r: -(float(r.get("score") or -999)))
    for idx, r in enumerate(e23, 1):
        c6 = str(r.get("code") or "").zfill(6)
        st = float(r.get("static_score") or 0)
        sc = float(r.get("score") or 0)
        mx = st + 5.0
        can = bool(mx >= 90.0)
        near = bool((not can) and mx >= 80.0)
        if r.get("passed"): passed_codes.add(c6)
        rows.append({"sid": "s_2to3", "prio": 4.0, "rank": idx, "code6": c6, "name": str(r.get("name") or ""), "score": sc, "thr": 90.0, "max_score": mx, "can_pass": can, "near_ref": near, "passed": bool(r.get("passed")), "reason": f"静态{int(st)}+绿开上限5={int(mx)}"})

    # 5. 四进五 (thr=114; static tox/reg/a1-a4 hard-dead premarket; max open/top1 bonus +12)
    e45 = sorted(((det.get("eval45") or {}).get("evaluated") or []), key=lambda r: -(float(r.get("cf_score") or r.get("score") or -999)))
    for idx, r in enumerate(e45, 1):
        c6 = str(r.get("code") or "").zfill(6)
        cf = float(r.get("cf_score") if r.get("cf_score") is not None else (r.get("score") or -999))
        st_dead = bool(r.get("has_tox_strict") or r.get("has_stock_reg") or r.get("d4_blown_pm") or r.get("zdjk_active"))
        can = bool((not st_dead) and cf >= 102.0)
        near = bool(st_dead and cf >= 95.0)
        if r.get("passed"): passed_codes.add(c6)
        rows.append({"sid": "s_4to5", "prio": 4.5, "rank": idx, "code6": c6, "name": str(r.get("name") or ""), "score": cf, "thr": 114.0, "max_score": cf if st_dead else round(cf + 12.0, 1), "can_pass": can, "near_ref": near, "passed": bool(r.get("passed")), "reason": str(r.get("gate_status") or "")[:36]})

    # 6. 一进二 (thr=304.8; requires purifier_ok==True AND static_tot + max_auc(105) >= 304.8)
    df1 = det.get("df1")
    if df1 is not None and hasattr(df1, "empty") and not df1.empty:
        d1 = df1.sort_values("tot", ascending=False).reset_index(drop=True)
        for idx, r in enumerate(d1.to_dict("records"), 1):
            c6 = str(r.get("c6") or "").zfill(6)
            tot = float(r.get("tot") or 0.0)
            st = float(r.get("static_tot") or 0.0)
            pur = bool(r.get("purifier_ok", False))
            mx = round(st + 105.0, 1)
            passed = bool(r.get("ok"))
            can = bool((pur and mx >= 304.8) or passed)
            near = bool((not can) and (tot >= 304.8 or (pur and mx >= 270.0)))
            if passed: passed_codes.add(c6)
            if can or near:
                rsn = f"静态{st:.1f}+竞价上限105" if pur else "盘前净化门拦(purifier=False)"
                rows.append({"sid": "s_1to2", "prio": 5.0, "rank": idx, "code6": c6, "name": str(r.get("name") or ""), "score": round(tot, 1), "thr": 304.8, "max_score": mx if pur else round(tot, 1), "can_pass": can, "near_ref": near, "passed": passed, "reason": rsn})

    # 7. 20cm 三腿 (L4 adds +6.32 uni pts in [-7%,-3%]; L2/L1 mostly static)
    for sid, prio in (("s_20cm_l4_v11", 13.1), ("s_20cm_l2_inst", 13.2), ("s_20cm_l1_lowopen", 13.3)):
        cands = sorted((((r20 or {}).get("legs") or {}).get(sid) or {}).get("candidates") or [], key=lambda x: -(float(x.get("score_uni") or -999)))
        for idx, x in enumerate(cands, 1):
            c6 = str(x.get("code") or "").zfill(6)
            sc = float(x.get("score_uni") or 0.0)
            op = float(x.get("open_ret") or 0.0)
            passed = bool(x.get("passed"))
            if sid == "s_20cm_l4_v11":
                cur_b = -l4_max_open_bonus * 2.5 if op < -0.08 else (l4_max_open_bonus if -0.07 <= op <= -0.03 else 0.0)
                mx = round(sc - cur_b + l4_max_open_bonus, 2)
            else:
                mx = round(sc, 2)
            can = bool(mx >= 70.0 or passed)
            near = bool((not can) and mx >= 62.0)
            if passed: passed_codes.add(c6)
            if can or near:
                rows.append({"sid": sid, "prio": prio, "rank": idx, "code6": c6, "name": str(x.get("name") or ""), "score": round(sc, 2), "thr": 70.0, "max_score": mx, "can_pass": can, "near_ref": near, "passed": passed, "reason": f"深水理论最高{mx:.2f}/70" if sid == "s_20cm_l4_v11" else ""})

    # 8. 控异动 s_abn12
    for idx, x in enumerate((rabn.get("all_candidates") or rabn.get("candidates") or []) if isinstance(rabn, dict) else [], 1):
        c6 = str(x.get("code6") or x.get("code") or "").zfill(6)
        rows.append({"sid": "s_abn12", "prio": 14.0, "rank": idx, "code6": c6, "name": str(x.get("name") or ""), "score": x.get("score"), "thr": None, "max_score": x.get("score"), "can_pass": True, "near_ref": False, "passed": bool(x.get("passed")), "reason": str(x.get("reason") or "")[:36]})

    # Split strictly theoretically-passable vs near-miss reference, dedup by code6 (highest prio wins)
    rows.sort(key=lambda r: (0 if r["can_pass"] else 1, r["prio"], r["rank"]))
    theo, near_list, seen = [], [], set()
    for r in rows:
        if not r["code6"] or r["code6"] in seen:
            continue
        if r["can_pass"]:
            seen.add(r["code6"])
            theo.append(r)
        elif r["near_ref"]:
            seen.add(r["code6"])
            near_list.append(r)
    return theo, near_list, passed_codes


collect_theoretical_passable_pool = _collect_theoretical_pool


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    down = [r for r in rows if r["vs_open_pct"] < 0]
    up = [r for r in rows if r["vs_open_pct"] > 0]
    zt = [r for r in rows if r["is_zt_now"]]
    return {
        "n": n, "n_down": len(down), "n_up": len(up), "n_flat": n - len(down) - len(up), "n_zt": len(zt),
        "down_pct": round(len(down) / n * 100.0, 1) if n else 0.0,
        "up_pct": round(len(up) / n * 100.0, 1) if n else 0.0,
        "avg_vs_open": round(sum(r["vs_open_pct"] for r in rows) / n, 2) if n else 0.0,
        "avg_down": round(sum(r["vs_open_pct"] for r in down) / len(down), 2) if down else 0.0,
        "avg_up": round(sum(r["vs_open_pct"] for r in up) / len(up), 2) if up else 0.0,
    }


def _save_ledger(rec: dict[str, Any]) -> dict[str, Any]:
    existing: dict[str, dict[str, Any]] = {}
    if LEDGER_PATH.exists():
        for ln in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            try:
                obj = json.loads(ln)
                existing[str(obj["trade_date"])] = obj
            except Exception:
                continue
    existing[rec["trade_date"]] = rec
    ordered = [existing[k] for k in sorted(existing.keys())]
    tmp = LEDGER_PATH.with_name(f".{LEDGER_PATH.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}")
    tmp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered) + "\n", encoding="utf-8")
    os.replace(tmp, LEDGER_PATH)
    tot_n = sum(x["veto_theo"]["n"] for x in ordered if "veto_theo" in x)
    tot_dn = sum(x["veto_theo"]["n_down"] for x in ordered if "veto_theo" in x)
    tot_up = sum(x["veto_theo"]["n_up"] for x in ordered if "veto_theo" in x)
    return {"days": len(ordered), "n": tot_n, "n_down": tot_dn, "n_up": tot_up, "down_pct": round(tot_dn / tot_n * 100.0, 1) if tot_n else 0.0, "up_pct": round(tot_up / tot_n * 100.0, 1) if tot_n else 0.0}


def _fmt_row(r: dict[str, Any]) -> str:
    p_tag, s_nm = STRAT_META.get(r["sid"], (f"P{r['prio']}", r["sid"]))
    sc_s = f"{r['score']}/{r['thr']}" if (r.get("score") is not None and r.get("thr")) else str(r.get("score") or "无分")
    zt_s = " [涨停]" if r["is_zt_now"] else ""
    return f"  {r['code6']} {r['name']:4s} | {p_tag} {s_nm} 第{r['rank']}名 ({sc_s}) | 开{r['open_pct']:+6.2f}% -> 现{r['now_pct']:+6.2f}% | 相对开盘 {r['vs_open_pct']:+6.2f}%{zt_s} | {r['reason']}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    import s44_rules_engine as eng
    sig_date = eng.get_sfc_calendar()[-1]
    buy_date = datetime.date.today().isoformat()
    theo_raw, near_raw, passed_codes = _collect_theoretical_pool(sig_date, buy_date)
    quotes = _fetch_tx_quotes([x["code6"] for x in theo_raw + near_raw])

    veto_theo, bought, near_ref, yizi = [], [], [], []
    for it in theo_raw:
        q = quotes.get(it["code6"])
        if not q or q["open"] <= 0 or q["price"] <= 0: continue
        row = {**it, **q, "name": it["name"] or q["name"]}
        if _is_yizi_open(row["code6"], row["open_pct"]):
            yizi.append(row); continue
        (bought if (row["passed"] or row["code6"] in passed_codes) else veto_theo).append(row)
    for it in near_raw:
        q = quotes.get(it["code6"])
        if not q or q["open"] <= 0 or q["price"] <= 0 or _is_yizi_open(it["code6"], q["open_pct"]): continue
        near_ref.append({**it, **q, "name": it["name"] or q["name"]})

    rec = {
        "trade_date": buy_date, "sig_date": sig_date,
        "snapshot_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "veto_theo": _summarize(veto_theo), "near_ref_stat": _summarize(near_ref),
        "bought_n": len(bought), "yizi_skipped_n": len(yizi),
        "veto_rows": veto_theo, "near_ref_rows": near_ref, "bought_rows": bought,
    }
    cum = _save_ledger(rec) if (args.save and not args.no_save) else None
    if args.json:
        print(json.dumps({"today": rec, "cumulative": cum}, ensure_ascii=False, indent=2)); return 0

    vt = rec["veto_theo"]
    print(f"=== 09:35 理论可过线池验准 ({buy_date} | sig={sig_date} | 截点 {rec['snapshot_at']}) ===")
    print(f"【真·理论可过线未买池 {vt['n']} 只】符合预期下跌: {vt['n_down']}只({vt['down_pct']}%, 均{vt['avg_down']:+.2f}%) | 不符合预期上涨: {vt['n_up']}只({vt['up_pct']}%, 均{vt['avg_up']:+.2f}%, 封板{vt['n_zt']}只) | 池均相对开盘: {vt['avg_vs_open']:+.2f}%")
    print("\n--- 符合预期下跌 (09:35 < 开盘价) ---")
    for r in sorted([x for x in veto_theo if x["vs_open_pct"] < 0], key=lambda x: x["vs_open_pct"]):
        print(_fmt_row(r))
    print("\n--- 不符合预期上涨 (09:35 > 开盘价) ---")
    for r in sorted([x for x in veto_theo if x["vs_open_pct"] > 0], key=lambda x: -x["vs_open_pct"]):
        print(_fmt_row(r))
    if bought:
        print("\n--- 今日实盘买入股表现 ---")
        for r in bought: print(_fmt_row(r))
    if near_ref:
        nr = rec["near_ref_stat"]
        print(f"\n--- 盘前已过不了线但较接近参考 ({nr['n']} 只 | 跌{nr['n_down']}只 {nr['down_pct']}% / 涨{nr['n_up']}只 {nr['up_pct']}%) ---")
        for r in sorted(near_ref, key=lambda x: (x["prio"], x["rank"])):
            print(_fmt_row(r))
    if cum:
        print(f"\n【累计 {cum['days']} 日理论过线池台账】总否决 {cum['n']} 只 | 下跌 {cum['n_down']} 只({cum['down_pct']}%) | 上涨 {cum['n_up']} 只({cum['up_pct']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
