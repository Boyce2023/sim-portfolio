#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
duli_4b_tail_scanner.py — 独立四板 V1.1（纯4连板主动断板避函 · 14:55尾盘独立暂态扫描器）

「独立」指独立于 S4.2 主仓单独运行的阶段性暂态策略（同独立五板、独立20cm口径），
适用起点：2026-10-15（10月中旬监管发函压高度、光洋股份起）。

核心四条件（零未来函数、零 yfinance、14:55 盘口即算即用）：
  1. 纯4板断板收绿：10cm主板非ST，前日严格==4连板且无重点监控/10日停牌，14:55跌幅在 (-9.5%, 0%)
  2. 拒高开派发：今日开盘涨幅 < +5.0%
  3. 拒冲5板失败：今日盘中最高涨幅 < +9.5%（剔除鲁阳节能类冲5板炸板失败）
  4. 真实换手充分洗盘：成交额 / 真实自由流通市值 >= 40.0%（多只命中按真实换手率降序取第1只）
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sqlite3
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import s44_rules_engine as eng  # noqa: E402

FEATURE_PARQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
SNAPSHOT_JSON = SIM / "qmt/qmt_bridge/live_account_snapshot.json"
PIT_TOP10_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
TOX_NOTICES_PQ = SIM / "data/pit_reg_tox_notices_5y_complete.parquet"

OPEN_MAX_PCT = 5.0
HIGH_MAX_PCT = 9.5
RET_MIN_PCT = -9.5
RET_MAX_PCT = 0.0
REAL_TURN_MIN_PCT = 40.0
SWEET_AMT_MIN_T = 1.3
SWEET_AMT_MAX_T = 1.85

DULI4B_TOX_RE = re.compile(
    r"(?:立案告知书|立案调查|收到立案|减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|减持计划|退市风险|违法违规)"
)
DULI4B_TOX_EXC_RE = re.compile(r"(?:回复|回函|核查意见|延期的|不涉及|风险评估报告|事前认可函)")

_PIT_TOP10_CACHE: dict[str, Any] | None = None


def _get_pit_top10_lock_pct(code6: str, as_of_date: str) -> float | None:
    global _PIT_TOP10_CACHE
    if _PIT_TOP10_CACHE is None:
        if PIT_TOP10_JSON.exists():
            try:
                _PIT_TOP10_CACHE = json.loads(PIT_TOP10_JSON.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[WARN duli_4b] 读取 {PIT_TOP10_JSON} 失败: {exc}", file=sys.stderr)
                _PIT_TOP10_CACHE = {}
        else:
            _PIT_TOP10_CACHE = {}
    recs = _PIT_TOP10_CACHE.get(str(code6).zfill(6)) or []
    valid = [
        x for x in recs
        if isinstance(x, (list, tuple)) and len(x) >= 3 and x[2] is not None
        and (not as_of_date or str(x[0])[:10] <= as_of_date)
    ]
    if not valid:
        return None
    best = max(valid, key=lambda x: (str(x[1])[:10], str(x[0])[:10]))
    return round(float(max(0.0, min(95.0, float(best[2])))), 2)


def _query_duli4b_tox_90d(codes: list[str], sig_date: str) -> dict[str, list[str]]:
    """Query strict poison-pill notices (立案告知书/立案调查/减持计划/退市风险) strictly <= sig_date."""
    out: dict[str, list[str]] = {}
    clean = sorted({str(c).zfill(6) for c in codes if c})
    if not clean:
        return out
    lo90 = f"{(datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
    hi = f"{sig_date} 23:59:59"
    rows: list[tuple[str, str, str]] = []
    if eng.CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{eng.CNINFO_DB}?mode=ro", uri=True)
        try:
            ph = ",".join("?" * len(clean))
            q_rows = con.execute(
                f"SELECT sec_code, pub_datetime_cst, title FROM notices "
                f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?",
                clean + [lo90, hi],
            ).fetchall()
            rows.extend((str(sc).zfill(6), str(pdt or ""), str(ttl or "")) for sc, pdt, ttl in q_rows)
        except Exception as exc:
            print(f"[WARN duli_4b] CNINFO_DB 查询毒丸失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            con.close()
    if TOX_NOTICES_PQ.exists():
        try:
            t_df = pq.read_table(
                TOX_NOTICES_PQ,
                columns=["sec_code", "pub_datetime_cst", "title"],
                filters=[("sec_code", "in", clean)],
            ).to_pandas()
            for r in t_df.itertuples(index=False):
                pdt = str(r.pub_datetime_cst or "")
                if lo90 <= pdt <= hi:
                    rows.append((str(r.sec_code).zfill(6), pdt, str(r.title or "")))
        except Exception as exc:
            print(f"[WARN duli_4b] TOX_NOTICES_PQ 查询毒丸失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    seen: set[tuple[str, str, str]] = set()
    for c6, pdt, ttl in rows:
        if DULI4B_TOX_RE.search(ttl) and (not DULI4B_TOX_EXC_RE.search(ttl)):
            k = (c6, pdt[:10], ttl[:50])
            if k not in seen:
                seen.add(k)
                out.setdefault(c6, []).append(f"{pdt[:10]}:{ttl[:28]}")
    return out


def load_prev_4b_pool(asof_date: str | None = None) -> tuple[str, pd.DataFrame]:
    """Read latest PIT parquet and return 10cm non-ST strictly ==4-board stocks as of last close."""
    cols = [
        "date", "code6", "name", "is_st", "close", "amt_yi", "turn_pct",
        "float_mv_yi", "real_free_mcap_yi", "is_zt", "streak", "zdjk_active", "halt_10d", "reg_letter_10d",
    ]
    df = pq.read_table(FEATURE_PARQ, columns=cols, filters=[("date", ">=", "2026-10-15")]).to_pandas()
    df["date"] = df["date"].astype(str)
    last_dt = asof_date or str(df["date"].max())
    sub = df[df["date"] == last_dt].copy()
    is_10 = ~sub["code6"].astype(str).str.startswith(("300", "301", "688", "689", "8", "4", "92"))
    pool = sub[
        is_10
        & (~sub["is_st"].eq(True))
        & (~sub["name"].astype(str).str.contains("ST", na=False))
        & (sub["is_zt"].eq(True))
        & (sub["streak"] == 4)
        & (sub["zdjk_active"] == 0)
        & (sub["halt_10d"] == 0)
    ].sort_values("amt_yi", ascending=False).reset_index(drop=True)
    return last_dt, pool


def check_account_empty() -> tuple[bool, int, float]:
    """Check whether live QMT account currently holds 0 positions (fail-closed on missing/corrupt/offline)."""
    if not SNAPSHOT_JSON.exists():
        print(f"[WARN duli_4b] 缺失账户快照 {SNAPSHOT_JSON} (fail-closed)", file=sys.stderr)
        return False, -1, 0.0
    try:
        raw = SNAPSHOT_JSON.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            raise ValueError("empty snapshot json")
        snap, _ = json.JSONDecoder().raw_decode(raw)
        if not isinstance(snap, dict):
            raise ValueError("snapshot json is not dict")
        if snap.get("broker_online") is False:
            print("[WARN duli_4b] broker_online is False (fail-closed)", file=sys.stderr)
            return False, -1, 0.0
        pos = [p for p in (snap.get("positions") or []) if int(p.get("volume", 0) or 0) > 0]
        acct = snap.get("account") if isinstance(snap.get("account"), dict) else {}
        avail_raw = acct.get("available")
        if avail_raw is None:
            avail_raw = snap.get("available_cash", snap.get("available", 0.0))
        avail = float(avail_raw or 0.0)
        return len(pos) == 0, len(pos), avail
    except Exception as exc:
        print(f"[WARN duli_4b] 账户快照解析失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        return False, -1, 0.0


def _fetch_tencent_quotes(codes: list[str]) -> dict[str, dict[str, float]]:
    """Direct Tencent qt.gtimg.cn batch quote (exact open/high/price/turnover)."""
    if not codes:
        return {}
    syms = [f"{'sh' if c.startswith('6') else 'sz'}{c}" for c in codes]
    url = "https://qt.gtimg.cn/q=" + ",".join(syms)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    raw = opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=8).read().decode("gbk", errors="ignore")
    out: dict[str, dict[str, Any]] = {}
    for ln in raw.strip().splitlines():
        if '="' not in ln:
            continue
        body = ln.split('="', 1)[1].rstrip('";')
        f = body.split("~")
        if len(f) < 39:
            continue
        c6 = f[2].zfill(6)
        q_ts = str(f[30]).strip() if len(f) > 30 else ""
        dt8 = q_ts[:8]
        q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
        q_hhmm = q_ts[8:12] if len(q_ts) >= 12 and q_ts[8:12].isdigit() else ""
        out[c6] = {
            "price": float(f[3] or 0),
            "prev_close": float(f[4] or 0),
            "open": float(f[5] or 0),
            "high": float(f[33] or 0),
            "turnover": float(f[37] or 0) / 1e4,
            "turnover_rate": float(f[38] or 0),
            "q_dt": q_dt,
            "q_hhmm": q_hhmm,
        }
    return out


def scan_live(asof_date: str | None = None) -> dict[str, Any]:
    """Fetch live quotes for yesterday's strictly 4-board pool and apply S6.0 V1.1 14:55 rules."""
    last_dt, pool = load_prev_4b_pool(asof_date)
    empty_ok, n_pos, avail = check_account_empty()
    codes = pool["code6"].astype(str).tolist()
    quotes: dict[str, dict[str, Any]] = {}
    if codes:
        try:
            quotes = _fetch_tencent_quotes(codes)
        except Exception as exc:
            print(f"[WARN duli_4b] _fetch_tencent_quotes 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
            quotes = {}

    zdjk_map: dict[str, dict[str, Any]] = {}
    reg_map: dict[str, dict[str, int]] = {}
    abn_map: dict[str, dict[str, Any]] = {}
    tox_map: dict[str, list[str]] = {}
    gate_errors: list[str] = []
    if codes:
        try:
            cal_4b = eng.get_sfc_calendar()
            if last_dt in cal_4b and cal_4b.index(last_dt) + 1 < len(cal_4b):
                bd_4b = cal_4b[cal_4b.index(last_dt) + 1]
            else:
                bd_4b = datetime.date.today().isoformat() if asof_date is None else last_dt
            zdjk_map = eng.load_zdjk_pit(last_dt, bd_4b)
        except Exception as exc:
            gate_errors.append(f"A1_zdjk校验异常(fail-closed):{type(exc).__name__}")
            print(f"[ERROR duli_4b] load_zdjk_pit({last_dt}) 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            reg_map = eng.load_reg_pit(last_dt)
        except Exception as exc:
            gate_errors.append(f"A2_reg校验异常(fail-closed):{type(exc).__name__}")
            print(f"[ERROR duli_4b] load_reg_pit({last_dt}) 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            abn_map = eng.compute_abn_spaces_batch(codes, last_dt)
        except Exception as exc:
            gate_errors.append(f"A3_A4异动校验异常(fail-closed):{type(exc).__name__}")
            print(f"[ERROR duli_4b] compute_abn_spaces_batch({last_dt}) 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        tox_map = _query_duli4b_tox_90d(codes, last_dt)

    items: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    for r in pool.itertuples():
        c6 = str(r.code6).zfill(6)
        q = quotes.get(c6) or {}
        px = float(q.get("price") or 0.0)
        op = float(q.get("open") or 0.0)
        hi = float(q.get("high") or px or 0.0)
        pre = float(q.get("prev_close") or r.close or 0.0)
        amt_raw = float(q.get("turnover") or q.get("amount") or 0.0)
        amt_yi = amt_raw / 1e8 if amt_raw > 1e5 else amt_raw
        o_pct = (op / pre - 1.0) * 100.0 if (pre > 0 and op > 0) else 0.0
        h_pct = (hi / pre - 1.0) * 100.0 if (pre > 0 and hi > 0) else 0.0
        now_pct = (px / pre - 1.0) * 100.0 if (pre > 0 and px > 0) else 0.0

        fmv = float(r.float_mv_yi or 0.0)
        lock10_pit = _get_pit_top10_lock_pct(c6, last_dt)
        rff_parq = float(r.real_free_mcap_yi or 0.0) if pd.notna(r.real_free_mcap_yi) else 0.0
        if rff_parq > 0.0:
            rff = rff_parq
            lock10 = lock10_pit if lock10_pit is not None else (round(max(0.0, (1.0 - rff / fmv) * 100.0), 2) if fmv > 0 else 0.0)
        elif fmv > 0.0 and lock10_pit is not None:
            lock10 = lock10_pit
            rff = round(fmv * (1.0 - lock10 / 100.0), 2)
        else:
            lock10 = 0.0
            rff = 0.0
        rturn = (amt_yi / rff * 100.0) if rff > 0 else 0.0
        nturn = float(q.get("turnover_rate") or 0.0) or ((amt_yi / fmv * 100.0) if fmv > 0 else 0.0)

        reg_c = reg_map.get(c6) or {}
        reg_let = max(int(getattr(r, "reg_letter_10d", 0) or 0), int(reg_c.get("reg_letter_10d", 0) or 0))
        abn_c = abn_map.get(c6) or {}
        sp10 = abn_c.get("space_10d100")
        sp30 = abn_c.get("space_30d200")
        tox_hits = tox_map.get(c6) or []

        q_dt = str(q.get("q_dt") or "")
        q_hhmm = str(q.get("q_hhmm") or "")
        reasons: list[str] = []
        if gate_errors:
            reasons.extend(gate_errors)
        if c6 in zdjk_map:
            z = zdjk_map[c6]
            reasons.append(f"A1_zdjk({z['start_date']}..{z['end_date']})")
        if reg_let > 0:
            reasons.append(f"A2_reg_letter_10d={reg_let}")
        if (not gate_errors) and (c6 not in abn_map):
            reasons.append(f"A3_A4异动数据缺失({c6},fail-closed)")
        if abn_c.get("veto_a3") or (sp10 is not None and float(sp10) <= 0.0):
            reasons.append(f"A3_space10={float(sp10 or 0.0):.2f}%<=0")
        if abn_c.get("veto_a4") or (sp30 is not None and float(sp30) <= eng.A4_SPACE30_VETO_LE_PCT):
            reasons.append(f"A4_space30={float(sp30 or 0.0):.2f}%<=18")
        if tox_hits:
            reasons.append(f"毒丸({tox_hits[-1]})")

        if px <= 0:
            reasons.append("无实时报价")
        elif not (q_dt > last_dt and len(q_hhmm) == 4 and q_hhmm.isdigit() and q_hhmm >= "0930"):
            reasons.append(f"行情未刷新(q_dt={q_dt or '?'} {q_hhmm or '?'}<=基准{last_dt}/0930)")
        else:
            if not (RET_MIN_PCT < now_pct < RET_MAX_PCT):
                reasons.append(f"现涨跌幅{now_pct:+.2f}%不在(-9.5%,0%)")
            if o_pct >= OPEN_MAX_PCT:
                reasons.append(f"高开{o_pct:+.2f}%>=+5%")
            if h_pct >= HIGH_MAX_PCT:
                reasons.append(f"冲5板失败(最高{h_pct:+.2f}%>=+9.5%)")
            if rturn < REAL_TURN_MIN_PCT:
                reasons.append(f"真实换手{rturn:.1f}%<40%")

        rec = {
            "code": c6, "name": str(r.name), "prev_streak": int(r.streak),
            "exch": "SH" if c6.startswith("60") else "SZ",
            "q_dt": q_dt, "q_hhmm": q_hhmm,
            "reg_letter_10d": reg_let,
            "space_10d100": sp10, "space_30d200": sp30,
            "tox_hits": tox_hits,
            "open_pct": round(o_pct, 2), "high_pct": round(h_pct, 2),
            "now_px": round(px, 2), "now_pct": round(now_pct, 2),
            "amt_yi": round(amt_yi, 2), "real_turn_pct": round(rturn, 1),
            "nom_turn_pct": round(nturn, 1), "lock_top10_pct": round(lock10, 2), "real_free_yi": round(rff, 1),
            "pass": len(reasons) == 0, "reasons": reasons,
        }
        items.append(rec)
        if rec["pass"]:
            hits.append(rec)

    hits.sort(key=lambda x: x["real_turn_pct"], reverse=True)
    mkt_t, sweet_zone_ok, overheat_ge20t = None, False, False
    try:
        am = eng.compute_mkt_amt_t1(last_dt)
        mkt_t = float(am.get("mkt_amt_t") or 0.0)
        sweet_zone_ok = bool(SWEET_AMT_MIN_T <= mkt_t < SWEET_AMT_MAX_T)
        overheat_ge20t = bool(am.get("duli4b_overheat_ge20t", mkt_t >= 2.0))
    except Exception as exc:
        print(f"[WARN duli_4b] compute_mkt_amt_t1({last_dt}) 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    return {
        "strategy": "duli_4b", "version": "S6.0(V1.1)",
        "effective_period": "2026年10月起有效（尾盘14:55，[1.3T, 1.85T)甜区，>=2.0T过热提醒）",
        "base_date": last_dt, "mkt_amt_t1_t": mkt_t,
        "sweet_zone": "[1.3T, 1.85T)", "sweet_zone_ok": sweet_zone_ok,
        "overheat_ge20t": overheat_ge20t,
        "account_empty": empty_ok, "live_positions": n_pos, "available_cash": round(avail, 2),
        "switch_state": "ON", "pool_count": len(items), "hit_count": len(hits),
        "top_pick": hits[0] if hits else None, "items": items,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="独立四板 V1.1 14:55尾盘扫描器（纯4板+拒冲5板失败）")
    ap.add_argument("--live", action="store_true", help="拉取实时盘口核验")
    ap.add_argument("--asof", default=None, help="指定前日基准日 YYYY-MM-DD")
    ap.add_argument("--json", action="store_true", help="输出JSON")
    args = ap.parse_args()

    res = scan_live(args.asof)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    if res.get("mkt_amt_t1_t") is not None:
        mt = res["mkt_amt_t1_t"]
        if res.get("overheat_ge20t"):
            ov_s = f" | [>=2.0T过热提醒: T-1={mt:.2f}T]"
        elif res.get("sweet_zone_ok"):
            ov_s = f" | T-1成交={mt:.2f}T([1.3T, 1.85T)甜区)"
        else:
            ov_s = f" | T-1成交={mt:.2f}T(非[1.3T, 1.85T)甜区)"
    else:
        ov_s = ""
    print(f"=== 独立四板 {res.get('version','S6.0(V1.1)')} [{res.get('effective_period','2026年10月起有效')}] (基准={res['base_date']}{ov_s} | 开关={res['switch_state']} | 账户空仓={res['account_empty']} 持仓={res['live_positions']}) ===")
    if not res["items"]:
        print("昨日无严格 4 连板主板非ST候选。")
        return
    for x in res["items"]:
        st = "PASS" if x["pass"] else "SKIP(" + ", ".join(x["reasons"]) + ")"
        print(f"  {x['code']}({x['exch']}) {x['name']:<5s} 4B | 开={x['open_pct']:+5.2f}% 高={x['high_pct']:+5.2f}% 现={x['now_px']:.2f}({x['now_pct']:+5.2f}%) | 额={x['amt_yi']:5.2f}亿 前10锁={x['lock_top10_pct']:.1f}% 真流={x['real_free_yi']:.1f}亿 真换={x['real_turn_pct']:5.1f}% | {st}")
    if res["top_pick"] and res["account_empty"]:
        p = res["top_pick"]
        print(f"--> [14:55 命中主选] {p['code']} {p['name']} (真换={p['real_turn_pct']:.1f}%, 现={p['now_px']:.2f} / {p['now_pct']:+.2f}%)")
    elif res["top_pick"]:
        print(f"--> [命中但跳过] 账户已有 {res['live_positions']} 只在持策略仓位，不抢槽。")
    else:
        print("--> [无命中] 当前无同时满足四条件的纯4板标的（须等到 14:55 最终确认）。")


if __name__ == "__main__":
    main()
