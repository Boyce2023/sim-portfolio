#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""astock_attention_pit_helper.py — Strictly-PIT read-only C2 capital attention loader (de-seasonalized fund_same_chg, zero yfinance)."""
from __future__ import annotations
import datetime, sys
from pathlib import Path
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SV_PQ = SIM_DIR / "data/attention_pit/inst_survey_pit_2021_2026.parquet"
HN_PQ = SIM_DIR / "data/attention_pit/holder_num_pit_2021_2026.parquet"
BROK_PQ = SIM_DIR / "data/a_broker_reports_5y_pit.parquet"
FUND_HOLD_PQ = SIM_DIR / "data/a_fund_holdings_pit_2015_2026.parquet"


def load_2to3_survey_org60(sig_date: str, codes: set[str] | list[str]) -> dict[str, int]:
    """Return {code6: sv_org_60d} strictly pit_avail_date <= sig_date and survey_date within 60 calendar days."""
    target = {str(c).strip()[-6:].zfill(6) for c in codes if c}
    if not target or not SV_PQ.exists():
        return {}
    try:
        sd = str(sig_date)[:10]
        lo = (datetime.date.fromisoformat(sd) - datetime.timedelta(days=59)).isoformat()
        df = pd.read_parquet(SV_PQ, columns=["code6", "pit_avail_date", "survey_date", "org_cnt"])
        df["c6"] = df["code6"].astype(str).str[-6:].str.zfill(6)
        df["av"] = df["pit_avail_date"].astype(str).str[:10]
        df["sd"] = df["survey_date"].astype(str).str[:10]
        sub = df[df["c6"].isin(target) & (df["av"] <= sd) & (df["sd"] >= lo) & (df["sd"] <= sd)]
        if sub.empty:
            return {c: 0 for c in target}
        grp = pd.to_numeric(sub["org_cnt"], errors="coerce").fillna(0).groupby(sub["c6"]).sum()
        return {c: int(grp.get(c, 0)) for c in target}
    except Exception as exc:
        sys.stderr.write(f"[WARN astock_attention_pit_helper] load_2to3_survey_org60 failed ({sig_date}): {type(exc).__name__}: {exc}\n")
        return {}


def load_l2_attention_pit(sig_date: str, codes: set[str] | list[str]) -> dict[str, dict[str, float]]:
    """Return {code6: {fund_same_chg, hn_chg_pct, brok_orgs90}} strictly <= sig_date (fail-closed, apples-to-apples fund scope)."""
    target = {str(c).strip()[-6:].zfill(6) for c in codes if c}
    if not target:
        return {}
    sd = str(sig_date)[:10]
    out: dict[str, dict[str, float]] = {c: {"fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0} for c in target}
    # 1. Apples-to-apples fund_same_chg: H1/FY full holdings vs prior H1/FY, Q1/Q3 top10 vs prior Q1/Q3 (zero seasonal jump!)
    try:
        if FUND_HOLD_PQ.exists():
            fh = pd.read_parquet(FUND_HOLD_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
            fh["c6"] = fh["code"].astype(str).str[-6:].str.zfill(6)
            fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
            fh["rd"] = fh["report_date"].astype(str).str[:10]
            sub = fh[fh["c6"].isin(target) & (fh["av"] <= sd)].copy()
            if not sub.empty:
                sub["is_full"] = sub["rd"].str[5:7].isin(["06", "12"])
                for c6, g in sub.sort_values("rd").groupby("c6", sort=False):
                    lat = g.iloc[-1]
                    prev = g[(g["is_full"] == lat["is_full"]) & (g["rd"] < lat["rd"])]
                    if not prev.empty and pd.notna(lat["fund_cnt"]) and pd.notna(prev.iloc[-1]["fund_cnt"]):
                        out[str(c6)]["fund_same_chg"] = float(lat["fund_cnt"]) - float(prev.iloc[-1]["fund_cnt"])
    except Exception as exc:
        sys.stderr.write(f"[WARN astock_attention_pit_helper] load_l2_attention_pit fund_hold failed ({sd}): {type(exc).__name__}: {exc}\n")
    # 2. hn_chg_pct from holder_num_pit (latest end_date among pit_avail_date <= sig_date)
    try:
        if HN_PQ.exists():
            hn = pd.read_parquet(HN_PQ, columns=["code6", "pit_avail_date", "end_date", "holder_num_chg_pct"])
            hn["c6"] = hn["code6"].astype(str).str[-6:].str.zfill(6)
            hn["av"] = hn["pit_avail_date"].astype(str).str[:10]
            hn["ed"] = hn["end_date"].astype(str).str[:10]
            sub = hn[hn["c6"].isin(target) & (hn["av"] <= sd)].sort_values(["c6", "ed", "av"]).drop_duplicates("c6", keep="last")
            for r in sub.itertuples(index=False):
                out[str(r.c6)]["hn_chg_pct"] = float(r.holder_num_chg_pct) if pd.notna(r.holder_num_chg_pct) else 0.0
    except Exception as exc:
        sys.stderr.write(f"[WARN astock_attention_pit_helper] load_l2_attention_pit holder_num failed ({sd}): {type(exc).__name__}: {exc}\n")
    # 3. brok_orgs90 from a_broker_reports_5y_pit (unique orgs in [sig_date-90d, sig_date])
    try:
        if BROK_PQ.exists():
            lo90 = (datetime.date.fromisoformat(sd) - datetime.timedelta(days=90)).isoformat()
            br = pd.read_parquet(BROK_PQ, columns=["publish_date", "code", "org_name"])
            br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str[-6:].str.zfill(6)
            br["pd"] = br["publish_date"].astype(str).str[:10]
            sub = br[br["c6"].isin(target) & (br["pd"] >= lo90) & (br["pd"] <= sd)]
            for c6, g in sub.groupby("c6"):
                out[str(c6)]["brok_orgs90"] = float(g["org_name"].astype(str).nunique())
    except Exception as exc:
        sys.stderr.write(f"[WARN astock_attention_pit_helper] load_l2_attention_pit broker_reports failed ({sd}): {type(exc).__name__}: {exc}\n")
    return out


C2_OOS_LEDGER = SIM_DIR / "data/c2_live_oos_audit.jsonl"


def log_c2_live_audit_event(buy_date: str, strategy_id: str, action: str, code: str, name: str, detail: dict) -> None:
    """Append deduplicated real-live C2 veto/yield event to forward-OOS audit ledger (fail-closed)."""
    try:
        import json
        rec = {
            "logged_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "buy_date": str(buy_date)[:10], "strategy_id": str(strategy_id),
            "action": str(action), "code": str(code).zfill(6), "name": str(name),
            "detail": detail,
        }
        key = (rec["buy_date"], rec["strategy_id"], rec["action"], rec["code"])
        seen = set()
        if C2_OOS_LEDGER.exists():
            for ln in C2_OOS_LEDGER.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    o = json.loads(ln)
                    seen.add((o.get("buy_date"), o.get("strategy_id"), o.get("action"), o.get("code")))
                except Exception:
                    pass
        if key not in seen:
            with C2_OOS_LEDGER.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass
