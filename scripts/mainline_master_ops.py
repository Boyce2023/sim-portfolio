#!/opt/homebrew/bin/python3.13
"""Fast query SDK & incremental maintenance CLI for the All-A Mainline Master.

Subcommands:
  stock <code6_or_name>
  mainline <l1_or_keyword> [--sub <l2>] [--top 30] [--tier T1,T2] [--date YYYY-MM-DD]
  pit --date YYYY-MM-DD [--mainline ...] [--sub ...] [--code ...] [--top 50] [--tier ...]
  regime [--mainline ...] [--months 12] [--date YYYY-MM-DD] [--window 1M|3M|6M|1Y]
  corr [--code <code6>] [--track <l2_or_kw>] [--date YYYY-MM-DD] [--window 3M] [--discoveries]
  override <json_or_path> [--no-refresh]
  stats
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = REPO_ROOT / "sim-portfolio/data/mainline_master"
WORK_DIR = REPO_ROOT / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214"

PIT_PATH = DATA_DIR / "all_a_mainline_pit_5y.parquet"
LIVE_PARQUET_PATH = DATA_DIR / "all_a_mainline_live_master.parquet"
LIVE_JSON_PATH = DATA_DIR / "all_a_mainline_live_master.json"
REGIME_PATH = DATA_DIR / "mainline_wave_regime_pit.parquet"
STOCK_CORR_PATH = DATA_DIR / "stock_track_3d_corr_pit.parquet"
TRACK_CORR_PATH = DATA_DIR / "track_track_3d_corr_pit.parquet"
OVERRIDES_PATH = DATA_DIR / "buwen_mainline_overrides.json"
OVERRIDES_LOCK = OVERRIDES_PATH.with_suffix(".lock")
TAXONOMY_PATH = WORK_DIR / "mainline_taxonomy_v1.json"
BUILDER_SCRIPT = WORK_DIR / "build_all_a_mainline_master.py"

FORBIDDEN_VAL_KEYS = {
    "pe", "ps", "pb", "roe", "gross_margin", "xsmll", "weightavg_roe",
    "target_price", "rating", "pe_ttm", "pb_mrq", "fwd_pe", "fwd_ps",
}

_LIVE_CACHE: tuple[float, dict[str, Any]] | None = None
_TAX_CACHE: tuple[float, dict[str, Any]] | None = None


def normalize_code6(raw: Any) -> str:
    s = str(raw or "").strip()
    if s.upper().endswith(".BJ"):
        return ""
    m = re.search(r"(\d{6})", s)
    if not m:
        return ""
    c = m.group(1)
    return "" if c.startswith(("4", "8", "92")) else c


def load_live_json_cached() -> dict[str, Any]:
    global _LIVE_CACHE
    if not LIVE_JSON_PATH.exists():
        raise FileNotFoundError(f"Live master JSON not built yet: {LIVE_JSON_PATH}")
    mt = LIVE_JSON_PATH.stat().st_mtime
    if _LIVE_CACHE is None or _LIVE_CACHE[0] != mt:
        _LIVE_CACHE = (mt, json.loads(LIVE_JSON_PATH.read_text(encoding="utf-8")))
    return _LIVE_CACHE[1]


def load_taxonomy_cached() -> dict[str, Any]:
    global _TAX_CACHE
    if not TAXONOMY_PATH.exists():
        return {"mainlines": []}
    mt = TAXONOMY_PATH.stat().st_mtime
    if _TAX_CACHE is None or _TAX_CACHE[0] != mt:
        _TAX_CACHE = (mt, json.loads(TAXONOMY_PATH.read_text(encoding="utf-8")))
    return _TAX_CACHE[1]



def resolve_l1_ids(keyword: str) -> list[str]:
    q = str(keyword or "").strip().lower()
    if not q:
        return []
    tax = load_taxonomy_cached()
    exact, l1_fuzzy, l2_fuzzy = [], [], []
    for m in tax.get("mainlines", []):
        l1_id = str(m["l1_id"])
        l1_name = str(m["l1_name"])
        if q == l1_id.lower() or q == l1_name.lower():
            exact.append(l1_id)
        elif q in l1_id.lower() or q in l1_name.lower():
            l1_fuzzy.append(l1_id)
        else:
            for s in m.get("subsectors", []):
                if q in str(s["l2_id"]).lower() or q in str(s["l2_name"]).lower():
                    l2_fuzzy.append(l1_id)
                    break
    return exact or l1_fuzzy or l2_fuzzy


def resolve_l2_ids(keyword: str, allowed_l1: set[str] | None = None) -> list[str]:
    q = str(keyword or "").strip().lower()
    if not q:
        return []
    tax = load_taxonomy_cached()
    exact, fuzzy = [], []
    for m in tax.get("mainlines", []):
        if allowed_l1 and m["l1_id"] not in allowed_l1:
            continue
        for s in m.get("subsectors", []):
            l2_id = str(s["l2_id"])
            l2_name = str(s["l2_name"])
            if q == l2_id.lower() or q == l2_name.lower():
                exact.append(l2_id)
            elif q in l2_id.lower() or q in l2_name.lower():
                fuzzy.append(l2_id)
    return exact or fuzzy


def _match_tier_filter(tier_arg: str | None) -> set[str] | None:
    if not tier_arg:
        return None
    toks = [t.strip().upper() for t in re.split(r"[,;\s]+", tier_arg) if t.strip()]
    mapping = {"T1": "T1_双硬核核心", "T2": "T2_中军与新切活票", "T3": "T3_弱共振慢票", "T4": "T4_边缘观察"}
    out = set()
    for t in toks:
        out.add(mapping.get(t, t))
    return out or None


def resolve_pit_date(target_date: str, parquet_path: Path = PIT_PATH) -> str:
    """Strictly resolve target_date to latest available as_of_date <= target_date (zero look-ahead)."""
    tgt = str(target_date).strip()[:10]
    dts = sorted(pd.read_parquet(parquet_path, columns=["as_of_date"])["as_of_date"].astype(str).unique())
    cands = [d for d in dts if d <= tgt]
    if not cands:
        raise ValueError(f"No PIT snapshot <= {tgt} (earliest available: {dts[0]})")
    return cands[-1]


def query_stock(code_or_name: str) -> dict[str, Any] | None:
    live = load_live_json_cached()
    stocks = live.get("stocks", {})
    c6 = normalize_code6(code_or_name)
    if c6 and c6 in stocks:
        return stocks[c6]
    q = str(code_or_name or "").strip().lower()
    for rec in stocks.values():
        if str(rec.get("name") or "").strip().lower() == q:
            return rec
    for rec in stocks.values():
        if q and q in str(rec.get("name") or "").strip().lower():
            return rec
    return None


def query_pit_snapshot(
    date: str,
    mainline: str | None = None,
    sub: str | None = None,
    code: str | None = None,
    tier: str | None = None,
    top: int = 50,
    pit_path: Path = PIT_PATH,
) -> tuple[str, pd.DataFrame]:
    """Direct PIT snapshot query with fast PyArrow row-group predicate pushdown."""
    resolved_d = resolve_pit_date(date, pit_path)
    filters: list[tuple[str, str, Any]] = [("as_of_date", "==", resolved_d)]
    c6 = normalize_code6(code) if code else ""
    if c6:
        filters.append(("code6", "==", c6))
    df = pd.read_parquet(pit_path, filters=filters)
    if mainline:
        l1s = resolve_l1_ids(mainline)
        if l1s:
            df = df[df["l1_id"].isin(l1s)]
        else:
            df = df[df["l1_name"].str.contains(mainline, case=False, na=False) | df["l2_name"].str.contains(mainline, case=False, na=False)]
    if sub:
        allowed_l1 = set(df["l1_id"].unique()) if mainline else None
        l2s = resolve_l2_ids(sub, allowed_l1)
        if l2s:
            df = df[df["l2_id"].isin(l2s)]
        else:
            df = df[df["l2_name"].str.contains(sub, case=False, na=False)]
    tiers = _match_tier_filter(tier)
    if tiers:
        df = df[df["core_tier"].isin(tiers)]
    sort_col = "rank_in_l2" if sub else ("rank_in_l1" if mainline else "total_score")
    asc = sort_col in ("rank_in_l1", "rank_in_l2")
    df = df.sort_values([sort_col, "total_score", "code6"], ascending=[asc, False, True]).reset_index(drop=True)
    if top and top > 0 and not c6:
        df = df.head(top)
    return resolved_d, df



def query_mainline(
    mainline: str,
    sub: str | None = None,
    tier: str | None = None,
    top: int = 30,
    date: str | None = None,
) -> list[dict[str, Any]]:
    if date:
        _, df = query_pit_snapshot(date=date, mainline=mainline, sub=sub, tier=tier, top=top)
        return df.to_dict("records")
    live = load_live_json_cached()
    l1s = set(resolve_l1_ids(mainline))
    l2s = set(resolve_l2_ids(sub, l1s or None)) if sub else set()
    tiers = _match_tier_filter(tier)
    rows: list[dict[str, Any]] = []
    for rec in live.get("stocks", {}).values():
        for m in rec.get("mainlines", []):
            ok_l1 = (m["l1_id"] in l1s) if l1s else (mainline.lower() in (m["l1_name"] + m["l2_name"]).lower())
            if not ok_l1:
                continue
            if sub:
                ok_l2 = (m["l2_id"] in l2s) if l2s else (sub.lower() in m["l2_name"].lower())
                if not ok_l2:
                    continue
            if tiers and m["core_tier"] not in tiers:
                continue
            rows.append({
                "code6": rec["code6"], "name": rec["name"],
                **m,
                "exact_part_work": rec.get("exact_part_work", ""),
                "override_applied": rec.get("override_applied", False),
            })
    rk_col = "rank_in_l2" if sub else "rank_in_l1"
    rows.sort(key=lambda r: (r.get(rk_col, 999999), -r.get("total_score", 0.0), r["code6"]))
    return rows[:top] if top and top > 0 else rows


def query_regime(
    mainline: str | None = None,
    months: int = 12,
    date: str | None = None,
    window: str = "3M",
) -> dict[str, Any]:
    out: dict[str, Any] = {"wave_regime": [], "track_corr_pairs": []}
    if REGIME_PATH.exists():
        reg = pd.read_parquet(REGIME_PATH)
        reg["as_of_date"] = reg["as_of_date"].astype(str).str.slice(0, 10)
        all_dts = sorted(reg["as_of_date"].unique())
        if date:
            tgt = resolve_pit_date(date, REGIME_PATH)
            sel_dts = [d for d in all_dts if d <= tgt][-months:]
        else:
            sel_dts = all_dts[-months:]
        sub = reg[reg["as_of_date"].isin(sel_dts)].copy()
        if mainline:
            l1s = resolve_l1_ids(mainline)
            sub = sub[sub["l1_id"].isin(l1s)] if l1s else sub[sub["l1_name"].str.contains(mainline, case=False, na=False)]
        sort_cols = ["as_of_date", "level", "rank_within_l1"] if "rank_within_l1" in sub.columns else ["as_of_date", "level"]
        out["wave_regime"] = sub.sort_values(sort_cols).to_dict("records")

    if TRACK_CORR_PATH.exists():
        tc = pd.read_parquet(TRACK_CORR_PATH)
        tc["as_of_date"] = tc["as_of_date"].astype(str).str.slice(0, 10)
        tgt_d = resolve_pit_date(date, TRACK_CORR_PATH) if date else sorted(tc["as_of_date"].unique())[-1]
        sub_t = tc[(tc["as_of_date"] == tgt_d) & (tc["window"] == window.upper())].copy()
        if mainline:
            l1s = resolve_l1_ids(mainline)
            if l1s:
                sub_t = sub_t[sub_t["l1_a"].isin(l1s) | sub_t["l1_b"].isin(l1s)]
        sub_t = sub_t.sort_values("corr", ascending=False).head(40)
        out["track_corr_date"] = tgt_d
        out["track_corr_window"] = window.upper()
        out["track_corr_pairs"] = sub_t.to_dict("records")
    return out


def query_3d_corr(
    code: str | None = None,
    track: str | None = None,
    date: str | None = None,
    window: str = "3M",
    discoveries: bool = False,
    top: int = 30,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    if STOCK_CORR_PATH.exists() and (code or track or discoveries):
        tgt_d = resolve_pit_date(date, STOCK_CORR_PATH) if date else sorted(
            pd.read_parquet(STOCK_CORR_PATH, columns=["as_of_date"])["as_of_date"].astype(str).unique()
        )[-1]
        filters: list[tuple[str, str, Any]] = [("as_of_date", "==", tgt_d)]
        c6 = normalize_code6(code) if code else ""
        if c6:
            filters.append(("code6", "==", c6))
        df = pd.read_parquet(STOCK_CORR_PATH, filters=filters)
        if track:
            l2s = resolve_l2_ids(track)
            df = df[df["l2_id"].isin(l2s)] if l2s else df[df["l2_name"].str.contains(track, case=False, na=False)]
        if discoveries and "pure_tape_discovery_flag" in df.columns:
            df = df[df["pure_tape_discovery_flag"] == True]
        w_col = {"1M": "corr_1m", "3M": "corr_3m", "6M": "corr_6m", "1Y": "corr_1y"}.get(window.upper(), "corr_3m")
        if w_col in df.columns:
            df = df.sort_values(w_col, ascending=False)
        res["as_of_date"] = tgt_d
        res["stock_track_corr"] = df.head(top).to_dict("records")
    if TRACK_CORR_PATH.exists() and track and not code:
        tgt_t = resolve_pit_date(date, TRACK_CORR_PATH) if date else sorted(
            pd.read_parquet(TRACK_CORR_PATH, columns=["as_of_date"])["as_of_date"].astype(str).unique()
        )[-1]
        tc = pd.read_parquet(TRACK_CORR_PATH, filters=[("as_of_date", "==", tgt_t), ("window", "==", window.upper())])
        l2s = resolve_l2_ids(track)
        if l2s:
            tc = tc[tc["track_a"].isin(l2s) | tc["track_b"].isin(l2s)]
        else:
            tc = tc[tc["track_a_name"].str.contains(track, case=False, na=False) | tc["track_b_name"].str.contains(track, case=False, na=False)]
        res["track_track_corr"] = tc.sort_values("corr", ascending=False).head(top).to_dict("records")
    return res



def apply_override(raw_arg: str, refresh_live: bool = True) -> dict[str, Any]:
    """Validate and atomically upsert Buwen override JSON, then hot-refresh live_master."""
    s_raw = raw_arg.strip()
    if s_raw.startswith(("{", "[")):
        payload = json.loads(s_raw)
    else:
        p = Path(s_raw)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Override JSON file not found: {s_raw}")
        payload = json.loads(p.read_text(encoding="utf-8"))
    items = payload if isinstance(payload, list) else [payload]

    tax = load_taxonomy_cached()
    valid_l1 = {m["l1_id"] for m in tax.get("mainlines", [])}
    l2_to_l1 = {s["l2_id"]: m["l1_id"] for m in tax.get("mainlines", []) for s in m.get("subsectors", [])}

    validated: list[dict[str, Any]] = []
    today_s = dt.date.today().isoformat()
    for rec in items:
        if not isinstance(rec, dict):
            raise ValueError("Override item must be a JSON object")
        bad_k = [k for k in rec.keys() if k.lower() in FORBIDDEN_VAL_KEYS]
        if bad_k:
            raise ValueError(f"Forbidden valuation keys in override: {bad_k}")
        c6 = normalize_code6(rec.get("code6") or rec.get("code"))
        if not c6:
            raise ValueError(f"Invalid or .BJ code6: {rec.get('code6')}")
        asgns = rec.get("assignments") or []
        norm_asgns = []
        for a in asgns:
            l1 = str(a.get("l1_id") or "")
            l2 = str(a.get("l2_id") or "")
            if not l1 and l2 in l2_to_l1:
                l1 = l2_to_l1[l2]
            if valid_l1 and l1 not in valid_l1:
                raise ValueError(f"Unknown l1_id in taxonomy: {l1}")
            if l2 and l2_to_l1 and l2 not in l2_to_l1:
                raise ValueError(f"Unknown l2_id in taxonomy: {l2}")
            norm_asgns.append({
                "l1_id": l1, "l2_id": l2,
                "weight": float(a.get("weight", 1.0) or 1.0),
                "tier_hint": str(a.get("tier_hint") or "T1_双硬核核心"),
            })
        if norm_asgns:
            tot_w = sum(a["weight"] for a in norm_asgns)
            if tot_w <= 0:
                raise ValueError("assignments weights must sum > 0")
            for a in norm_asgns:
                a["weight"] = round(a["weight"] / tot_w, 4)
            norm_asgns[0]["weight"] = round(1.0 - sum(a["weight"] for a in norm_asgns[1:]), 4)
        item = {
            "code6": c6,
            "name": str(rec.get("name") or ""),
            "effective_date": str(rec.get("effective_date") or today_s)[:10],
            "source": str(rec.get("source") or f"buwen_cli_override_{today_s.replace('-', '')}"),
            "action": str(rec.get("action") or ("pin_mainlines" if norm_asgns else "exclude_or_demote")),
            "assignments": norm_asgns,
            "exclude_l1": [str(x) for x in (rec.get("exclude_l1") or [])],
            "demote_l1": [str(x) for x in (rec.get("demote_l1") or [])],
            "non_fin_facts": dict(rec.get("non_fin_facts") or {}),
            "buwen_note": str(rec.get("buwen_note") or ""),
        }
        validated.append(item)

    OVERRIDES_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(OVERRIDES_LOCK, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if OVERRIDES_PATH.exists():
            data = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
        else:
            data = {"schema_version": "1.1.0", "owner": "Buwen", "overrides": {}}
        ovs = data.setdefault("overrides", {})
        for it in validated:
            prev = ovs.get(it["code6"], {})
            merged_nf = {**(prev.get("non_fin_facts") or {}), **it["non_fin_facts"]}
            it["non_fin_facts"] = merged_nf
            if not it["name"] and prev.get("name"):
                it["name"] = prev["name"]
            ovs[it["code6"]] = it
        data["updated_at"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        data["counts"] = {"total": len(ovs)}
        tmp = OVERRIDES_PATH.with_suffix(f".tmp.{os.getpid()}.json")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, OVERRIDES_PATH)
        fcntl.flock(lf, fcntl.LOCK_UN)

    refreshed = False
    if refresh_live and PIT_PATH.exists() and BUILDER_SCRIPT.exists():
        subprocess.run(
            ["/opt/homebrew/bin/python3.13", str(BUILDER_SCRIPT), "--mode", "live-only"],
            check=True,
        )
        refreshed = True
    return {"upserted": [x["code6"] for x in validated], "total_overrides": len(ovs), "live_refreshed": refreshed}



def compute_stats() -> dict[str, Any]:
    out: dict[str, Any] = {"checked_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    if PIT_PATH.exists():
        pf = pq.ParquetFile(PIT_PATH)
        df = pd.read_parquet(PIT_PATH)
        dts = sorted(df["as_of_date"].astype(str).unique())
        w_sum = df.groupby(["as_of_date", "code6"])["stock_ml_weight"].sum()
        bj_cnt = int(df["code6"].astype(str).str.startswith(("4", "8", "92")).sum())
        bad_cols = [c for c in df.columns if c.lower() in FORBIDDEN_VAL_KEYS]
        null_rates = {c: round(float(df[c].isna().mean()), 4) for c in df.columns if df[c].isna().any()}
        out["pit_5y"] = {
            "rows": int(pf.metadata.num_rows),
            "slices": len(dts),
            "date_range": [dts[0], dts[-1]] if dts else [],
            "n_codes": int(df["code6"].nunique()),
            "n_delisted_codes": int(df.loc[df["is_delisted"], "code6"].nunique()),
            "n_l1": int(df["l1_id"].nunique()),
            "n_l2": int(df["l2_id"].nunique()),
            "bj_rows": bj_cnt,
            "forbidden_val_cols": bad_cols,
            "max_weight_sum_err": round(float((w_sum - 1.0).abs().max()), 6) if len(w_sum) else 0.0,
            "max_null_rate": max(null_rates.values()) if null_rates else 0.0,
            "tier_dist": df["core_tier"].value_counts().to_dict(),
        }
    if LIVE_PARQUET_PATH.exists():
        lv = pd.read_parquet(LIVE_PARQUET_PATH)
        out["live_master"] = {
            "n_active_stocks": int(len(lv)),
            "n_multi_mainline": int(lv["is_multi_mainline"].sum()),
            "multi_mainline_pct": round(float(lv["is_multi_mainline"].mean() * 100), 1),
            "n_overrides_applied": int(lv["override_applied"].sum()),
            "n_deep_l2_covered": int(lv["deep_l2_covered"].sum()),
            "n_pure_tape_discoveries": int(lv["pure_tape_discovery_flag"].sum()),
            "vs_sw_diff_pct": round(float(lv["vs_sw_diff_flag"].mean() * 100), 1),
            "vs_kpl_diff_pct": round(float(lv["vs_kpl_diff_flag"].mean() * 100), 1),
            "primary_tier_dist": lv["primary_core_tier"].value_counts().to_dict(),
        }
    for name, path in [("wave_regime", REGIME_PATH), ("stock_track_3d_corr", STOCK_CORR_PATH), ("track_track_3d_corr", TRACK_CORR_PATH)]:
        if path.exists():
            pf = pq.ParquetFile(path)
            out[name] = {"rows": int(pf.metadata.num_rows), "cols": len(pf.schema.names)}
    if OVERRIDES_PATH.exists():
        ov = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
        out["overrides"] = {"count": len(ov.get("overrides", {})), "updated_at": ov.get("updated_at", "")}
    return out


def _fmt_stock(rec: dict[str, Any]) -> str:
    lines = [
        f"{rec['code6']} {rec['name']} | 现役截面:{rec['live_as_of_date']} (PIT:{rec['pit_latest_date']}) | "
        f"申万:{rec.get('sw1_2021','')}/{rec.get('sw2_2021','')} | 人工覆写:{'是' if rec.get('override_applied') else '否'} | 深库:{'是' if rec.get('deep_l2_covered') else '否'}"
    ]
    lines.append("【当前主线与排位】")
    for i, m in enumerate(rec.get("mainlines", []), 1):
        lines.append(
            f"  #{i} {m['l1_name']} / {m['l2_name']} | 权重 {m['weight']*100:.0f}% | {m['core_tier']} | "
            f"总分 {m['total_score']:.1f} (链{m['chain_score']:.1f}/盘{m['tape_score']:.1f}/扣{m['debunk_penalty']:.0f}) | "
            f"L1第{m['rank_in_l1']} L2第{m['rank_in_l2']} | 1M相关{m['corr_1m']:.2f} 3M相关{m['corr_3m']:.2f} 胜率{m['up_win_ex']*100:.0f}% 3M跃迁{m['shift_vs_3m']:+.1f}"
        )
    if rec.get("top_3d_corr_tracks"):
        t_s = " ; ".join(
            f"{x['l2_name']}(1M:{x['corr_1m']:.2f}/3M:{x['corr_3m']:.2f}/pk:{x['peak_20d_corr']:.2f}{'[盘面新发现]' if x.get('pure_tape_discovery_flag') else ''})"
            for x in rec["top_3d_corr_tracks"][:4]
        )
        lines.append(f"【3D盘面强相关赛道】 {t_s}")
    lines.append(f"【5年演进史】 {rec.get('evolution_summary','')}")
    sc = rec.get("scale_totals") or {}
    lines.append(
        f"【非财务4项】 2025营收/净利: {sc.get('rev_2025_yi')}亿 / {sc.get('np_2025_yi')}亿 | "
        f"2026Q3营收/净利: {sc.get('rev_2026q3_yi')}亿 / {sc.get('np_2026q3_yi')}亿"
    )
    lines.append(f"  业务线索: {rec.get('mainline_biz_clue','')}")
    lines.append(f"  客户供应: {rec.get('customers_suppliers_links','')}")
    lines.append(f"  产品作用: {rec.get('exact_part_work','')}")
    if rec.get("vs_sw_diff_flag") or rec.get("vs_kpl_diff_flag"):
        lines.append(f"【与申万/开盘啦差异】 {rec.get('vs_sw_diff_note','')} | {rec.get('vs_kpl_diff_note','')}")
    if rec.get("dragon_decouple_flag") or rec.get("dragon_decouple_note"):
        lines.append(f"【高度妖股脱离板块标记】 launch_l1={rec.get('launch_l1_id','')} | {rec.get('dragon_decouple_note','')}")
    if rec.get("buwen_note"):
        lines.append(f"【Buwen拍板备注】 {rec['buwen_note']}")
    return "\n".join(lines)



def _fmt_table(rows: list[dict[str, Any]], use_l2_rank: bool = False) -> str:
    if not rows:
        return "(无匹配记录)"
    hdr = f"{'排位':>4} {'代码':<6} {'名称':<8} {'L2赛道':<20} {'权%':>4} {'总分':>5} {'链分':>5} {'盘分':>5} {'3M相关':>6} {'分层':<14} {'产品作用摘要'}"
    lines = [hdr, "-" * 118]
    for r in rows:
        rk = r.get("rank_in_l2") if use_l2_rank else r.get("rank_in_l1")
        wt = r.get("weight", r.get("stock_ml_weight", 0.0))
        part = str(r.get("exact_part_work") or "").replace("\n", " ")[:32]
        lines.append(
            f"{int(rk or 0):>4} {str(r.get('code6','')):<6} {str(r.get('name',''))[:6]:<8} "
            f"{str(r.get('l2_name',''))[:16]:<20} {float(wt)*100:>4.0f} "
            f"{float(r.get('total_score',0)):>5.1f} {float(r.get('chain_score',0)):>5.1f} "
            f"{float(r.get('tape_score',0)):>5.1f} {float(r.get('corr_3m',0)):>6.2f} "
            f"{str(r.get('core_tier','')):<14} {part}"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="All-A Mainline Master query SDK & CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("stock", help="Query a stock's multi-mainline assignments, 5y history & non-fin facts")
    p_st.add_argument("target", help="6-digit stock code or Chinese name")
    p_st.add_argument("--json", action="store_true")

    p_ml = sub.add_parser("mainline", help="Query ranked stocks in a mainline L1 or sub-track L2")
    p_ml.add_argument("target", help="l1_id or keyword")
    p_ml.add_argument("--sub", default=None, help="l2_id or keyword")
    p_ml.add_argument("--top", type=int, default=30)
    p_ml.add_argument("--tier", default=None, help="Comma-separated e.g. T1,T2")
    p_ml.add_argument("--date", default=None, help="Optional PIT date YYYY-MM-DD")
    p_ml.add_argument("--json", action="store_true")

    p_pit = sub.add_parser("pit", help="Strict PIT snapshot query for backtesting")
    p_pit.add_argument("--date", required=True, help="Target date YYYY-MM-DD (resolves <= date)")
    p_pit.add_argument("--mainline", default=None)
    p_pit.add_argument("--sub", default=None)
    p_pit.add_argument("--code", default=None)
    p_pit.add_argument("--tier", default=None)
    p_pit.add_argument("--top", type=int, default=50)
    p_pit.add_argument("--json", action="store_true")

    p_rg = sub.add_parser("regime", help="Query L1/L2 rotation regime & 3D track-track cross-correlations")
    p_rg.add_argument("--mainline", default=None)
    p_rg.add_argument("--months", type=int, default=6)
    p_rg.add_argument("--date", default=None)
    p_rg.add_argument("--window", default="3M", choices=("1M", "3M", "6M", "1Y"))
    p_rg.add_argument("--json", action="store_true")

    p_cr = sub.add_parser("corr", help="Query 3D stock-track or track-track cross-correlation tensors")
    p_cr.add_argument("--code", default=None)
    p_cr.add_argument("--track", default=None)
    p_cr.add_argument("--date", default=None)
    p_cr.add_argument("--window", default="3M", choices=("1M", "3M", "6M", "1Y"))
    p_cr.add_argument("--discoveries", action="store_true", help="Filter pure_tape_discovery_flag==True")
    p_cr.add_argument("--top", type=int, default=30)
    p_cr.add_argument("--json", action="store_true")

    p_ov = sub.add_parser("override", help="Upsert Buwen override JSON and hot-refresh live master")
    p_ov.add_argument("payload", help="JSON string or path to JSON file")
    p_ov.add_argument("--no-refresh", action="store_true")

    p_stat = sub.add_parser("stats", help="Health & coverage report across all master tables")
    p_stat.add_argument("--json", action="store_true")

    args = ap.parse_args()
    if args.cmd == "stock":
        rec = query_stock(args.target)
        if not rec:
            print(json.dumps({"target": args.target, "found": False}, ensure_ascii=False))
            sys.exit(1)
        print(json.dumps(rec, ensure_ascii=False, indent=2) if args.json else _fmt_stock(rec))
    elif args.cmd == "mainline":
        rows = query_mainline(args.target, sub=args.sub, tier=args.tier, top=args.top, date=args.date)
        print(json.dumps(rows, ensure_ascii=False, indent=2) if args.json else _fmt_table(rows, use_l2_rank=bool(args.sub)))
    elif args.cmd == "pit":
        rd, df = query_pit_snapshot(args.date, mainline=args.mainline, sub=args.sub, code=args.code, tier=args.tier, top=args.top)
        recs = df.to_dict("records")
        if args.json:
            print(json.dumps({"requested_date": args.date, "resolved_as_of_date": rd, "n_rows": len(recs), "rows": recs}, ensure_ascii=False, indent=2))
        else:
            print(f"[PIT截面] 请求:{args.date} -> 严格对齐:{rd} (返回 {len(recs)} 行)")
            print(_fmt_table(recs, use_l2_rank=bool(args.sub)))
    elif args.cmd == "regime":
        res = query_regime(mainline=args.mainline, months=args.months, date=args.date, window=args.window)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"【轮动状态】 共 {len(res['wave_regime'])} 条记录（最新交叉相关截面:{res.get('track_corr_date','NA')} 窗口:{res.get('track_corr_window','3M')}）")
            for r in res["wave_regime"][-24:]:
                print(f"  {r.get('as_of_date')} [{r.get('level')}] {r.get('track_name')} | 1M超额:{float(r.get('ex_ret_1m',0))*100:+.1f}% 3M超额:{float(r.get('ex_ret_3m',0))*100:+.1f}% | {r.get('regime_tag','')} | 领涨:{r.get('leader_code6','')} {r.get('leader_name','')}")
            if res["track_corr_pairs"]:
                print("【赛道间3D交叉相关 Top 15】")
                for p in res["track_corr_pairs"][:15]:
                    print(f"  {p.get('track_a_name')} <-> {p.get('track_b_name')} | corr:{float(p.get('corr',0)):.3f} co_up:{float(p.get('co_up_rate',0))*100:.0f}% lead_lag:{float(p.get('lead_lag_1d',0)):+.3f} | 簇:{p.get('cluster_id','')}")
    elif args.cmd == "corr":
        res = query_3d_corr(code=args.code, track=args.track, date=args.date, window=args.window, discoveries=args.discoveries, top=args.top)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "override":
        res = apply_override(args.payload, refresh_live=not args.no_refresh)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "stats":
        print(json.dumps(compute_stats(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
