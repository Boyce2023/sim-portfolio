#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Buwen local theme taxonomy & full-market 5000+ stock resolver (SSOT)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
TAXONOMY_JSON = ROOT / "buwen_theme_taxonomy.json"
KNOWLEDGE_JSON = ROOT / "buwen_stock_knowledge.json"
SW_PIT_PQ = ROOT / "v3_deps/sw_2021_pit_clean.parquet"
MASTER_PQ = ROOT / "local_stock_theme_master.parquet"
MASTER_CSV = ROOT / "local_stock_theme_master.csv"


def load_taxonomy() -> dict:
    return json.loads(TAXONOMY_JSON.read_text(encoding="utf-8"))


def save_taxonomy(obj: dict) -> None:
    TAXONOMY_JSON.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_master() -> pd.DataFrame:
    tax = load_taxonomy()
    overrides = tax.get("stock_overrides", {})
    sw3_rules = tax.get("sw3_default_map", {})
    know = json.loads(KNOWLEDGE_JSON.read_text(encoding="utf-8")) if KNOWLEDGE_JSON.exists() else {}
    know_map = {str(s["code"])[:6]: s for s in know.get("stocks", [])}

    sw = pd.read_parquet(SW_PIT_PQ)
    sw = sw[sw["is_sw2021"].fillna(False)].copy()
    sw["end_sort"] = sw["end_date"].fillna("9999-12-31").astype(str)
    sw = sw.sort_values(["code", "end_sort", "start_date"]).groupby("code", as_index=False).tail(1)
    sw["code6"] = sw["code"].astype(str).str[:6]

    fh = pd.read_parquet(ROOT / "a_fund_holdings_pit_2015_2026.parquet", columns=["code", "name"])
    name_map = fh.drop_duplicates("code", keep="last").assign(c6=lambda d: d["code"].astype(str).str[:6]).set_index("c6")["name"].to_dict()

    rows = []
    seen = set()
    for _, r in sw.iterrows():
        c6 = r["code6"]
        seen.add(c6)
        sw1, sw2, sw3 = str(r["sw1"] or ""), str(r["sw2"] or ""), str(r["sw3"] or "")
        ov = overrides.get(c6)
        kn = know_map.get(c6)
        if ov:
            theme, chain, role = ov["primary_theme"], ov.get("chain", ""), ov.get("role", "")
            sec, src, note = ",".join(ov.get("secondary_themes", [])), "buwen_override", ov.get("note", "")
            nm = ov.get("name") or (kn["name"] if kn else name_map.get(c6, ""))
        elif kn:
            theme, chain, role = kn.get("theme", sw3 or sw2), "认知库", kn.get("tier", "")
            sec, src, note, nm = "", "buwen_knowledge", kn.get("note", ""), kn.get("name", name_map.get(c6, ""))
        elif sw3 in sw3_rules:
            theme, chain, role = sw3_rules[sw3]["theme"], sw3_rules[sw3]["chain"], ""
            sec, src, note, nm = "", "sw3_rule", "", name_map.get(c6, "")
        else:
            theme, chain, role = sw3 or sw2, sw1, ""
            sec, src, note, nm = "", "sw3_raw", "", name_map.get(c6, "")
        rows.append((c6, nm, theme, chain, role, sec, sw1, sw2, sw3, src, note))

    for c6, ov in overrides.items():
        if c6 not in seen:
            rows.append((c6, ov.get("name", ""), ov["primary_theme"], ov.get("chain", ""), ov.get("role", ""),
                         ",".join(ov.get("secondary_themes", [])), "", "", "", "buwen_override", ov.get("note", "")))

    cols = ["code6", "name", "primary_theme", "chain", "role", "secondary_themes", "sw1", "sw2", "sw3", "source", "note"]
    out = pd.DataFrame(rows, columns=cols).sort_values("code6").reset_index(drop=True)
    out.to_parquet(MASTER_PQ, index=False)
    out.to_csv(MASTER_CSV, index=False, encoding="utf-8-sig")
    return out


def resolve_theme(code: str) -> dict:
    c6 = str(code)[:6]
    df = pd.read_parquet(MASTER_PQ)
    hit = df[df["code6"] == c6]
    return hit.iloc[0].to_dict() if len(hit) else {"code6": c6, "primary_theme": "未知", "source": "miss"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", type=str, default="")
    ap.add_argument("--set", nargs=2, metavar=("CODE", "THEME"))
    ap.add_argument("--chain", type=str, default="")
    ap.add_argument("--role", type=str, default="")
    ap.add_argument("--note", type=str, default="")
    args = ap.parse_args()
    if args.set:
        tax = load_taxonomy()
        c6, theme = args.set[0][:6], args.set[1]
        cur = tax["stock_overrides"].get(c6, {})
        cur["primary_theme"] = theme
        if args.chain: cur["chain"] = args.chain
        if args.role: cur["role"] = args.role
        if args.note: cur["note"] = args.note
        tax["stock_overrides"][c6] = cur
        save_taxonomy(tax)
        df = build_master()
        print(f"Updated {c6} -> {theme} (master rows={len(df)})")
    elif args.build:
        df = build_master()
        print(f"Built {MASTER_PQ.name}: rows={len(df)} | overrides={(df['source']=='buwen_override').sum()} | sw3_rules={(df['source']=='sw3_rule').sum()}")
    elif args.query:
        print(json.dumps(resolve_theme(args.query), ensure_ascii=False))


if __name__ == "__main__":
    main()
