#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Parse desktop 222-segment recognition Excel and map cleanly to 221 L3 pools."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import openpyxl
import polars as pl

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
EXCEL_PATH = Path("/Users/huaichuaibeimeng/Desktop/辨识度_222环节_游资票与机构票_20261216 (1)(1).xlsx")
L3_POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w1_excel_recognition"

DATE_RNG_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})~(\d{4}-\d{2}-\d{2})$")


def _parse_rng(val: Any) -> tuple[str | None, str | None]:
    if val in (None, "", "无", "-"):
        return None, None
    m = DATE_RNG_RE.match(str(val).strip())
    return (m.group(1), m.group(2)) if m else (None, None)


def _norm_code(val: Any) -> str | None:
    if val in (None, "", "无", "-", "空缺"):
        return None
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(6) if s.isdigit() else None


def build_mapping() -> dict[str, Any]:
    wb = openpyxl.load_workbook(EXCEL_PATH, read_only=True, data_only=True)
    ws1 = wb["222环节辨识度"]
    r1 = list(ws1.iter_rows(values_only=True))
    rows = [r for r in r1[1:] if any(x is not None for x in r)]

    ws2 = wb["5连板+全名单"]
    r2 = list(ws2.iter_rows(values_only=True))
    s2_name_map: dict[str, set[str]] = {}
    s2_streaks_by_code: dict[str, list[dict[str, Any]]] = {}
    for r in r2[1:]:
        if r[0] and r[1]:
            c6, nm = str(r[0]).strip().zfill(6), str(r[1]).strip()
            s2_name_map.setdefault(nm, set()).add(c6)
            s2_streaks_by_code.setdefault(c6, []).append({
                "streak": int(r[2]) if r[2] is not None else 0,
                "start": str(r[4])[:10] if r[4] else None,
                "end": str(r[5])[:10] if r[5] else None,
            })

    pools = json.loads(L3_POOLS_JSON.read_text(encoding="utf-8"))
    seg_info: dict[str, dict[str, Any]] = {}
    for grp, l1s in pools["groups"].items():
        for l1 in l1s:
            for s in pools["l1_segments"][l1]:
                seg_info[s["seg"]] = {"group": grp, "l1": l1, "codes": {str(c).zfill(6) for c in s["codes"]}}

    sfc_names = pl.scan_parquet(SFC_PQ).select(["code6", "name"]).unique().collect()
    sfc_name_map: dict[str, set[str]] = {}
    for c, nm in zip(sfc_names["code6"].to_list(), sfc_names["name"].to_list()):
        if nm:
            sfc_name_map.setdefault(str(nm).strip(), set()).add(c)

    by_pool: dict[str, dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    for r in rows:
        excel_seg = str(r[2]).strip()
        pool_seg = "丝杠与执行器" if excel_seg in ("丝杠", "执行器总成") else excel_seg
        assert pool_seg in seg_info, f"Unmapped segment: {excel_seg}"

        yz_code = _norm_code(r[7])
        yz_s, yz_e = _parse_rng(r[11])
        nm19 = str(r[19]).strip() if r[19] not in (None, "", "无", "-") else None
        yz19_code = None
        if nm19:
            if nm19 == str(r[4] or "").strip() and yz_code:
                yz19_code = yz_code
            else:
                cands = s2_name_map.get(nm19, set()) | sfc_name_map.get(nm19, set())
                in_p = [c for c in cands if c in seg_info[pool_seg]["codes"]]
                yz19_code = in_p[0] if len(in_p) == 1 else sorted(cands)[0]
        yz19_s, yz19_e = _parse_rng(r[21])
        jg_code = _norm_code(r[23])
        jq_code = _norm_code(r[27])
        jq_s, jq_e = _parse_rng(r[29])

        entry = by_pool.setdefault(pool_seg, {
            "pool_seg": pool_seg, "group": seg_info[pool_seg]["group"], "l1": seg_info[pool_seg]["l1"],
            "excel_segs": [], "youzi": [], "youzi_2019": [], "jigou": [], "jingqi": [],
        })
        entry["excel_segs"].append(excel_seg)
        if yz_code:
            entry["youzi"].append({"code": yz_code, "name": str(r[4]), "start": yz_s, "end": yz_e, "in_pool": yz_code in seg_info[pool_seg]["codes"]})
        if yz19_code:
            entry["youzi_2019"].append({"code": yz19_code, "name": nm19, "start": yz19_s, "end": yz19_e, "in_pool": yz19_code in seg_info[pool_seg]["codes"]})
        if jg_code:
            entry["jigou"].append({"code": jg_code, "name": str(r[5]), "in_pool": jg_code in seg_info[pool_seg]["codes"]})
        if jq_code:
            entry["jingqi"].append({"code": jq_code, "name": str(r[6]), "start": jq_s, "end": jq_e, "in_pool": jq_code in seg_info[pool_seg]["codes"]})
        audit_rows.append({
            "excel_seg": excel_seg, "pool_seg": pool_seg, "group": seg_info[pool_seg]["group"],
            "yz_code": yz_code or "", "yz_end": yz_e or "", "yz19_code": yz19_code or "", "yz19_end": yz19_e or "",
            "jg_code": jg_code or "", "jq_code": jq_code or "", "jq_end": jq_e or "",
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "excel_222_parsed.json").write_text(json.dumps(by_pool, ensure_ascii=False, indent=2), encoding="utf-8")
    pl.DataFrame(audit_rows).write_csv(OUT_DIR / "excel_mapping_audit.csv")
    return by_pool


if __name__ == "__main__":
    res = build_mapping()
    print(f"Mapped {len(res)} pools successfully.")
