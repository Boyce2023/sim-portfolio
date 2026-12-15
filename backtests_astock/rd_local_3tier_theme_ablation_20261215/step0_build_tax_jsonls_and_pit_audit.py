#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_tax_jsonls_and_pit_audit.py — Build counterfactual local 3-tier JSONLs & run PIT/coverage/truncation audits."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches")
OUT_DIR = Path(__file__).resolve().parent
TAX_DIR = OUT_DIR / "_cache/tax_jsonls"
TAX_DIR.mkdir(parents=True, exist_ok=True)

S7B_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
if str(S7B_DIR) not in sys.path:
    sys.path.insert(0, str(S7B_DIR))

from _s7b_common import load_daily_ashare  # noqa: E402
from _s7b_kpl_trackers import build_tracker_1to2_3to4  # noqa: E402

KPL_ORIG = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
SW_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
LM_PQ = SIM / "data/local_stock_theme_master.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

ST_PLATES = {"ST板块", "ST摘帽", "退市整理"}
KEEP_KPL_SKIP = {"其他"}


def _build_sw2014_crosswalk(sw_cut: pd.DataFrame, col: str) -> dict[str, str]:
    sw21 = sw_cut[sw_cut["is_sw2021"]].copy()
    sw14 = sw_cut[~sw_cut["is_sw2021"]].copy()
    if sw21.empty or sw14.empty:
        return {}
    sw21_top = sw21.sort_values(["code", "sd"], kind="mergesort").drop_duplicates("code", keep="first")[["code", col]].rename(columns={col: "v21"})
    sw14_top = sw14.sort_values(["code", "sd"], kind="mergesort").drop_duplicates("code", keep="last")[["code", "industry_code"]]
    m = sw14_top.merge(sw21_top, on="code", how="inner")
    m = m[m["v21"].notna()]
    if m.empty:
        return {}
    cw = (
        m.groupby(["industry_code", "v21"]).size().reset_index(name="cnt")
        .sort_values(["industry_code", "cnt", "v21"], ascending=[True, False, True], kind="mergesort")
        .drop_duplicates("industry_code", keep="first")
    )
    return dict(zip(cw["industry_code"].astype(str), cw["v21"].astype(str)))


class SWPitResolver:
    """Strictly causal (start_date <= dt <= end_date, filtered by start_date <= cutoff) SW1/SW2/SW3 lookup."""

    def __init__(self, cutoff: str) -> None:
        self.cutoff = str(cutoff)[:10]
        sw = pd.read_parquet(SW_PQ, columns=["code", "industry_code", "sw1", "sw2", "sw3", "start_date", "end_date", "is_sw2021"])
        sw["code"] = sw["code"].astype(str).str.zfill(6)
        sw["sd"] = sw["start_date"].astype(str).str[:10]
        sw["ed"] = sw["end_date"].fillna("9999-12-31").astype(str).str[:10]
        sw["is_sw2021"] = sw["is_sw2021"].fillna(False).astype(bool)
        sw_cut = sw[sw["sd"] <= self.cutoff].copy()
        sw_cut["ed_eff"] = np.where(sw_cut["ed"] > self.cutoff, "9999-12-31", sw_cut["ed"])
        for col in ("sw1", "sw2", "sw3"):
            cw = _build_sw2014_crosswalk(sw_cut, col)
            sw_cut[f"{col}_res"] = sw_cut[col].where(sw_cut[col].notna(), sw_cut["industry_code"].astype(str).map(cw))
        sw_cut = sw_cut.sort_values(["code", "sd", "ed_eff"], kind="mergesort")
        self.hist: dict[str, tuple[list[str], list[str], list[str], list[str], list[str], list[bool]]] = {}
        tmp: dict[str, list[tuple[str, str, str, str, str, bool]]] = defaultdict(list)
        for r in sw_cut[["code", "sd", "ed_eff", "sw1_res", "sw2_res", "sw3_res", "is_sw2021"]].itertuples(index=False):
            tmp[r.code].append((
                r.sd, r.ed_eff,
                str(r.sw1_res) if pd.notna(r.sw1_res) else "",
                str(r.sw2_res) if pd.notna(r.sw2_res) else "",
                str(r.sw3_res) if pd.notna(r.sw3_res) else "",
                bool(r.is_sw2021),
            ))
        for c6, lst in tmp.items():
            self.hist[c6] = (
                [x[0] for x in lst], [x[1] for x in lst],
                [x[2] for x in lst], [x[3] for x in lst], [x[4] for x in lst], [x[5] for x in lst],
            )
        del sw, sw_cut, tmp
        gc.collect()

    def get(self, c6: str, dt: str, tier: str, direct_only: bool = False) -> str | None:
        item = self.hist.get(c6)
        if item is None:
            return None
        sds, eds, s1s, s2s, s3s, is21 = item
        idx = bisect.bisect_right(sds, dt) - 1
        if idx < 0 or dt > eds[idx]:
            return None
        if direct_only and not is21[idx]:
            return None
        val = s1s[idx] if tier == "sw1" else (s2s[idx] if tier == "sw2" else s3s[idx])
        return val if val else None


def _load_extra_zt_map(max_dt: str) -> dict[str, dict[str, str]]:
    """Load all non-ST 10cm+20cm ZT stock-days (2018-04-03..max_dt) for full ZT completeness."""
    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "name", "mkt", "is_st", "is_zt"])
    sfc["dt"] = sfc["date"].astype(str).str[:10]
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    m = (
        (sfc["dt"] >= "2021-01-04") & (sfc["dt"] <= max_dt)
        & sfc["c6"].str.startswith(("00", "60", "30", "688", "689"))
        & (sfc["mkt"] != "BJ") & (~sfc["is_st"].eq(True)) & sfc["is_zt"].eq(True)
    )
    zt_by_dt: dict[str, dict[str, str]] = defaultdict(dict)
    for r in sfc.loc[m, ["dt", "c6", "name"]].itertuples(index=False):
        nm = str(r.name or r.c6)
        if "ST" not in nm.upper() and "退" not in nm:
            zt_by_dt[r.dt][r.c6] = nm
    del sfc
    gc.collect()
    return zt_by_dt


def _load_local_master() -> dict[str, tuple[str, str, str]]:
    lm = pd.read_parquet(LM_PQ, columns=["code6", "chain", "primary_theme", "source"])
    lm["c6"] = lm["code6"].astype(str).str.zfill(6)
    return {
        r.c6: (str(r.chain or "").strip(), str(r.primary_theme or "").strip(), str(r.source or ""))
        for r in lm.itertuples(index=False)
    }


def _build_one_jsonl(
    out_path: Path,
    kpl_lines: list[tuple[str, dict[str, Any]]],
    sw_res: SWPitResolver,
    lm_map: dict[str, tuple[str, str, str]],
    zt_by_dt: dict[str, dict[str, str]],
    mode: str,
    max_dt: str = "2026-12-03",
) -> dict[str, Any]:
    """Generate one counterfactual KPL-format JSONL and collect exact remapping diagnostics."""
    stats = Counter()
    plate_ctr = Counter()
    with open(out_path, "w", encoding="utf-8") as fout:
        for dt, d in kpl_lines:
            if dt > max_dt:
                continue
            orig_st_stocks: dict[str, tuple[str, list]] = {}
            orig_nonst_best: dict[str, tuple[str, list]] = {}
            orig_nonst_all: dict[str, list[tuple[str, list]]] = defaultdict(list)
            for p in d.get("plates", []):
                pn = str(p.get("plate", "") or "").strip()
                for s in p.get("stocks", []):
                    if not s:
                        continue
                    c6 = str(s[0]).strip()[:6].zfill(6)
                    nm = str(s[1]).strip() if len(s) > 1 else ""
                    rec = [c6, nm, str(s[2]).strip() if len(s) > 2 else "", str(s[3]).strip() if len(s) > 3 else ""]
                    if pn in ST_PLATES or ("ST" in nm.upper()) or ("退" in nm):
                        if c6 not in orig_st_stocks and c6 not in orig_nonst_best:
                            orig_st_stocks[c6] = (pn if pn in ST_PLATES else "ST板块", rec)
                    else:
                        orig_nonst_all[c6].append((pn, rec))
                        if c6 not in orig_nonst_best:
                            orig_nonst_best[c6] = (pn, rec)
                        elif orig_nonst_best[c6][0] == "其他" and pn != "其他":
                            orig_nonst_best[c6] = (pn, rec)

            grouped: dict[str, list[list[str]]] = defaultdict(list)
            # Keep ST stocks in ST板块 so trackers never mix ST into industry breadth/Elo
            for c6, (st_pn, rec) in orig_st_stocks.items():
                grouped[st_pn].append(rec)
                if dt >= "2021-11-16":
                    stats["st_rows"] += 1

            inject_extra = mode not in ("sw2_kplonly",)
            all_nonst_c6 = set(orig_nonst_best.keys())
            if inject_extra and dt in zt_by_dt:
                for c6_z in zt_by_dt[dt]:
                    if c6_z not in orig_st_stocks:
                        all_nonst_c6.add(c6_z)

            if mode in ("hybrid_sw2", "hybrid_sw3"):
                fb_tier = "sw2" if mode == "hybrid_sw2" else "sw3"
                for c6 in sorted(all_nonst_c6):
                    entries = orig_nonst_all.get(c6, [])
                    non_qita = [(pn, rec) for pn, rec in entries if pn not in KEEP_KPL_SKIP and pn != ""]
                    if non_qita:
                        for pn, rec in non_qita:
                            grouped[pn].append(rec)
                            if dt >= "2021-11-16":
                                stats["kept_kpl"] += 1
                                plate_ctr[pn] += 1
                    else:
                        rec0 = list(entries[0][1]) if entries else [c6, zt_by_dt.get(dt, {}).get(c6, c6), "", ""]
                        filled = sw_res.get(c6, dt, fb_tier) or "其他"
                        rec0[2] = filled
                        grouped[filled].append(rec0)
                        if dt >= "2021-11-16":
                            stats["filled_from_sw" if filled != "其他" else "unmapped_qita"] += 1
                            plate_ctr[filled] += 1
            else:
                for c6 in sorted(all_nonst_c6):
                    orig_pn, rec = orig_nonst_best.get(c6, ("", [c6, zt_by_dt.get(dt, {}).get(c6, c6), "", ""]))
                    rec = list(rec)
                    orig_rsh = rec[2]
                    if mode == "sw1":
                        tgt = sw_res.get(c6, dt, "sw1") or "其他"
                        rsh = tgt
                    elif mode == "sw1_subsw2":
                        tgt = sw_res.get(c6, dt, "sw1") or "其他"
                        rsh = sw_res.get(c6, dt, "sw2") or tgt
                    elif mode in ("sw2", "sw2_nolg", "sw2_keeprsh", "sw2_kplonly"):
                        tgt = sw_res.get(c6, dt, "sw2") or "其他"
                        rsh = orig_rsh if (mode == "sw2_keeprsh" and orig_rsh) else tgt
                        if mode == "sw2_nolg":
                            rec[3] = ""
                    elif mode == "sw3":
                        tgt = sw_res.get(c6, dt, "sw3") or "其他"
                        rsh = tgt
                    elif mode == "chain":
                        tgt = lm_map.get(c6, ("", "", ""))[0] or "其他"
                        rsh = tgt
                    elif mode == "primary":
                        tgt = lm_map.get(c6, ("", "", ""))[1] or "其他"
                        rsh = tgt
                    else:
                        raise ValueError(mode)
                    rec[2] = rsh
                    grouped[tgt].append(rec)
                    if dt >= "2021-11-16":
                        if orig_pn == "":
                            stats["injected_zt"] += 1
                        stats["mapped" if tgt != "其他" else "unmapped_qita"] += 1
                        plate_ctr[tgt] += 1

            new_plates = [{"plate": k, "stocks": v} for k, v in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
            out_obj = {"date": dt, "plates": new_plates}
            fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")

    return {"stats": dict(stats), "unique_plates_5y": len(plate_ctr), "top10_5y": plate_ctr.most_common(10)}


def main() -> None:
    t0 = time.time()
    print("[Step0] Loading KPL JSONL, SW PIT parquet, Local Master, SFC ZTs...", flush=True)
    kpl_lines: list[tuple[str, dict[str, Any]]] = []
    with open(KPL_ORIG, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            dt = str(d.get("date", ""))[:10]
            if dt and dt <= "2026-12-03":
                kpl_lines.append((dt, d))
    kpl_lines.sort(key=lambda x: x[0])

    sw_full = SWPitResolver("2026-12-03")
    sw_t24 = SWPitResolver("2024-12-31")
    lm_map = _load_local_master()
    zt_by_dt = _load_extra_zt_map("2026-12-03")

    arms = [
        ("1a_Coarse_SW1", "sw1"),
        ("1a_Coarse_SW1_subSW2", "sw1_subsw2"),
        ("1b_Coarse_LocalChain", "chain"),
        ("2_Mid_SW2", "sw2"),
        ("2_Mid_SW2_noLg", "sw2_nolg"),
        ("2_Mid_SW2_keepRsh", "sw2_keeprsh"),
        ("2_Mid_SW2_KPLOnly", "sw2_kplonly"),
        ("3a_Fine_SW3", "sw3"),
        ("3b_Fine_LocalPrimary", "primary"),
        ("4a_Hybrid_KPL_SW2", "hybrid_sw2"),
        ("4b_Hybrid_KPL_SW3", "hybrid_sw3"),
    ]

    build_summary: dict[str, Any] = {}
    for name, mode in arms:
        jp = TAX_DIR / f"{name}.jsonl"
        build_summary[name] = _build_one_jsonl(jp, kpl_lines, sw_full, lm_map, zt_by_dt, mode, "2026-12-03")
        s = build_summary[name]["stats"]
        print(f"  Built {name:24s} | uniq_5y={build_summary[name]['unique_plates_5y']:3d} | stats={s}", flush=True)

    # Physical 2024-12-31 Truncation Audit (SW1, SW2, SW3, Hybrid_SW2)
    print("\n[Step0] Running 2024-12-31 Physical Truncation Drift Check...", flush=True)
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")
    df_d18_t24 = df_d18[df_d18["dt_str"] <= "2024-12-31"].copy()
    zt_t24 = {dt: v for dt, v in zt_by_dt.items() if dt <= "2024-12-31"}
    trunc_audit: dict[str, Any] = {}
    for name, mode in [("1a_Coarse_SW1", "sw1"), ("2_Mid_SW2", "sw2"), ("3a_Fine_SW3", "sw3"), ("4a_Hybrid_KPL_SW2", "hybrid_sw2")]:
        t_path = TAX_DIR / f"_tmp_trunc2024_{name}.jsonl"
        _build_one_jsonl(t_path, kpl_lines, sw_t24, lm_map, zt_t24, mode, "2024-12-31")
        f_lines = [ln for ln in open(TAX_DIR / f"{name}.jsonl", encoding="utf-8") if json.loads(ln)["date"] <= "2024-12-31"]
        t_lines = [ln for ln in open(t_path, encoding="utf-8")]
        assert len(f_lines) == len(t_lines), f"Line count mismatch {name}"
        byte_diffs = sum(1 for a, b in zip(f_lines, t_lines) if a != b)
        assert byte_diffs == 0, f"JSONL truncation drift in {name}: {byte_diffs} days differ!"

        tr_f = build_tracker_1to2_3to4(TAX_DIR / f"{name}.jsonl", df_d18_t24, "2024-12-31", include_empty_holidays=True)
        tr_t = build_tracker_1to2_3to4(t_path, df_d18_t24, "2024-12-31", include_empty_holidays=True)
        st_f, st_t = tr_f["stock_theme_5y"], tr_t["stock_theme_5y"]
        assert set(st_f.keys()) == set(st_t.keys())
        max_elo_d = max((abs(st_f[k]["p_elo"] - st_t[k]["p_elo"]) for k in st_f), default=0.0)
        max_sc_d = max((abs(st_f[k]["t_score_c"] - st_t[k]["t_score_c"]) for k in st_f), default=0.0)
        max_psz_d = max((abs(st_f[k]["p_sz"] - st_t[k]["p_sz"]) for k in st_f), default=0)
        assert max_elo_d == 0.0 and max_sc_d == 0.0 and max_psz_d == 0
        trunc_audit[name] = {
            "days_checked": len(f_lines), "jsonl_byte_diff_days": byte_diffs,
            "tracker_rows": len(st_f), "max_elo_diff": max_elo_d, "max_tscore_diff": max_sc_d, "max_psz_diff": max_psz_d,
        }
        t_path.unlink(missing_ok=True)
        print(f"  [TRUNC<=2024-12-31 PASS] {name:20s}: days={len(f_lines)}, byte_diff={byte_diffs}, elo_diff={max_elo_d}, sc_diff={max_sc_d}", flush=True)

    # Coverage audit on actual signal pools (active + delisted)
    print("\n[Step0] Running PIT Coverage Audit across Universe & Strategy Pools...", flush=True)
    sfc_u = pd.read_parquet(SFC_PQ, columns=["date", "code6", "mkt", "is_st"])
    sfc_u["dt"] = sfc_u["date"].astype(str).str[:10]
    sfc_u["c6"] = sfc_u["code6"].astype(str).str.zfill(6)
    sfc_u = sfc_u[(sfc_u["dt"] >= "2021-11-16") & (sfc_u["dt"] <= "2026-12-03") & sfc_u["c6"].str.startswith(("00", "60", "30", "688", "689")) & (sfc_u["mkt"] != "BJ") & (~sfc_u["is_st"].eq(True))]
    all_codes_5y = sorted(sfc_u["c6"].unique().tolist())

    import pyarrow.dataset as ds
    ad_codes = set(ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet").scanner(columns=["ticker"], filter=ds.field("date") >= pd.Timestamp("2021-01-01")).to_table().to_pandas()["ticker"].astype(str).str[:6])
    dl_df = ds.dataset(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet").scanner(columns=["date", "ticker"]).to_table().to_pandas()
    dl_df["dt"] = dl_df["date"].astype(str).str[:10]
    dl_df["c6"] = dl_df["ticker"].astype(str).str[:6]
    dl_21 = sorted(dl_df[(dl_df["dt"] >= "2021-01-01") & dl_df["c6"].str.startswith(("00", "60", "30", "688", "689"))]["c6"].unique().tolist())

    dl_sw_hit = [c for c in dl_21 if c in sw_full.hist]
    dl_sw21_hit = [c for c in dl_21 if c in sw_full.hist and any(sw_full.hist[c][5])]
    dl_lm_hit = [c for c in dl_21 if c in lm_map]
    act_sw_hit = [c for c in sorted(c for c in ad_codes if c.startswith(("00", "60", "30", "688", "689"))) if c in sw_full.hist]

    # Sample sfc_u (non-ST 10cm/20cm stock-days 2021-11-16..2026-12-03) direct vs crosswalk vs miss
    hit_direct = hit_cw = miss_sw = hit_lm = 0
    miss_codes = Counter()
    for c6, grp in sfc_u[["c6", "dt"]].groupby("c6", sort=False):
        dts_l = grp["dt"].tolist()
        for dt in dts_l:
            v_dir = sw_full.get(c6, dt, "sw2", direct_only=True)
            if v_dir is not None:
                hit_direct += 1
            else:
                v_cw = sw_full.get(c6, dt, "sw2", direct_only=False)
                if v_cw is not None:
                    hit_cw += 1
                else:
                    miss_sw += 1
                    miss_codes[c6] += 1
            if c6 in lm_map:
                hit_lm += 1

    # Also check KPL non-ST stock-days >= 2021-11-16
    kpl_nst_days = []
    for dt, d in kpl_lines:
        if dt < "2021-11-16":
            continue
        seen_dt = set()
        for p in d.get("plates", []):
            pn = str(p.get("plate", ""))
            for s in p.get("stocks", []):
                c6 = str(s[0]).strip()[:6].zfill(6)
                nm = str(s[1]) if len(s) > 1 else ""
                if pn in ST_PLATES or "ST" in nm.upper() or "退" in nm or c6 in seen_dt:
                    continue
                seen_dt.add(c6)
                kpl_nst_days.append((dt, c6))
    kpl_dir = sum(1 for dt, c6 in kpl_nst_days if sw_full.get(c6, dt, "sw2", direct_only=True) is not None)
    kpl_cw = sum(1 for dt, c6 in kpl_nst_days if sw_full.get(c6, dt, "sw2", direct_only=True) is None and sw_full.get(c6, dt, "sw2", direct_only=False) is not None)
    kpl_miss = [(dt, c6) for dt, c6 in kpl_nst_days if sw_full.get(c6, dt, "sw2", direct_only=False) is None]

    # Check delisted coverage explicitly in W4D S6 pool & S4.2 pools
    import pickle
    s42 = pickle.load(open(SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl", "rb"))
    dl_set = set(dl_21)
    s42_cov = {}
    for leg in ("1to2", "2to3", "3to4", "4to5"):
        df_l = s42["pools"][leg].get("df_all") if leg != "1to2" else s42["pools"][leg]["df_5y"]
        c_col = "c6"
        d_col = "dt"
        tot_l = len(df_l)
        dl_l = int(df_l[c_col].astype(str).str.zfill(6).isin(dl_set).sum())
        miss_l = [(str(getattr(r, d_col))[:10], str(getattr(r, c_col)).zfill(6)) for r in df_l.itertuples(index=False) if sw_full.get(str(getattr(r, c_col)).zfill(6), str(getattr(r, d_col))[:10], "sw2") is None]
        s42_cov[leg] = {"rows": tot_l, "delisted_rows": dl_l, "sw_miss": len(miss_l), "miss_sample": miss_l[:5]}

    cov_audit = {
        "active_2021_codes": len([c for c in ad_codes if c.startswith(("00", "60", "30", "688", "689"))]),
        "active_sw_covered": len(act_sw_hit),
        "delisted_2021_codes": len(dl_21),
        "delisted_sw_covered_incl_sw14": len(dl_sw_hit),
        "delisted_sw2021_covered": len(dl_sw21_hit),
        "delisted_sw2021_missing_codes": [c for c in dl_21 if c not in set(dl_sw21_hit)],
        "delisted_local_master_covered": len(dl_lm_hit),
        "sfc_stock_days_total": len(sfc_u),
        "sfc_sw_direct_pct": round(hit_direct / len(sfc_u) * 100.0, 4),
        "sfc_sw_crosswalk_days": hit_cw,
        "sfc_sw_miss_days": miss_sw,
        "sfc_sw_miss_top10_codes": miss_codes.most_common(10),
        "sfc_local_master_pct": round(hit_lm / len(sfc_u) * 100.0, 4),
        "kpl_nonst_days_total": len(kpl_nst_days),
        "kpl_sw_direct": kpl_dir,
        "kpl_sw_crosswalk": kpl_cw,
        "kpl_sw_miss": len(kpl_miss),
        "kpl_sw_miss_items": kpl_miss[:20],
        "s42_pool_coverage": s42_cov,
        "local_master_sources": pd.read_parquet(LM_PQ, columns=["source"])["source"].value_counts().to_dict(),
    }

    out_payload = {"elapsed_sec": round(time.time() - t0, 1), "build_summary": build_summary, "trunc_audit_20241231": trunc_audit, "coverage_audit": cov_audit}
    out_json = OUT_DIR / "step0_pit_coverage_and_trunc_audit.json"
    out_json.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step0 DONE in {out_payload['elapsed_sec']}s] Coverage: SFC={cov_audit['sfc_sw_direct_pct']}% (miss={miss_sw}), KPL_nonST miss={len(kpl_miss)}/{len(kpl_nst_days)}, delisted={len(dl_sw21_hit)}/{len(dl_21)} (excl={cov_audit['delisted_sw2021_missing_codes']})")
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
