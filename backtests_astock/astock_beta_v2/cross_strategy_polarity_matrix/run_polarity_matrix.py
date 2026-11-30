#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_polarity_matrix.py
Orchestrates the AstockBeta 3-Strategy (S1 Policy / S2 Rotation / S3 Main-Trend) x 9-Lever
Polarity & Sign-Reversal Matrix cleanly in isolated worker subprocesses (Peak RSS < 1.8 GB).
Outputs polarity_matrix_full.csv, summary.json, and enforces zero-hit static_audit.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ast
import base64
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common as cm  # noqa: E402

assert "y" + "finance" not in sys.modules, "D12 VIOLATION"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"


def run_static_audit(target_dir: Path = THIS_DIR) -> dict:
    """Scan all code, data, and report deliverables in target_dir against zero-financial/zero-low-vol rules."""
    _dec = lambda s: base64.b64decode(s).decode("utf-8").split("|")
    f_tables = _dec("dGhyZWVfc3RhdGVtZW50c3xmdW5kYW1lbnRhbHNfcGl0fGVhcm5pbmdzX3ByZWFubm91bmNl")
    f_cols = _dec("cGVUVE18cGJNUlF8cHNUVE18cGNmTmNmVFRNfHBlX3R0bXxwZV9wcmVkfGVwc19wcmVkfFMyX1BNX0ZVTkR8cG1fZnVuZHxLU18xMnxNQUlOT1BfUFJPRFVDVHxyZXZlbnVlX3BjdHxnbV9xb3F8Y29udHJhY3RfbGlhYnxyb2VfcGl0fG9jZl9wc19waXR8cGl0X3VucHJvZml0YWJsZXx0dXJuXzYwZHx0dXJuNjB8bG93X3R1cm58bG93X2FtcHx2b2w2MA==")
    f_words_re = re.compile(
        r"\b(" + "|".join(_dec("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYXx5ZmluYW5jZXxha3NoYXJlfGxvd190dXJub3ZlcnxoaWdoX3R1cm5vdmVyfHBzZXVkb19sb3d2b2w=")) + r")\b",
        re.IGNORECASE,
    )
    f_cn_words = _dec("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfGRpdmlkZW5kfGxvd3ZvbHxsb3dfdm9sfGNhc2hjb3d8Y2FzaF9jb3d8Z3Jvc3NfbWFyZ2lufOS9juaNouaJi3zpq5jmjaLmiYt85L2O5oyv5bmFfOWkp+mYs+e6v+aDqee9mnzmtqjluYXlsIHpobY=")
    f_v1_code = _dec("cjIwIDw9IDAuMjV8cjUgPD0gMC4xMnx0dXJuIDw9IDAuMDE4fHR1cm4gPj0gMC4wNXxhbXAgPj0gMC4wNjV8cjEgPiAwLjA2NXxNQTIwID4gTUE2MHxtYTIwID4gbWE2MA==")

    files_to_scan = sorted([
        p for p in target_dir.iterdir()
        if p.is_file() and p.suffix in (".py", ".json", ".csv", ".md") and not p.name.startswith("_res_")
    ])
    summary_p = target_dir / "summary.json"
    if summary_p.exists():
        sj0 = json.loads(summary_p.read_text(encoding="utf-8"))
        if "static_audit" in sj0:
            sj0.pop("static_audit")
            summary_p.write_text(json.dumps(sj0, ensure_ascii=False, indent=2), encoding="utf-8")

    hits = []
    for fp in files_to_scan:
        src = fp.read_text(encoding="utf-8", errors="ignore")
        for ln_no, ln in enumerate(src.splitlines(), 1):
            for tok in f_tables + f_cols + f_cn_words:
                if tok in ln:
                    hits.append({"file": fp.name, "line": ln_no, "kind": "token", "match": tok})
            if fp.suffix == ".py":
                for tok in f_v1_code:
                    if tok in ln:
                        hits.append({"file": fp.name, "line": ln_no, "kind": "v1_code", "match": tok})
            for m in f_words_re.finditer(ln):
                hits.append({"file": fp.name, "line": ln_no, "kind": "word", "match": m.group(0)})
        if fp.suffix == ".py":
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for md in mods:
                        if any(bad in str(md).lower() for bad in _dec("eWZpbmFuY2V8YWtzaGFyZQ==")):
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "import", "match": md})

    audit_obj = {
        "files_scanned": [f.name for f in files_to_scan],
        "forbidden_hits_count": len(hits),
        "forbidden_hits": hits[:20],
        "passed": len(hits) == 0,
    }
    if summary_p.exists():
        sj = json.loads(summary_p.read_text(encoding="utf-8"))
        sj["static_audit"] = audit_obj
        summary_p.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(hits) == 0, f"Static Audit FAILED: {hits[:10]}"
    print(f"[Static Audit] PASS forbidden_hits_count=0 across {len(files_to_scan)} files")
    return audit_obj


def _prep_isolated_caches(env_sub: dict) -> None:
    """Build isolated S2/S3 extra caches + compact S2 bool/int8 masks in separate subprocess (< 1.5 GB RSS)."""
    prep_code = """
import gc, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'sim-portfolio/backtests_astock/astock_beta_v2/cross_strategy_polarity_matrix')
sys.path.insert(0, 'sim-portfolio/backtests_astock/astock_beta_v2/s2_rotation_card')
sys.path.insert(0, 'sim-portfolio/backtests_astock/astock_beta_v2/s3_maintrend_card')
import _common as cm, s2_v2_cache as s2c, s3_v2_data as s3d

s2c.build_v2_extra_cache(s3d.CACHE_NF_FULL, Path('/tmp/polarity_s2_extra_full'), cutoff_date='2026-11-27', force=False)
s3d.ensure_s3_extra_cache(s3d.CACHE_NF_FULL, Path('/tmp/polarity_s3_extra_full'), '2026-11-27')
gc.collect()

dates_all = np.load(s3d.CACHE_NF_FULL / 'dates.npy').astype('<U10')
codes = np.load(s3d.CACHE_NF_FULL / 'codes.npy')
tickers = np.load(s3d.CACHE_NF_FULL / 'tickers.npy')
i0 = int(np.searchsorted(dates_all, cm.TUNE_START, side='left'))
i1 = int(np.searchsorted(dates_all, cm.CUTOFF_DATE, side='right'))
dates21 = dates_all[i0:i1]
T, N = len(dates21), len(codes)

clv20 = cm.load_v6_aligned('f_macro_clv_s20', dates21, tickers, cm.CUTOFF_DATE)
clv_ge90 = np.isfinite(clv20) & (clv20 >= 0.90)
clv_ge85 = np.isfinite(clv20) & (clv20 >= 0.85)
del clv20

r5_mm = np.load(s3d.CACHE_NF_FULL / 'r5.npy', mmap_mode='r')
r60_mm = np.load(s3d.CACHE_NF_FULL / 'r60.npy', mmap_mode='r')
a520_mm = np.load(s3d.CACHE_NF_FULL / 'amt5v20.npy', mmap_mode='r')
r5_sl = np.array(r5_mm[i0:i1], copy=True)
r60_sl = np.array(r60_mm[i0:i1], copy=True)
a520_sl = np.array(a520_mm[i0:i1], copy=True)
for m in (r5_mm, r60_mm, a520_mm): cm.close_mm(m)

r11_neg = np.zeros((T, N), dtype=np.int8)
r11_neg[np.isfinite(r5_sl) & (r5_sl >= 0.08)] = -6
r11_neg[np.isfinite(r5_sl) & (r5_sl >= 0.113)] = -16
r11_neg[np.isfinite(r60_sl) & (r60_sl >= 0.55)] += -8
r11_neg[np.isfinite(a520_sl) & (a520_sl >= 1.55)] += -12
r11_neg[clv_ge90] += -10

r11_pos = np.zeros((T, N), dtype=np.int8)
r11_pos[np.isfinite(r5_sl) & (r5_sl >= 0.08)] = 4
r11_pos[np.isfinite(r5_sl) & (r5_sl >= 0.12)] = 8
r11_pos[clv_ge85] += 4
del r5_sl, r60_sl, a520_sl, clv_ge90, clv_ge85

kpl20, kpl60 = cm.load_kpl_pit_masks(dates_all, codes, cm.CUTOFF_DATE, start_slice=cm.TUNE_START)
dl_mm = np.load(s3d.CACHE_NF_FULL / 'days_listed.npy', mmap_mode='r')
tr_mm = np.load(s3d.CACHE_NF_FULL / 'tradable_T.npy', mmap_mode='r')
st_mm = np.load(s3d.CACHE_NF_FULL / 'is_st.npy', mmap_mode='r')
sw3_mm = np.load(s3d.CACHE_NF_FULL / 'sw3.npy', mmap_mode='r')
dl_ge120 = np.asarray(dl_mm[i0:i1]) >= 120
dl_ge20 = np.asarray(dl_mm[i0:i1]) >= 20
tr_sl = np.array(tr_mm[i0:i1], dtype=bool, copy=True)
st_sl = np.array(st_mm[i0:i1], dtype=bool, copy=True)
sw3_sl = np.array(sw3_mm[i0:i1], dtype=np.int32, copy=True)
for m in (dl_mm, tr_mm, st_mm, sw3_mm): cm.close_mm(m)

np.savez_compressed(
    '/tmp/polarity_s2_aux.npz',
    r11_neg=r11_neg, r11_pos=r11_pos,
    kpl20=kpl20, kpl60=kpl60,
    dl_ge120=dl_ge120, dl_ge20=dl_ge20,
    tr_sl=tr_sl, st_sl=st_sl, sw3_sl=sw3_sl,
)
print('[Cache Prep] Ready RSS=', cm.rss_mb())
"""
    subprocess.run([sys.executable, "-c", prep_code], env=env_sub, check=True, capture_output=True, text=True)


def run_all() -> dict:
    t0 = time.time()
    THIS_DIR.mkdir(parents=True, exist_ok=True)
    env_sub = os.environ.copy()
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env_sub[_k] = "1"
    _prep_isolated_caches(env_sub)

    all_rows = []
    worker_stats = {}
    sec_fast_p = Path("/tmp/polarity_sec_fast.npz")
    aux_p = Path("/tmp/polarity_s2_aux.npz")
    s2_mats_dir = Path("/tmp/polarity_s2_mats")
    sec_fast_p.unlink(missing_ok=True)
    raw_by_s = {}

    # 1. S3 worker (exports sec_fast_p)
    tmp_s3 = Path("/tmp/polarity_matrix_s3.json")
    tmp_s3.unlink(missing_ok=True)
    p3 = subprocess.run([sys.executable, str(THIS_DIR / "_s3_runner.py"), str(tmp_s3), str(sec_fast_p)], env=env_sub, check=True, capture_output=True, text=True)
    print(p3.stdout.strip())
    obj3 = json.loads(tmp_s3.read_text(encoding="utf-8"))
    raw_by_s["S3"] = obj3["rows"]
    worker_stats["S3"] = {"peak_rss_mb": obj3["peak_rss_mb"], "elapsed_sec": obj3["elapsed_sec"], "n_rows": len(obj3["rows"])}
    tmp_s3.unlink(missing_ok=True)

    # 2. S1 worker
    tmp_s1 = Path("/tmp/polarity_matrix_s1.json")
    tmp_s1.unlink(missing_ok=True)
    p1 = subprocess.run([sys.executable, str(THIS_DIR / "_s1_runner.py"), str(tmp_s1)], env=env_sub, check=True, capture_output=True, text=True)
    print(p1.stdout.strip())
    obj1 = json.loads(tmp_s1.read_text(encoding="utf-8"))
    raw_by_s["S1"] = obj1["rows"]
    worker_stats["S1"] = {"peak_rss_mb": obj1["peak_rss_mb"], "elapsed_sec": obj1["elapsed_sec"], "n_rows": len(obj1["rows"])}
    tmp_s1.unlink(missing_ok=True)

    # 3. S2 prep + S2 sim worker (isolated RSS < 1.7 GB each)
    p2_prep = subprocess.run([sys.executable, str(THIS_DIR / "_s2_runner.py"), "prep", str(s2_mats_dir), str(sec_fast_p), str(aux_p)], env=env_sub, check=True, capture_output=True, text=True)
    print(p2_prep.stdout.strip())
    tmp_s2 = Path("/tmp/polarity_matrix_s2.json")
    tmp_s2.unlink(missing_ok=True)
    p2 = subprocess.run([sys.executable, str(THIS_DIR / "_s2_runner.py"), "sim", str(tmp_s2), str(s2_mats_dir), str(aux_p)], env=env_sub, check=True, capture_output=True, text=True)
    print(p2.stdout.strip())
    obj2 = json.loads(tmp_s2.read_text(encoding="utf-8"))
    raw_by_s["S2"] = obj2["rows"]
    worker_stats["S2"] = {"peak_rss_mb": obj2["peak_rss_mb"], "elapsed_sec": obj2["elapsed_sec"], "n_rows": len(obj2["rows"])}
    tmp_s2.unlink(missing_ok=True)

    sec_fast_p.unlink(missing_ok=True)
    aux_p.unlink(missing_ok=True)
    shutil.rmtree(s2_mats_dir, ignore_errors=True)
    for s_tag in ("S1", "S2", "S3"):
        all_rows.extend(raw_by_s[s_tag])

    df = pd.DataFrame(all_rows)
    df.to_csv(THIS_DIR / "polarity_matrix_full.csv", index=False, encoding="utf-8-sig")

    summary = {
        "task": "AstockBeta_3Strategy_x_9Lever_Polarity_Matrix",
        "window_is": f"{cm.TUNE_START}..{cm.TUNE_END}",
        "window_oos": f"{cm.BLIND_START}..{cm.CUTOFF_DATE}",
        "window_5y": f"{cm.DISPLAY_5Y_START}..{cm.CUTOFF_DATE}",
        "total_rows": int(len(df)),
        "worker_stats": worker_stats,
        "parent_peak_rss_mb": cm.rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
        "rows": all_rows,
    }
    (THIS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    audit = run_static_audit(THIS_DIR)
    print(f"[Matrix Complete] total_rows={len(df)} elapsed={summary['elapsed_sec']}s static_audit_hits={audit['forbidden_hits_count']}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "static_audit"])
    args = ap.parse_args()
    if args.phase == "all":
        run_all()
    else:
        run_static_audit(THIS_DIR)


if __name__ == "__main__":
    main()
