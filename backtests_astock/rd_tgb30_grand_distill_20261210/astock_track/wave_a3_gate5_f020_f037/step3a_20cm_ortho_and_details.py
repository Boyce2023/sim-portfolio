#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3a_20cm_ortho_and_details.py — Check 20cm internal orthogonality & exact Gate 5 candidate hits."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _a3_common as ac  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import _q32_helpers as qh  # noqa: E402


def main() -> None:
    pack = pickle.load(open(ac.W2B_DIR / "_cache_w2b.pkl", "rb"))
    l1 = pack["l1"].copy().reset_index(drop=True)
    l2 = qh.attach_l2_seesaw_5y(pack["l2"]).copy().reset_index(drop=True)
    l4 = pack["l4"].copy().reset_index(drop=True)
    tp = (
        set(zip(l1["dt"].astype(str).str[:10], l1["c6"].astype(str).str.zfill(6)))
        | set(zip(l2["dt"].astype(str).str[:10], l2["c6"].astype(str).str.zfill(6)))
        | set(zip(l4["dt"].astype(str).str[:10], l4["c6"].astype(str).str.zfill(6)))
    )
    _, lus = ac.build_lu_all(["F020", "F025", "F029", "F031", "F034"], target_pairs=tp)

    checks = [
        ("F020", "mkt_ldr_fail_t1", "L1", l1),
        ("F029", "t2_ho_dump_before_zt", "L4", l4),
        ("F031", "t1_mem_gene4", "L4", l4),
        ("F029", "t2_ho_dump_before_zt", "L2", l2),
        ("F025", "rebound_1b_gap4", "L2", l2),
        ("F034", "t1_yizi_leak_vol", "L2", l2),
    ]
    num_exclude = {"dt", "c6", "name", "sig_date", "ed_use", "ex_v11_ed", "ret_use"}
    rows = []
    for fid, fkey, leg, df in checks:
        arr = np.array([lus[fid].get((str(d)[:10], str(c).zfill(6)), {}).get(fkey, 0.0) for d, c in zip(df["dt"], df["c6"])], float)
        fb = arr >= 1.0
        for col in df.columns:
            if col in num_exclude or df[col].dtype == object:
                continue
            av = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
            m = np.isfinite(arr) & np.isfinite(av)
            if m.sum() < 50 or np.std(arr[m]) < 1e-12 or np.std(av[m]) < 1e-12:
                continue
            c = float(np.corrcoef(arr[m], av[m])[0, 1])
            ab = av[m] != 0
            inter, uni = int((fb[m] & ab).sum()), int((fb[m] | ab).sum())
            rows.append({"fid": fid, "fkey": fkey, "leg": leg, "col": col, "corr": round(c, 4), "abs_corr": round(abs(c), 4), "jaccard": round(inter / uni if uni else 0.0, 4)})
    odf = pd.DataFrame(rows).sort_values(["fid", "leg", "abs_corr"], ascending=[True, True, False])
    odf.to_csv(CUR / "ortho_20cm_internal.csv", index=False)
    for (fid, leg), g in odf.groupby(["fid", "leg"], sort=False):
        print(f"=== {fid} vs {leg} TOP 5 ===")
        print(g.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
