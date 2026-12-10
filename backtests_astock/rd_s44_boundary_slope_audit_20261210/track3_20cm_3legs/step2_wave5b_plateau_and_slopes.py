#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_wave5b_plateau_and_slopes.py — Full Wave 5B evaluation of L1/L4/L2 plateaus & smooth slopes."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

import _t3_common as tc  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _t3_slope_specs as sp1  # noqa: E402
import _t3_slope_specs_l4l2 as sp42  # noqa: E402
import _t3_wave5b_lib as w5b  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402


def main() -> None:
    t0 = time.time()
    cache = pickle.load(open(tc.T3_DIR / "_cache_track3.pkl", "rb"))
    assets = ydl.load_all_assets()
    zdjk_fn = pa.make_strict_zdjk_checker(cache["zd_df"])
    rows: list[dict[str, Any]] = []
    diffs: list[dict[str, Any]] = []

    def _run(tag: str, **kw: Any) -> None:
        r = w5b.eval_variant(tag, cache, assets, zdjk_fn, diff_out=diffs, **kw)
        rows.extend(r)

    _run("00_BASE_S44")
    # 1) L1 specs (threshold, sw2 hard/soft/prog, ice, open_pct, C1K_OV, amt, turn, internal slopes)
    for tag, fn_l1, ov21 in sp1.make_l1_specs() + sp1.make_l1_extra_specs():
        _run(tag, fn_l1=fn_l1, apply_l1_ov_2124=ov21)
    # 2) L4 specs (threshold, ice hard/soft/prog, sw2 hard/soft/prog, open_pct, C1K_OV, V1.1 slopes, B1 decay)
    for tag, fn_l4, use_ext in sp42.make_l4_specs() + sp42.make_l4_factor_slope_specs():
        _run(tag, fn_l4=fn_l4, use_l4_ext_2124=use_ext)
    # 3) L2 specs (threshold, sw2, ice, C2 hard/soft, rk_wt/quad1/nolead slopes)
    l2_all = sp42.make_l2_specs()
    for tag, fn_l2 in l2_all:
        t_floor = float(tag.split("_")[-1]) if tag.startswith("L2_THR_") else 70.0
        _run(tag, fn_l2=fn_l2, l2_thr_floor=t_floor)
    # 4) Cross-leg joint guard & combo checks
    for pen in (4.0, 5.0, 8.0):
        def _l1_p(d: pd.DataFrame, _p: float = pen) -> tuple[np.ndarray, np.ndarray]:
            sc = d["score"].to_numpy(float) - np.where(d["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0, _p, 0.0)
            km = sc >= 70.0
            if sp1._is25(d): km &= ~d["is_ov_veto"].to_numpy(bool)
            return km, sc
        _run(f"JNT_SW2_SOFT_-{int(pen)}", fn_l1=_l1_p, fn_l4=lambda d, _p=pen: sp42._l4_recalc(d, sw_thr=999.0, sw_pen_fn=lambda sw: np.where(sw >= 4.0, _p, 0.0)))
    # Check 0-diff identity assertions on THR_70.0 specs
    df_r = pd.DataFrame(rows)
    for chk_tag in ("L1_THR_70.0", "L4_THR_70.0", "L2_THR_70.0"):
        sub = df_r[df_r["tag"] == chk_tag]
        assert (sub["drop_n"] == 0).all() and (sub["add_n"] == 0).all(), f"Parity fail on {chk_tag}:\n{sub}"
    df_r.to_csv(tc.T3_DIR / "track3_wave5b_results.csv", index=False)
    pd.DataFrame(diffs).to_csv(tc.T3_DIR / "track3_wave5b_diffs.csv", index=False)
    print(f"[Step2 DONE in {time.time()-t0:.1f}s] variants={df_r['tag'].nunique()}, rows={len(df_r)}, diffs={len(diffs)}")


if __name__ == "__main__":
    main()
