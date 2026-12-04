#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_prep_swing_iv.py — Isolated subprocess (<1250 MB RSS) to extract ERBO/CM20 IS+VAL pools & V3.3 ref tags."""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w7a_common import CACHE_DIR, VAL_HI, W3B_DIR, assert_no_fwd, rss_mb


def main() -> None:
    import w6_audit_and_report as war
    import wave4b_features as w4f
    from readout_erbo import compute_erbo_readouts, get_erbo_gate
    from readout_20cm import compute_cm20_readouts, get_cm20_gate
    from scorecards_erbo_thermo import compute_erbo_thermo_scorecards
    from scorecards_20cm_thermo import compute_20cm_thermo_scorecards
    from step1_systematic_decomposition import SFC_COMPACT_COLS

    tag_p = CACHE_DIR / "v33_ref_tag_pairs.parquet"
    if not tag_p.exists():
        pairs = war.extract_ref_tag_pairs()
        pd.DataFrame(pairs, columns=["date", "ticker"]).to_parquet(tag_p, index=False)
        del pairs
        gc.collect()

    ctx = w4f.Wave4BFeatureContext(cutoff=VAL_HI, max_date_load=VAL_HI)
    cal = list(np.load(w4f.RES_CACHE / "stock_theme_pit_20261202.npz", allow_pickle=True)["cal"])

    for kind, thr, gfn, rfn, sc_fn in [
        ("erbo", 89.5, get_erbo_gate, compute_erbo_readouts, compute_erbo_thermo_scorecards),
        ("20cm", 84.0, get_cm20_gate, compute_cm20_readouts, compute_20cm_thermo_scorecards),
    ]:
        p_paths = [W3B_DIR / f"_cache/pool_{kind}_is.parquet", W3B_DIR / f"_cache/pool_{kind}_val.parquet"]
        cols = [c for c in pq.ParquetFile(p_paths[0]).schema.names if not c.startswith(("f_", "fwd_"))]
        dfk = pd.concat([pd.read_parquet(p, columns=cols) for p in p_paths], ignore_index=True)
        assert_no_fwd(dfk)
        dfk = dfk[dfk["sig_date"].astype(str) <= VAL_HI].reset_index(drop=True)
        dfk = dfk.loc[gfn(dfk)].reset_index(drop=True)
        sc_w2 = sc_fn(dfk, 0.80 if kind == "erbo" else 0.85, 0.80 if kind == "erbo" else 0.85)
        for c in sc_w2.columns:
            dfk[c] = sc_w2[c].to_numpy()
        df_pre = dfk[dfk["sc_inst_t1o"] >= (thr - 5.0)].reset_index(drop=True)
        mr = ctx.attach_to_pool(df_pre[["sig_date", "code"]], include_sfc=False)
        sfc = w4f._stream_sfc_for_keys(
            pd.DataFrame({"date": df_pre["sig_date"].astype(str), "code6": df_pre["code"].astype(str).str.zfill(6)}),
            VAL_HI, SFC_COMPACT_COLS, cal,
        )
        ro = rfn(pd.concat([df_pre, mr, sfc], axis=1))
        sc_col = "sc_w4b_erbo_base" if kind == "erbo" else "sc_w4b_cm20_h4_c5"
        sub = df_pre.loc[ro[sc_col].to_numpy() >= thr, ["sig_date", "code"]].rename(columns={"sig_date": "signal_date"})
        sub.to_parquet(CACHE_DIR / f"elig_{kind}_iv.parquet", index=False)
        del dfk, df_pre, mr, sfc, ro, sub
        gc.collect()
    import json
    from _w7a_common import W6A_DIR, W6B_DIR
    from _wave6b_scorecard import compute_wave6b_scorecard
    import w6_sim_lib as w6

    p6b = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    frz6b = json.loads((W6B_DIR / "round_9_frozen_params.json").read_text())
    sc6b = compute_wave6b_scorecard(p6b, frz6b["params"])
    p6b.loc[sc6b >= 59.0, ["sig_date", "code6"]].rename(columns={"sig_date": "signal_date", "code6": "code"}).to_parquet(CACHE_DIR / "elig_w6b_iv.parquet", index=False)
    del p6b, sc6b

    p6a = pd.read_parquet(W6A_DIR / "_cache/pool_w6_isval.parquet")
    lk6a = json.loads((W6A_DIR / "_cache/r1_r9_locked.json").read_text())
    sc6a, _, _ = w6.score_from_recipe(p6a, lk6a["recipe"], 1.0)
    p6a.loc[sc6a >= float(lk6a["standalone_thr"]), ["date", "code6"]].rename(columns={"date": "signal_date", "code6": "code"}).to_parquet(CACHE_DIR / "elig_w6a_iv.parquet", index=False)
    del p6a, sc6a
    gc.collect()

    print(f"[_w7a_prep_swing_iv] done | Peak RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0, f"RSS > 1500: {rss_mb()}"


if __name__ == "__main__":
    main()
