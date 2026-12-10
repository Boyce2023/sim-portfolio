#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_jw_assembler.py — Load joint cache, assemble full 11-strat M2/M3 pools & eval variants."""
from __future__ import annotations

import pickle
from typing import Any

import pandas as pd

import _jw_common as jwc  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _jw_builders_t1 as jb1  # noqa: E402
import _jw_builders_t2 as jb2  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402


def load_joint_base() -> dict[str, Any]:
    """Load _cache_joint.pkl plus runtime assets, zdjk_fn and safe jiushi hook."""
    base = pickle.load(open(jwc.CACHE_DIR / "_cache_joint.pkl", "rb"))
    base["assets"] = ydl.load_all_assets()
    base["zdjk_fn"] = pa.make_strict_zdjk_checker(base["zd_df"])
    jb2.install_safe_jiushi_hook(base["px20"])
    return base


def _split_pfx(flags: set[str], pfx: str) -> set[str]:
    return {f for f in flags if f.startswith(pfx)}


def assemble_joint_dfs(
    base: dict[str, Any],
    main_flags: set[str] | None = None,
    wide_flags: set[str] | None = None,
    sh_cb_mode: str = "pack_BASE",
    use_pack_fg: bool = True,
    k_cap: int | None = None,
    k_col: str = "k_wide",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble exact 80bps M2 (21-24) and M3 (25-26) pools for any Main/Wide rule configuration."""
    mflags, wflags = set(main_flags or ()), set(wide_flags or ())
    a3_thr = 0.0
    a4_thr = 20.0 if ("G_A4_20" in mflags) else (18.0 if ("G_A4_18" in mflags) else 15.0)

    d12 = jb1.build_1to2_joint(base, _split_pfx(mflags, "S12_"), _split_pfx(wflags, "S12_"), a3_thr, a4_thr)
    d23 = jb1.build_2to3_joint(base, _split_pfx(mflags, "S23_"), _split_pfx(wflags, "S23_"), a3_thr, a4_thr)
    d34 = jb1.build_3to4_joint(base, _split_pfx(mflags, "S34_"), _split_pfx(wflags, "S34_"), a3_thr, a4_thr)
    d45 = jb1.build_4to5_joint(base, _split_pfx(mflags, "S45_"), _split_pfx(wflags, "S45_"), a3_thr, a4_thr)
    dsh = jb2.build_shigh_joint(base, _split_pfx(mflags, "SH_"), _split_pfx(wflags, "SH_"), sh_cb_mode, a3_thr, a4_thr)
    dfg = jb2.build_fangong_joint(base, _split_pfx(mflags, "FG_"), _split_pfx(wflags, "FG_"), use_pack_narrow=use_pack_fg)

    ot2 = jb2.apply_custom_a34(base["pack_other_m2"], a3_thr, a4_thr)
    ot3 = jb2.apply_custom_a34(base["pack_other_m3"], a3_thr, a4_thr)
    for ot in (ot2, ot3):
        if not ot.empty:
            ot["is_wide"], ot["k_wide"], ot["k_nec"], ot["wide_tags"] = False, 0, 0, ""

    m20_pfxs = ("L1_", "L2_", "L4_")
    m20 = {f for f in mflags if f.startswith(m20_pfxs)}
    w20 = {f for f in wflags if f.startswith(m20_pfxs)}
    c21 = jb3.build_20cm_joint(base, False, m20, w20, a3_thr, a4_thr, k_cap=k_cap, k_col=k_col)
    c25 = jb3.build_20cm_joint(base, True, m20, w20, a3_thr, a4_thr, k_cap=k_cap, k_col=k_col)

    non20_parts = [d12, d23, d34, d45, dsh, dfg]
    m2_non20 = [df[df["buy_date"] < "2025-01-01"] for df in non20_parts if not df.empty]
    m3_non20 = [df[df["buy_date"] >= "2025-01-01"] for df in non20_parts if not df.empty]
    v2 = pd.concat(m2_non20 + [ot2, c21], ignore_index=True)
    v3 = pd.concat(m3_non20 + [ot3, c25], ignore_index=True)
    if k_cap is not None:
        v2 = v2[(~v2["is_wide"].fillna(False)) | (v2[k_col].fillna(1) <= k_cap)].copy()
        v3 = v3[(~v3["is_wide"].fillna(False)) | (v3[k_col].fillna(1) <= k_cap)].copy()
    return v2.reset_index(drop=True), v3.reset_index(drop=True)
