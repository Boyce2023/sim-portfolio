#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_era_feature_hub.py — Unified PIT feature loader for SFC (T-1), Authenticity (buy_date), MLR (T-1 SW2) & derived features."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from _era_common import AUTH_PQ, MLR_PQ, SFC_PQ, SIM, assert_non_financial
from _g_common import SENTINEL_NEG1_COLS, clean_sentinel_cols

SW_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"


class EraFeatureHub:
    """Lazy-cached PIT feature server keyed to exact strategy (buy_date, sig_date, code6) universes."""
    def __init__(self, needed_buy_keys: set[tuple[str, str]], needed_sig_keys: set[tuple[str, str]]):
        self._buy_keys = needed_buy_keys
        self._sig_keys = needed_sig_keys
        self._sfc_df: pd.DataFrame | None = None
        self._auth_df: pd.DataFrame | None = None
        self._mlr_df: pd.DataFrame | None = None
        self._sw_map: dict[str, str] | None = None
        self._cache: dict[str, dict[tuple[str, str], float]] = {}

    def _ensure_sfc(self) -> pd.DataFrame:
        if self._sfc_df is None:
            raw = pd.read_parquet(SFC_PQ)
            raw["date"] = raw["date"].astype(str).str[:10]
            raw["code6"] = raw["code6"].astype(str).str.zfill(6)
            # Compute strictly PIT 5d rolling inst net & 20d mkt amt ratio BEFORE filtering keys
            raw = raw.sort_values(["code6", "date"], kind="mergesort")
            raw["t1_lhb_5d_inst_yi"] = raw.groupby("code6", sort=False)["lhb_inst_net_yi"].transform(
                lambda s: s.fillna(0.0).rolling(5, min_periods=1).sum()
            )
            mkt_d = raw.groupby("date", sort=True)["amt_yi"].sum()
            mkt_r20 = mkt_d / mkt_d.rolling(20, min_periods=5).mean()
            raw["t1_mkt_amt_ratio_20d"] = raw["date"].map(mkt_r20)
            idx = pd.MultiIndex.from_arrays([raw["date"], raw["code6"]])
            df = raw.loc[idx.isin(self._sig_keys)].copy()
            del raw
            # Precompute clean derived non-financial micro features
            amt = df["amt_yi"].replace(0, np.nan)
            df["lhb_quant_net_ratio"] = df["lhb_quant_net_yi"] / amt
            df["lhb_inst_net_ratio"] = df["lhb_inst_net_1d_yi"] / amt
            df["lhb_youzi_net_ratio"] = df["lhb_youzi_net_yi"] / amt
            df["youzi_minus_quant"] = df["lhb_youzi_net_yi"].fillna(0.0) - df["lhb_quant_net_yi"].fillna(0.0)
            df["amt_vs_20d"] = df["amt_yi"] / df["amt_20d_mean"].replace(0, np.nan)
            df["turn_vs_20d"] = df["turn_pct"] / df["turn_20d_mean"].replace(0, np.nan)
            df["is_early_seal_0945"] = ((df["first_seal_hhmm"] > 0) & (df["first_seal_hhmm"] <= 945)).astype(float)
            df["is_late_seal_1400"] = (df["first_seal_hhmm"] >= 1400).astype(float)
            df["log_real_free_mcap"] = np.log1p(df["real_free_mcap_yi"].clip(lower=0))
            df["log_amt_yi"] = np.log1p(df["amt_yi"].clip(lower=0))
            df["micro_shrunk_flag"] = ((df["real_free_mcap_yi"] < 35.0) & (df["amt_yi"] < 3.0)).astype(float)
            df["amt_tiny_3yi"] = (df["amt_yi"] < 3.0).astype(float)
            df["amt_mega_30yi"] = (df["amt_yi"] >= 30.0).astype(float)
            df["cap_large_80yi"] = (df["real_free_mcap_yi"] >= 80.0).astype(float)
            df["turn_low_5pct"] = (df["turn_pct"] < 5.0).astype(float)
            df["seal_tiny_015"] = ((df["seal_ratio"] > 0) & (df["seal_ratio"] < 0.015)).astype(float)
            df["lasa_high_15"] = (df["lhb_lasa_buy_pct"] >= 15.0).astype(float)
            df["margin_x_inst_pos"] = ((df["margin_elig"].fillna(0) > 0.5) & (df["lhb_inst_net_yi"].fillna(0) > 0.0)).astype(float)
            df["margin_x_rz_high10"] = ((df["margin_elig"].fillna(0) > 0.5) & (df["rz_amt_share"].fillna(0) >= 0.10)).astype(float)
            df["inst_big_05"] = (df["lhb_inst_net_yi"].fillna(0) >= 0.5).astype(float)
            df["open_mod_2_5"] = ((df["open_ret"] >= 0.02) & (df["open_ret"] <= 0.05)).astype(float)
            self._sfc_df = df.drop_duplicates(["date", "code6"], keep="last")
        return self._sfc_df

    def _ensure_auth(self) -> pd.DataFrame:
        if self._auth_df is None:
            df = clean_sentinel_cols(pd.read_parquet(AUTH_PQ))
            df["date"] = df["date"].astype(str).str[:10]
            df["code6"] = df["code6"].astype(str).str.zfill(6)
            idx = pd.MultiIndex.from_arrays([df["date"], df["code6"]])
            self._auth_df = df.loc[idx.isin(self._buy_keys)].drop_duplicates(["date", "code6"], keep="last").copy()
        return self._auth_df

    def _ensure_mlr(self) -> tuple[pd.DataFrame, dict[str, str]]:
        if self._mlr_df is None:
            sw = pd.read_parquet(SW_PQ)
            c_col = "code6" if "code6" in sw.columns else ("code" if "code" in sw.columns else sw.columns[0])
            s_col = "sw2" if "sw2" in sw.columns else [c for c in sw.columns if "sw2" in c.lower()][0]
            self._sw_map = dict(zip(sw[c_col].astype(str).str.zfill(6), sw[s_col].astype(str)))
            mr = pd.read_parquet(MLR_PQ)
            mr = mr[mr["theme_layer"] == "SW2"].copy()
            mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
            self._mlr_df = mr.drop_duplicates(["trade_date", "theme_name"], keep="last")
        return self._mlr_df, self._sw_map  # type: ignore[return-value]

    def _ensure_plugins(self) -> pd.DataFrame:
        if not hasattr(self, "_plug_df") or self._plug_df is None:
            import importlib.util, sys
            flab = SIM / "factor_lab"
            if str(flab) not in sys.path:
                sys.path.insert(0, str(flab))
            import _kit_core as kc
            mods = {}
            for fid in ("f008", "f013", "f023", "f035"):
                p = sorted((flab / "plugins").glob(f"{fid}_*.py"))[0]
                sp = importlib.util.spec_from_file_location(p.stem, p)
                m = importlib.util.module_from_spec(sp)  # type: ignore[arg-type]
                sp.loader.exec_module(m)  # type: ignore[union-attr]
                mods[fid] = m
            ex_cols = sorted({c for m in mods.values() for c in m.FACTOR_META.get("extra_sfc_cols", [])})
            sfc = kc.load_sfc(ex_cols)
            keep_cols = ["date", "code6"]
            for m in mods.values():
                sfc = m.compute_sfc_factor(sfc)
                for fc in m.FACTOR_META["factor_cols"]:
                    if fc not in keep_cols:
                        keep_cols.append(fc)
            idx = pd.MultiIndex.from_arrays([sfc["date"], sfc["code6"]])
            self._plug_df = sfc.loc[idx.isin(self._buy_keys), keep_cols].drop_duplicates(["date", "code6"], keep="last").copy()
        return self._plug_df

    def get_vector(self, source: str, col: str, dts_buy: np.ndarray, dts_sig: np.ndarray, c6s: np.ndarray) -> np.ndarray:
        """Fetch aligned float vector for a strategy universe from source in ('sfc', 'auth', 'mlr', 'plugin')."""
        assert_non_financial(col)
        ck = f"{source}::{col}"
        if ck not in self._cache:
            if source == "sfc":
                df = self._ensure_sfc()
                assert col in df.columns, f"Missing SFC col: {col}"
                self._cache[ck] = dict(zip(zip(df["date"], df["code6"]), pd.to_numeric(df[col], errors="coerce").astype(float)))
            elif source == "auth":
                df = self._ensure_auth()
                assert col in df.columns, f"Missing AUTH col: {col}"
                self._cache[ck] = dict(zip(zip(df["date"], df["code6"]), pd.to_numeric(df[col], errors="coerce").astype(float)))
            elif source == "plugin":
                df = self._ensure_plugins()
                assert col in df.columns, f"Missing PLUGIN col: {col}"
                self._cache[ck] = dict(zip(zip(df["date"], df["code6"]), pd.to_numeric(df[col], errors="coerce").astype(float)))
            elif source == "mlr":
                mr, sw_map = self._ensure_mlr()
                assert col in mr.columns, f"Missing MLR col: {col}"
                mlu = dict(zip(zip(mr["trade_date"], mr["theme_name"]), pd.to_numeric(mr[col], errors="coerce").astype(float)))
                self._cache[ck] = {k: mlu.get((k[0], sw_map.get(k[1], "")), np.nan) for k in self._sig_keys}
            else:
                raise ValueError(f"Unknown feature source: {source}")
        lu = self._cache[ck]
        dts = dts_buy if source in ("auth", "plugin") else dts_sig
        return np.array([lu.get((str(d)[:10], str(c).zfill(6)), np.nan) for d, c in zip(dts, c6s)], dtype=float)
