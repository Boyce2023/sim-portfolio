#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
supp_engine.py
Clean extension of `GrandSealEnv` & `simulate_grand_seal` inside `s1_supp_pair_triple_and_weekly1000`
supporting:
  1. Optional causal dynamic multi-sector policy cache (`_dyn_policy_cache`, zero hardcoded sector).
  2. Nonlinear pair/triple cooperation terms (`MUL`, `ADD`, `GATE_BA`, `GEOM3`, `MUL3`, `GATE_PAIR_C`).
  3. Strictly IS-locked Inverted-U sweet-spot folding (`-|rank - mu_IS*|`) on raw & steel factors.
  4. Strictly PIT `weekly1000` (`entry_date <= dates[t]`) & `etf_national_team_daily` (`date <= dates[t]`)
     regime shields / position scalers and `F152` trigger augmentation.
ZERO akshare/yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, mmap_mode='r', RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
S1_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
SEAL_DIR = S1_DIR / "s1_v4_final_seal"
SUPP_DIR = S1_DIR / "s1_supp_pair_triple_and_weekly1000"
WEEKLY_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"
NT_DAILY_PARQ = ROOT / "output/csrc_policy_100factors_20261114/national_team/etf_national_team_daily.parquet"

sys.path.insert(0, str(SEAL_DIR))
from s1_grand_seal_engine import GrandSealEnv, build_gs_entry_schedule
from w567a_sim_engine import build_entry_schedule
from wave2_burst_experiment import _cost_pair


def build_meta_for_dyn_cache(cache_dir: Path, cutoff: str | None = None) -> None:
    """Create `_meta.json` for a dynamic W2B selected cache directory matching `load_grid_context`."""
    w2b_src = S1_DIR / "w2b_550_policy_heat_buyside_factors"
    if str(w2b_src) not in sys.path:
        sys.path.insert(0, str(w2b_src))
    from w2b_common import load_grid_context
    ctx = load_grid_context(cutoff=cutoff)
    factors = sorted([p.stem for p in cache_dir.glob("*.npy")])
    meta = {
        "dates_ev": ctx["dates_ev"].tolist(),
        "codes": ctx["codes"].tolist(),
        "tickers": ctx["tickers"].tolist(),
        "shape": [int(ctx["T_ev"]), int(ctx["N"])],
        "factors": factors,
        "cutoff": cutoff or "FULL",
    }
    (cache_dir / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


class SuppEnv(GrandSealEnv):
    """Unified mmap extension supporting nonlinear coop terms, inverted-U, & PIT weekly1000 shields."""

    def __init__(
        self,
        dyn_policy_cache: Path | None = None,
        weekly_parquet: Path = WEEKLY_PARQ,
        nt_daily_parquet: Path = NT_DAILY_PARQ,
        cutoff_date: str | None = None,
        **kwargs,
    ):
        super().__init__(cutoff_date=cutoff_date, **kwargs)
        self.dyn_names: list[str] = []
        if dyn_policy_cache is not None and (dyn_policy_cache / "_meta.json").exists():
            dm = json.loads((dyn_policy_cache / "_meta.json").read_text(encoding="utf-8"))
            d_codes = dm.get("codes") or [str(x)[:6] for x in dm["tickers"]]
            d_cmap = {str(c): idx for idx, c in enumerate(d_codes)}
            d_col_idx = np.array([d_cmap.get(str(c), -1) for c in self.codes], dtype=np.int32)
            # Reuse self.w2b if same col alignment, else load separate map
            same_align = np.array_equal(d_col_idx, self.w2b_col_idx)
            self.dyn_col_idx = d_col_idx
            self.dyn_factors: dict[str, np.ndarray] = {}
            for fn in dm["factors"]:
                fp = dyn_policy_cache / f"{fn}.npy"
                if fp.exists():
                    arr = np.load(fp, mmap_mode="r")
                    if same_align and fn not in self.w2b:
                        self.w2b[fn] = arr
                    else:
                        self.dyn_factors[fn] = arr
                    self.dyn_names.append(fn)

        # Load strictly PIT Weekly1000 series aligned via entry_date <= dates[t]
        need_wcols = [
            "entry_date",
            "wp_inject_total_incl_div_mcap_12m",
            "wp_net_waterpool_incl_div_mcap_12m",
            "f5_me_exchange_surv_w30",
            "d_margin_chg_20d_mcap",
            "f3_pain_ppi_deflation",
        ]
        wdf = pd.read_parquet(weekly_parquet, columns=need_wcols)
        wdf["ent_s"] = wdf["entry_date"].astype(str).str.slice(0, 10)
        if cutoff_date is not None:
            wdf = wdf[wdf["ent_s"] <= cutoff_date]
        wdf = wdf.sort_values("ent_s").reset_index(drop=True)
        ent_arr = wdf["ent_s"].to_numpy("<U10")
        idx_w = np.searchsorted(ent_arr, self.dates, side="right") - 1
        self.wk_pit: dict[str, np.ndarray] = {}
        for col in need_wcols[1:]:
            arr_w = wdf[col].to_numpy(np.float64)
            out_w = np.where(idx_w >= 0, arr_w[np.maximum(idx_w, 0)], np.nan)
            self.wk_pit[col] = out_w

        # Load strictly causal NT daily ETF series (trade_date <= dates[t])
        nt = pd.read_parquet(nt_daily_parquet)
        nt["ds"] = nt["date"].astype(str).str.slice(0, 10)
        if cutoff_date is not None:
            nt = nt[nt["ds"] <= cutoff_date]
        nt_m = pd.DataFrame({"ds": self.dates}).merge(nt, on="ds", how="left")
        self.nt_wflow_1d = nt_m["etf_nt_weighted_flow_yi"].fillna(0.0).to_numpy(np.float64)
        self.nt_wflow_5d = nt_m["etf_nt_weighted_flow_5d_yi"].fillna(0.0).to_numpy(np.float64)
        s_min5 = pd.Series(self.nt_wflow_1d).rolling(5, min_periods=1).min().to_numpy(np.float64)
        self.nt_wflow_min5d = s_min5
        t1_f = nt_m["etf_t1_flow_yi"].fillna(0.0).to_numpy(np.float64)
        t2_f = nt_m["etf_t2_flow_yi"].fillna(0.0).to_numpy(np.float64)
        self.f152_sync = (t1_f >= 50.0) & (t2_f >= 25.0)
        self.f148_80b_dd = (self.nt_wflow_1d >= 80.0) & (self.panel["csi300_dd60"].fillna(0.0).to_numpy(np.float64) <= -0.08)

        # Register optional combined trigger variants cleanly without editing upstream caches
        if "Ladder_S1_F616" in self.triggers:
            self.triggers["Ladder_Plus_F152"] = self.triggers["Ladder_S1_F616"] | self.f152_sync
            self.triggers["Ladder_Plus_F148"] = self.triggers["Ladder_S1_F616"] | self.f148_80b_dd

        self._raw_rk_cache: dict[tuple[int, str], np.ndarray | None] = {}
        self._supp_cand_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _causal_rank01(self, t: int, fname: str) -> np.ndarray | None:
        if hasattr(self, "dyn_factors") and fname in self.dyn_factors:
            key = (t, fname)
            if key in self._rk_all_cache:
                return self._rk_all_cache[key]
            raw = np.full(self.N, np.nan, dtype=np.float64)
            vm = self.dyn_col_idx >= 0
            raw[vm] = np.array(self.dyn_factors[fname][t, self.dyn_col_idx[vm]], dtype=np.float64)
            liq = self._get_eod_liq2yi(t)
            ok = liq & np.isfinite(raw)
            cnt = int(np.sum(ok))
            if cnt < 10:
                self._rk_all_cache[key] = None
                return None
            out = np.full(self.N, np.nan, dtype=np.float64)
            out[ok] = (rankdata(raw[ok], method="average") - 0.5) / float(cnt)
            self._rk_all_cache[key] = out
            return out
        return super()._causal_rank01(t, fname)

    def _raw_field_rank01(self, t: int, field: str) -> np.ndarray | None:
        """Strictly causal T-close percentile rank over `liq_2yi & isfinite` for raw arrays."""
        key = (t, field)
        if key in self._raw_rk_cache:
            return self._raw_rk_cache[key]
        if field == "fmv":
            raw = np.array(self.fmv[t], dtype=np.float64)
        elif field == "amt_spk":
            raw = np.array(self.amt_spk[t], dtype=np.float64)
        elif field == "w6_turn":
            raw = np.array(self.w6_turn[t, self.w6_col_idx], dtype=np.float64)
        elif field == "w6_gm_qoq":
            raw = np.array(self.w6_gm_qoq[t, self.w6_col_idx], dtype=np.float64)
        elif field == "rz_ratio":
            raw = np.nan_to_num(self.rzmre_5d_yi[t], nan=0.0) / np.maximum(np.nan_to_num(self.fmv[t], nan=10.0), 10.0)
        elif field == "br_cnt_60d":
            raw = np.array(self.br_cnt_60d[t], dtype=np.float64)
        elif field == "xq_pct_20d":
            raw = np.array(self.xq_pct_20d[t], dtype=np.float64)
        elif field == "sw2_heat_z60":
            if self.sw2_flash_avail_t1[t] == 0:
                self._raw_rk_cache[key] = None
                return None
            swid = np.clip(self.sw_l2[t], 0, len(self.sw2_names) - 1)
            has_sw = (self.sw_l2[t] >= 0) & (self.sw_l2[t] < len(self.sw2_names))
            raw = np.where(has_sw, np.array(self.sw2_heat_z60_t1[t, swid], dtype=np.float64), np.nan)
        else:
            raise KeyError(f"Unknown raw field: {field}")

        liq = self._get_eod_liq2yi(t)
        ok = liq & np.isfinite(raw)
        cnt = int(np.sum(ok))
        if cnt < 10:
            self._raw_rk_cache[key] = None
            return None
        out = np.full(self.N, np.nan, dtype=np.float64)
        out[ok] = (rankdata(raw[ok], method="average") - 0.5) / float(cnt)
        self._raw_rk_cache[key] = out
        return out

    def _coop_boost(self, t: int, coop_terms: list[dict] | None, cand_idx: np.ndarray) -> np.ndarray:
        """
        Evaluate nonlinear pair/triple cooperation & IS-locked inverted-U terms cleanly.
        Zero-centered per-candidate-pool so scales stay comparable across eras & universes.
        """
        if not coop_terms or len(cand_idx) == 0:
            return np.zeros(self.N, dtype=np.float64)
        boost = np.zeros(self.N, dtype=np.float64)

        def _r(fn: str) -> np.ndarray | None:
            rk = self._causal_rank01(t, fn)
            return rk

        for term in coop_terms:
            op = term["op"]
            w = float(term["weight"])
            if abs(w) < 1e-12:
                continue
            val = np.full(self.N, np.nan, dtype=np.float64)
            if op == "MUL":
                ra, rb = _r(term["factors"][0]), _r(term["factors"][1])
                if ra is not None and rb is not None:
                    val = np.where(np.isfinite(ra) & np.isfinite(rb), ra * rb, np.nan)
                elif term.get("fallback_single", False):
                    r_only = ra if ra is not None else rb
                    if r_only is not None:
                        val = 0.5 * r_only
            elif op == "ADD":
                ra, rb = _r(term["factors"][0]), _r(term["factors"][1])
                if ra is not None and rb is not None:
                    val = np.where(np.isfinite(ra) & np.isfinite(rb), 0.5 * (ra + rb), np.nan)
                elif ra is not None or rb is not None:
                    val = ra if ra is not None else rb
            elif op == "GATE_BA":
                ra, rb = _r(term["target"]), _r(term["gate"])
                thr = float(term.get("thr", 0.70))
                if ra is not None and rb is not None:
                    val = np.where(np.isfinite(ra) & np.isfinite(rb), np.where(rb >= thr, ra, 0.2 * ra), np.nan)
                elif term.get("fallback_single", False) and ra is not None:
                    val = 0.5 * ra
            elif op == "GEOM3":
                rs = [_r(fn) for fn in term["factors"]]
                if all(r is not None for r in rs):
                    fin = np.isfinite(rs[0]) & np.isfinite(rs[1]) & np.isfinite(rs[2])
                    val = np.where(fin, np.cbrt(np.maximum(rs[0] * rs[1] * rs[2], 0.0)), np.nan)
                elif term.get("fallback_active", False):
                    act = [r for r in rs if r is not None]
                    if len(act) == 2:
                        fin = np.isfinite(act[0]) & np.isfinite(act[1])
                        val = np.where(fin, np.sqrt(np.maximum(act[0] * act[1], 0.0)), np.nan)
                    elif len(act) == 1:
                        val = act[0]
            elif op == "MUL3":
                rs = [_r(fn) for fn in term["factors"]]
                if all(r is not None for r in rs):
                    fin = np.isfinite(rs[0]) & np.isfinite(rs[1]) & np.isfinite(rs[2])
                    val = np.where(fin, rs[0] * rs[1] * rs[2], np.nan)
                elif term.get("fallback_active", False):
                    act = [r for r in rs if r is not None]
                    if len(act) == 2:
                        fin = np.isfinite(act[0]) & np.isfinite(act[1])
                        val = np.where(fin, 0.5 * act[0] * act[1], np.nan)
                    elif len(act) == 1:
                        val = 0.25 * act[0]
            elif op == "GATE_PAIR_C":
                ra, rb = _r(term["gate_pair"][0]), _r(term["gate_pair"][1])
                rc = _r(term["target"])
                thr = float(term.get("thr", 0.70))
                if ra is not None and rb is not None and rc is not None:
                    fin = np.isfinite(ra) & np.isfinite(rb) & np.isfinite(rc)
                    gp = 0.5 * (ra + rb)
                    val = np.where(fin, np.where(gp >= thr, rc, 0.2 * rc), np.nan)
            elif op == "INV_U_RAW":
                rk = self._raw_field_rank01(t, term["field"])
                mu = float(term["mu"])
                if rk is not None:
                    val = np.where(np.isfinite(rk), -np.abs(rk - mu), np.nan)
            elif op == "INV_U_STEEL":
                rk = _r(term["factor"])
                mu = float(term["mu"])
                if rk is not None:
                    val = np.where(np.isfinite(rk), -np.abs(rk - mu), np.nan)
            else:
                raise ValueError(f"Unknown coop op: {op}")

            # Zero-center across finite elements inside liq2yi pool (strictly causal T-close)
            sub_v = val[cand_idx]
            fin_s = np.isfinite(sub_v)
            if np.any(fin_s):
                m_c = float(np.mean(sub_v[fin_s]))
                boost[cand_idx] += w * np.where(fin_s, sub_v - m_c, 0.0)
        return boost

    def get_supp_candidates(
        self,
        t: int,
        archetype: str,
        abl_cfg: dict | None = None,
        w2b_weights: dict[str, float] | None = None,
        w3b_recipe: dict | None = None,
        coop_terms: list[dict] | None = None,
        plateau_mult: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not coop_terms:
            return self.get_gs_candidates(
                t, archetype, abl_cfg=abl_cfg, w2b_weights=w2b_weights,
                w3b_recipe=w3b_recipe, plateau_mult=plateau_mult,
            )
        key = (
            t, archetype,
            json.dumps(abl_cfg or {}, sort_keys=True),
            json.dumps(w2b_weights or {}, sort_keys=True),
            json.dumps(w3b_recipe or {}, sort_keys=True),
            json.dumps(coop_terms, sort_keys=True),
            round(plateau_mult, 4),
        )
        c = self._supp_cand_cache.get(key)
        if c is not None:
            return c
        idx_base, sc_base = self.get_gs_candidates(
            t, archetype, abl_cfg=abl_cfg, w2b_weights=w2b_weights,
            w3b_recipe=w3b_recipe, plateau_mult=plateau_mult,
        )
        if len(idx_base) == 0:
            self._supp_cand_cache[key] = (idx_base, sc_base)
            return idx_base, sc_base
        c_arr = self._coop_boost(t, coop_terms, idx_base)
        vals = sc_base + c_arr[idx_base]
        ord_i = np.argsort(-vals, kind="mergesort")
        res = (idx_base[ord_i].astype(np.int32), vals[ord_i].astype(np.float64))
        self._supp_cand_cache[key] = res
        return res


def compute_regime_scale_array(env: SuppEnv, shield_mode: str | None) -> np.ndarray:
    """
    Strictly PIT regime scale array in [0.0, 1.0] indexed by signal day t.
    All rules locked from IS 2005-2023 stress quantiles (NEVER tuned on 2024-2026!).
    """
    T = env.T
    ones = np.ones(T, dtype=np.float64)
    if not shield_mode or shield_mode == "NONE":
        return ones

    inj = env.wk_pit["wp_inject_total_incl_div_mcap_12m"]
    nwp = env.wk_pit["wp_net_waterpool_incl_div_mcap_12m"]
    srv = env.wk_pit["f5_me_exchange_surv_w30"]
    nt_m5 = env.nt_wflow_min5d

    # IS 2005-2023 q10(wp_inject) on stress weeks = 1.903% (<= 1.95% / < 2.00%)
    if shield_mode == "W1_INJ195_NWP_SKIP":
        bad = (inj < 1.95) & (nwp < 0.0)
        return np.where(bad, 0.0, 1.0)
    if shield_mode == "W1_INJ195_NWP_HALF":
        bad = (inj < 1.95) & (nwp < 0.0)
        return np.where(bad, 0.5, 1.0)
    if shield_mode == "W2_NWP_SURV2_SKIP":
        # Strictly IS 2005-2023 stress: net_wp < 0 & surv_w30 >= 2 -> ew20d = -2.59%, WR 25%
        bad = (nwp < 0.0) & (srv >= 2.0)
        return np.where(bad, 0.0, 1.0)
    if shield_mode == "W2_NWP_SURV2_OR_INJ190_SKIP":
        bad = ((nwp < 0.0) & (srv >= 2.0)) | ((inj < 1.90) & (nwp < 0.0))
        return np.where(bad, 0.0, 1.0)
    if shield_mode == "W3_NT_F154_COMPOUND_SKIP":
        # Combines liquidity valve shut (W1), crackdown+drain (W2), or net_wp<0 + NT heavy redemption <= -50B
        bad = ((inj < 1.95) & (nwp < 0.0)) | ((nwp < 0.0) & (srv >= 2.0)) | ((nwp < 0.0) & (nt_m5 <= -50.0))
        return np.where(bad, 0.0, 1.0)
    if shield_mode == "W4_INJ20_OR_F154_HALF":
        bad_full = ((nwp < 0.0) & (srv >= 2.0)) | ((nwp < 0.0) & (nt_m5 <= -50.0))
        bad_half = (inj < 1.95) & (nwp < 0.0) & (~bad_full)
        return np.where(bad_full, 0.0, np.where(bad_half, 0.5, 1.0))
    raise ValueError(f"Unknown shield_mode: {shield_mode}")


def simulate_supp(
    env: SuppEnv,
    trigger_name: str,
    archetype: str,
    entry_mode: str = "ClusterRelay_Win5",
    slot_mode: str = "Slots_1",
    gap_lo: float = -0.025,
    gap_hi: float = 0.055,
    exit_mode: str = "AsymTail_D10_P12_F8_T15",
    exit_params: dict | None = None,
    stage2_archetype: str | None = None,
    abl_cfg: dict | None = None,
    w2b_s1_weights: dict[str, float] | None = None,
    w2b_s2_weights: dict[str, float] | None = None,
    w3b_s1_recipe: dict | None = None,
    w3b_s2_recipe: dict | None = None,
    coop_s1_terms: list[dict] | None = None,
    coop_s2_terms: list[dict] | None = None,
    shield_mode: str | None = None,
    rwt5_super_thr: float | None = None,
    rwt5_gate_thr: float | None = None,
    rwt5_s2_thr: float | None = None,
    plateau_mult: float = 1.0,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    min_relay_up: float = 0.65,
    relay_gap: int = 5,
    use_ind_overheat_exit: bool = True,
) -> dict:
    """Exact copy of `simulate_grand_seal` mechanics extended cleanly with `coop_terms` & PIT `shield_mode`."""
    from crossdomain_engine import _eval_w6_signals

    ep = dict(exit_params or {})
    T = env.T
    active_t, target_slots, is_relay_t = build_gs_entry_schedule(
        env, trigger_name, entry_mode=entry_mode, slot_mode=slot_mode,
        min_relay_up=min_relay_up, relay_gap=relay_gap,
        rwt5_super_thr=rwt5_super_thr, rwt5_gate_thr=rwt5_gate_thr,
    )
    scale_t = compute_regime_scale_array(env, shield_mode)

    adj_o = env.adj_open
    adj_c = env.adj_c_ff
    buy_op = env.buy_open
    sell_op = env.sell_open
    last_idx = env.last_idx
    ma_map = {"MA5": env.ma5, "MA10": env.ma10, "MA20": env.ma20, "MA30": env.ma30}

    use_w6_sniper = bool(ep.get("w6_sniper", False))
    use_w6_shield = bool(ep.get("w6_shield", False))
    w6_sniper_min_ret = float(ep.get("w6_sniper_min_ret", 0.15))
    w6_shield_max_trail = float(ep.get("w6_shield_max_trail", 0.24))
    w6_grace_promo = bool(ep.get("w6_grace_promo", False))
    w6_mode = str(ep.get("w6_mode", "full"))

    nav_daily = np.ones(T, dtype=np.float64)
    active_days = np.zeros(T, dtype=np.int32)
    cash = 1.0
    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}

    for t in range(T):
        if t > 0:
            still = []
            for p in positions:
                j = p["j"]
                if p["pending_exit"]:
                    can_sell = bool(sell_op[t, j])
                    is_end = (t >= int(last_idx[j]))
                    if can_sell or is_end:
                        raw_px = float(adj_o[t, j]) if (can_sell and np.isfinite(adj_o[t, j]) and adj_o[t, j] > 0) else float(adj_c[min(t, max(0, int(last_idx[j]))), j])
                        net_px = raw_px * (1.0 - sell_cost)
                        cash += p["shares"] * net_px
                        ret = net_px / p["entry_px"] - 1.0
                        c300_o = env.csi300_open[p["entry_t"]]
                        b_ret = (env.csi300_open[t] / c300_o - 1.0) if (np.isfinite(env.csi300_open[t]) and np.isfinite(c300_o) and c300_o > 0) else 0.0
                        trades.append({
                            "j": j,
                            "ticker": str(env.tickers[j]),
                            "name": env.names_map.get(str(env.codes[j]), str(env.codes[j])),
                            "signal_t": p["signal_t"],
                            "signal_date": str(env.dates[p["signal_t"]]),
                            "entry_t": p["entry_t"],
                            "entry_date": str(env.dates[p["entry_t"]]),
                            "exit_t": t,
                            "exit_date": str(env.dates[t]),
                            "year": str(env.dates[p["entry_t"]])[:4],
                            "hold_days": t - p["entry_t"],
                            "entry_gap_pct": round(p["entry_gap"] * 100.0, 2),
                            "ret": float(ret),
                            "alloc_frac": p["alloc_frac"],
                            "csi300_ret": float(b_ret),
                            "reason": p["exit_reason"],
                            "stage": p["stage"],
                            "promoted": bool(p["promoted"]),
                            "dt_defer_days": int(p["dt_defer_days"]),
                        })
                        cd = 1 if p["exit_reason"].startswith(("Fixed_", "ASYM_BASE", "BEAR_")) else 3
                        cooldown_until[j] = t + cd
                    else:
                        p["dt_defer_days"] += 1
                        still.append(p)
                else:
                    still.append(p)
            positions = still

            sc_sig = float(scale_t[t - 1])
            tgt_slots = int(target_slots[t - 1])
            slots_free = tgt_slots - len(positions)
            if slots_free > 0 and active_t[t - 1] and sc_sig > 0.0:
                use_arch = archetype
                use_w2b = w2b_s1_weights
                use_w3b = w3b_s1_recipe
                use_coop = coop_s1_terms
                if stage2_archetype is not None or w3b_s2_recipe is not None:
                    is_bull_now = (env.csi300_gt_ma60[t - 1] and env.chinext_gt_ma20[t - 1]) or (env.amt_ratio20[t - 1] >= 1.35 and env.chinext_gt_ma20[t - 1])
                    if rwt5_s2_thr is not None:
                        is_bull_now = is_bull_now or (env.rwt5[t - 1] >= float(rwt5_s2_thr))
                    if is_relay_t[t - 1] or is_bull_now:
                        if stage2_archetype is not None:
                            use_arch = stage2_archetype
                        use_w2b = w2b_s2_weights if w2b_s2_weights is not None else w2b_s1_weights
                        use_coop = coop_s2_terms if coop_s2_terms is not None else coop_s1_terms
                        if w3b_s2_recipe is not None:
                            use_w3b = w3b_s2_recipe

                cand_cols, _ = env.get_supp_candidates(
                    t - 1, use_arch, abl_cfg=abl_cfg, w2b_weights=use_w2b,
                    w3b_recipe=use_w3b, coop_terms=use_coop, plateau_mult=plateau_mult,
                )
                if len(cand_cols) > 0:
                    eq_open = cash
                    for p in positions:
                        pj = p["j"]
                        px_r = float(adj_o[t, pj]) if (np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0) else float(adj_c[t - 1, pj])
                        eq_open += p["shares"] * px_r

                    held_js = {p["j"] for p in positions}
                    chosen = []
                    for cj in cand_cols:
                        cj = int(cj)
                        if cj in held_js or cooldown_until.get(cj, -1) > t:
                            continue
                        if not buy_op[t - 1, cj]:
                            continue
                        op_px = float(adj_o[t, cj])
                        prev_c = float(adj_c[t - 1, cj])
                        if not (np.isfinite(op_px) and op_px > 0 and np.isfinite(prev_c) and prev_c > 0):
                            continue
                        gap = op_px / prev_c - 1.0
                        if gap < gap_lo or gap > gap_hi:
                            continue
                        chosen.append((cj, op_px, gap))
                        held_js.add(cj)
                        if len(chosen) >= slots_free:
                            break

                    if chosen:
                        slot_target = (eq_open / float(max(1, tgt_slots))) * sc_sig
                        entry_is_bull = bool((env.csi300_gt_ma60[t - 1] and env.chinext_gt_ma20[t - 1]) or (env.amt_r20_2d_min[t - 1] >= 1.40 and env.chinext_gt_ma20[t - 1]))
                        for idx_c, (cj, op_px, gap_f) in enumerate(chosen):
                            rem = len(chosen) - idx_c
                            max_per_cash = (cash * sc_sig) if sc_sig < 1.0 else cash
                            alloc = min(cash / float(rem), slot_target if tgt_slots > 1 else max_per_cash)
                            if alloc <= 1e-6:
                                continue
                            entry_px = op_px * (1.0 + buy_cost)
                            shares = alloc / entry_px
                            cash -= alloc
                            positions.append({
                                "j": cj,
                                "shares": shares,
                                "signal_t": t - 1,
                                "entry_t": t,
                                "entry_px": entry_px,
                                "peak_c": float(adj_c[t, cj]) if np.isfinite(adj_c[t, cj]) else op_px,
                                "below_ma_streak": 0,
                                "reclaimed_ma": False,
                                "promoted": False,
                                "entry_is_bull": entry_is_bull,
                                "pending_exit": False,
                                "exit_reason": "",
                                "entry_gap": float(gap_f),
                                "alloc_frac": float(alloc / max(eq_open, 1e-12)),
                                "stage": use_w3b.get("name", use_arch) if use_w3b else use_arch,
                                "dt_defer_days": 0,
                            })

        eq_close = cash
        for p in positions:
            j = p["j"]
            c_t = float(adj_c[t, j])
            if not np.isfinite(c_t) or c_t <= 0:
                c_t = p["entry_px"]
            eq_close += p["shares"] * c_t
            if c_t > p["peak_c"]:
                p["peak_c"] = c_t

        nav_daily[t] = eq_close
        active_days[t] = len(positions)
        if t == T - 1:
            break

        is_bull_live = bool((env.csi300_gt_ma60[t] and env.chinext_gt_ma20[t]) or (env.amt_r20_2d_min[t] >= 1.40 and env.chinext_gt_ma20[t]))

        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            hold_d = t - p["entry_t"] + 1
            c_t = float(adj_c[t, j])
            ret_c = c_t / p["entry_px"] - 1.0
            peak_c = p["peak_c"]
            peak_ret = peak_c / p["entry_px"] - 1.0
            trig = False
            reason = ""

            gid = int(env.sw_l2[t, j])
            sec_overheat = False
            if use_ind_overheat_exit and 0 <= gid < len(env.sw2_names):
                if env.ind_rep_p95[t, gid] == 1 and float(env.sw2_ret60[t, gid]) >= 0.25:
                    if env.sw2_flash_avail_t1[t] == 0 or float(np.nan_to_num(env.sw2_ret_pct_t1[t, gid], nan=0.0)) >= 0.70:
                        sec_overheat = True

            w6_sniper_hit, w6_shield_hit, w6_sniper_rsn = (False, False, "")
            if use_w6_sniper or use_w6_shield:
                w6_sniper_hit, w6_shield_hit, w6_sniper_rsn = _eval_w6_signals(env, t, j, c_t, ret_c, hold_d, gid, w6_mode=w6_mode)

            if t >= int(last_idx[j]):
                trig, reason = True, "DELIST_END"
            elif exit_mode.startswith("Fixed_"):
                H = int(exit_mode.split("_")[1].replace("d", ""))
                if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                    trig, reason = True, w6_sniper_rsn
                elif hold_d >= H:
                    trig, reason = True, exit_mode
            elif exit_mode.startswith("AsymTail_"):
                chk_d = int(ep.get("chk_day", 10))
                promo_ret = float(ep.get("promo_ret", 0.12))
                floor_ret = float(ep.get("floor_ret", 0.08))
                w_trail = float(ep.get("trail", 0.15))
                max_h = int(ep.get("max_hold", 50))
                cat_sl = float(ep.get("cat_sl", 0.99))
                promo_ma = ep.get("promo_ma", "MA20")
                exit_ma = ep.get("exit_ma", "MA20")
                ma_conf = int(ep.get("ma_conf", 2))
                use_heat_tighten = bool(ep.get("heat_tighten", False))

                if not p["promoted"]:
                    if ret_c <= -cat_sl:
                        trig, reason = True, "ASYM_CAT_SL"
                    elif use_w6_sniper and ret_c >= max(0.20, w6_sniper_min_ret) and w6_sniper_hit:
                        trig, reason = True, w6_sniper_rsn
                    elif hold_d >= chk_d:
                        ma_ok = True
                        if promo_ma is not None:
                            mv_p = float(ma_map[promo_ma][t, j])
                            if np.isfinite(mv_p) and c_t < mv_p:
                                ma_ok = False
                        if ret_c >= promo_ret and ma_ok and (not sec_overheat):
                            p["promoted"] = True
                            p["below_ma_streak"] = 0
                        elif use_w6_shield and w6_grace_promo and ret_c >= max(0.08, promo_ret - 0.04) and w6_shield_hit:
                            p["promoted"] = True
                            p["below_ma_streak"] = 0
                        else:
                            trig, reason = True, f"ASYM_BASE_{chk_d}d"

                if p["promoted"] and not trig:
                    eff_trail = w_trail
                    if use_heat_tighten and env.sw2_flash_avail_t1[t] == 1 and 0 <= gid < len(env.sw2_names):
                        hz = float(env.sw2_heat_z60_t1[t, gid])
                        if np.isfinite(hz) and hz < -0.3:
                            eff_trail = min(eff_trail, 0.10)
                    if use_w6_shield and w6_shield_hit:
                        eff_trail = max(eff_trail, w6_shield_max_trail)

                    if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                        trig, reason = True, w6_sniper_rsn
                    elif sec_overheat and ret_c > 0.0 and not (use_w6_shield and w6_shield_hit):
                        trig, reason = True, "ASYM_IND_OVERHEAT"
                    elif ret_c <= floor_ret:
                        trig, reason = True, f"ASYM_FLOOR_{int(floor_ret*100)}"
                    elif c_t <= peak_c * (1.0 - eff_trail):
                        trig, reason = True, f"ASYM_TRAIL_{int(w_trail*100)}"
                    elif hold_d >= max_h:
                        trig, reason = True, f"ASYM_MAX_{max_h}d"
                    elif exit_ma is not None:
                        mv_e = float(ma_map[exit_ma][t, j])
                        p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv_e) and c_t < mv_e) else 0
                        if p["below_ma_streak"] >= ma_conf and ret_c < 0.45:
                            trig, reason = True, f"ASYM_{exit_ma}"

            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = reason

    for p in positions:
        j = p["j"]
        c_end = float(adj_c[T - 1, j])
        net_px = c_end * (1.0 - sell_cost)
        ret = net_px / p["entry_px"] - 1.0
        c300_o = env.csi300_open[p["entry_t"]]
        c300_c = env.csi300_close[T - 1]
        b_ret = (c300_c / c300_o - 1.0) if (np.isfinite(c300_c) and np.isfinite(c300_o) and c300_o > 0) else 0.0
        trades.append({
            "j": j,
            "ticker": str(env.tickers[j]),
            "name": env.names_map.get(str(env.codes[j]), str(env.codes[j])),
            "signal_t": p["signal_t"],
            "signal_date": str(env.dates[p["signal_t"]]),
            "entry_t": p["entry_t"],
            "entry_date": str(env.dates[p["entry_t"]]),
            "exit_t": T - 1,
            "exit_date": str(env.dates[T - 1]),
            "year": str(env.dates[p["entry_t"]])[:4],
            "hold_days": (T - 1) - p["entry_t"],
            "entry_gap_pct": round(p["entry_gap"] * 100.0, 2),
            "ret": float(ret),
            "alloc_frac": p["alloc_frac"],
            "csi300_ret": float(b_ret),
            "reason": "EOD_OPEN",
            "stage": p["stage"],
            "promoted": bool(p["promoted"]),
            "dt_defer_days": int(p["dt_defer_days"]),
        })

    return {"nav": nav_daily, "active_days": active_days, "trades": pd.DataFrame(trades)}
