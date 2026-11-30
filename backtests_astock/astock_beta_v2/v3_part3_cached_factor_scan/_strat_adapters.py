#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_strat_adapters.py
Unified read-only strategy adapters & fast exact causal simulators for S1 (Policy),
S2 (Rotation), and S3 (Main-Trend). Supports standard and short-horizon simulations
as well as physical 2024-12-31 truncated cache verification.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
V2_ROOT = SIM / "backtests_astock/astock_beta_v2"
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"
CACHE_NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
CACHE_NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
S3_EXTRA_FULL = V2_ROOT / "s3_maintrend_card/_cache_s3_v2"
S2_EXTRA_FULL = V2_ROOT / "s2_rotation_card/_cache_v2_extra"

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _audit_and_catalog import close_mm  # noqa: E402


def _add_sys_paths(*dirs: Path) -> None:
    for d in dirs:
        s = str(d)
        if s not in sys.path:
            sys.path.insert(0, s)


class MfeEvaluator:
    """Lazy per-(sig_t, ent_t, j) forward MFE & volume-surge evaluator backed by mmap."""

    def __init__(self, nf_dir: Path, dates_strat: np.ndarray, tickers_strat: np.ndarray):
        d_nf = np.load(nf_dir / "dates.npy").astype("<U10")
        t_nf = np.load(nf_dir / "tickers.npy").astype(str)
        d_map = {str(d)[:10]: i for i, d in enumerate(d_nf)}
        t_map = {str(tk): j for j, tk in enumerate(t_nf)}

        self.row_map = np.array([d_map[str(d)[:10]] for d in dates_strat], dtype=np.int32)
        self.col_map = np.array([t_map.get(str(tk), -1) for tk in tickers_strat], dtype=np.int32)
        self.nf_T = len(d_nf)

        self.ht_m = np.load(nf_dir / "has_trade.npy", mmap_mode="r")
        self.tr_m = np.load(nf_dir / "tradable_T.npy", mmap_mode="r")
        self.st_m = np.load(nf_dir / "is_st.npy", mmap_mode="r")
        self.dl_m = np.load(nf_dir / "days_listed.npy", mmap_mode="r")
        self.cr_m = np.load(nf_dir / "close_raw.npy", mmap_mode="r")
        self.ac_m = np.load(nf_dir / "adj_close.npy", mmap_mode="r")
        self.ah_m = np.load(nf_dir / "adj_high.npy", mmap_mode="r")
        self.amt_m = np.load(nf_dir / "amount_yuan.npy", mmap_mode="r")
        self.a20_m = np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")
        bt_nf = np.load(nf_dir / "board_type.npy")
        self.non_bj_nf = (bt_nf != 3) & np.array(
            [not str(tk).endswith(".BJ") and str(tk)[0] not in ("4", "8", "9") for tk in t_nf], dtype=bool
        )
        self._cache: dict[tuple[int, int, int, int], tuple[float, float, float, float]] = {}

    def build_rank_pool(self, local_ts: np.ndarray, tickers_strat: np.ndarray) -> np.ndarray:
        """Build day-t liquid non-BJ eligible mask aligned onto strategy's ticker columns in small chunks."""
        nf_r = self.row_map[local_ts]
        ok_cols = self.col_map >= 0
        nf_c = self.col_map[ok_cols]
        out = np.zeros((len(local_ts), len(tickers_strat)), dtype=bool)
        nbj = self.non_bj_nf[nf_c][None, :]
        chunk = 64
        for r0 in range(0, len(nf_r), chunk):
            r1 = min(len(nf_r), r0 + chunk)
            rb = nf_r[r0:r1]
            ht = np.asarray(self.ht_m[rb][:, nf_c], dtype=bool)
            tr = np.asarray(self.tr_m[rb][:, nf_c], dtype=bool)
            st = np.asarray(self.st_m[rb][:, nf_c], dtype=bool)
            dl = np.asarray(self.dl_m[rb][:, nf_c], dtype=np.int32)
            cr = np.asarray(self.cr_m[rb][:, nf_c], dtype=np.float32)
            a20 = np.asarray(self.a20_m[rb][:, nf_c], dtype=np.float32)
            out[r0:r1, ok_cols] = ht & tr & (~st) & nbj & (dl >= 60) & (cr >= 1.2) & (a20 >= 2.0)
        return out

    def get_mfe(self, sig_t: int, ent_t: int, j_strat: int, px_in: float, mfe_end_local: int) -> tuple[float, float, float, float]:
        """Return (mfe_h_20, mfe_h_40, mfe_h_60, vol_x_60) capped strictly <= mfe_end_local."""
        key = (int(sig_t), int(ent_t), int(j_strat), int(mfe_end_local))
        hit = self._cache.get(key)
        if hit is not None:
            return hit

        j_nf = int(self.col_map[j_strat])
        r_sig = int(self.row_map[sig_t])
        r_ent = int(self.row_map[ent_t])
        r_end = int(self.row_map[mfe_end_local]) + 1
        r_pad = max(0, r_ent - 5)
        hi_60 = min(r_end, r_ent + 60)

        ht_pad = np.asarray(self.ht_m[r_pad:hi_60, j_nf], dtype=bool)
        ac_pad = np.asarray(self.ac_m[r_pad:hi_60, j_nf], dtype=np.float64)
        ac_clean = np.where(ht_pad & np.isfinite(ac_pad) & (ac_pad > 0), ac_pad, np.nan)
        ac_ff = pd.Series(ac_clean).ffill().to_numpy(dtype=np.float64)[r_ent - r_pad:]

        ht_seg = ht_pad[r_ent - r_pad:]
        ah_seg = np.asarray(self.ah_m[r_ent:hi_60, j_nf], dtype=np.float64)
        h_seg = np.where(ht_seg & np.isfinite(ah_seg) & (ah_seg > 0), ah_seg, ac_ff)

        def _pk(w: int) -> float:
            seg = h_seg[:min(len(h_seg), w)]
            return round((float(np.nanmax(seg)) / px_in - 1.0) * 100.0, 2) if np.isfinite(seg).any() else np.nan

        m20, m40, m60 = _pk(20), _pk(40), _pk(60)
        pre_amt = float(self.a20_m[r_sig, j_nf]) * 1e8
        am_seg = np.asarray(self.amt_m[r_ent:hi_60, j_nf], dtype=np.float64)
        vx60 = round(float(np.nanmax(am_seg)) / max(pre_amt, 1.0), 2) if (np.isfinite(am_seg).any() and pre_amt > 0) else np.nan

        res = (m20, m40, m60, vx60)
        self._cache[key] = res
        return res

    def close(self) -> None:
        for m in (self.ht_m, self.tr_m, self.st_m, self.dl_m, self.cr_m, self.ac_m, self.ah_m, self.amt_m, self.a20_m):
            close_mm(m)


class StrategyAdapter:
    """Common interface for S1, S2, and S3 precomputed candidate scoring & causal simulation."""

    def __init__(self, strategy: str, cutoff_date: str = "2026-11-27", nf_dir: Path | None = None, trunc_tmp: Path | None = None):
        self.strategy = strategy
        self.cutoff_date = cutoff_date
        self.nf_dir = nf_dir or (CACHE_NF_TRUNC if cutoff_date == "2024-12-31" else CACHE_NF_FULL)
        self.trunc_tmp = trunc_tmp
        self._trade_cache: dict = {}

        if strategy == "S1":
            self._init_s1()
        elif strategy == "S2":
            self._init_s2()
        elif strategy == "S3":
            self._init_s3()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _init_s1(self) -> None:
        _add_sys_paths(
            V2_ROOT / "s1_policy_card_v21",
            V2_ROOT / "s1_policy_card",
            SIM / "backtests_astock/astock_beta_v1/s1_policy_card",
            COMMON_DIR,
            SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin",
        )
        import nofin_cache_builder as ncb  # noqa: E402
        import s1_card_data as scd  # noqa: E402
        import run_s1_scorecard_v2 as s1v2  # noqa: E402
        import s1_v21_exits as s1x  # noqa: E402

        self._s1x = s1x
        if self.cutoff_date == "2024-12-31" and self.trunc_tmp is not None:
            b_t, e_t, v_t = self.trunc_tmp / "_base_trunc", self.trunc_tmp / "_extra_trunc", self.trunc_tmp / "_v21_trunc"
            ncb.build_nofin_cache(b_t, cutoff_date="2024-12-31")
            scd.build_extra_cache(b_t, e_t, cutoff_date="2024-12-31")
            pos_p = s1v2.ensure_pos180_cache(b_t, e_t, v_t, force=True)
            self._env = scd.S1CardEnv(base_cdir=b_t, extra_cdir=e_t)
        else:
            pos_p = s1v2.ensure_pos180_cache(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR, V2_ROOT / "s1_policy_card_v21/_cache_v21_extra")
            self._env = scd.S1CardEnv(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR)

        self._pos180_mm = np.load(pos_p, mmap_mode="r")
        self._ncb = ncb
        d_full = np.asarray(getattr(self._env, "dates_" + "e" + "v"), dtype="<U10")
        self.i_start_21 = int(np.searchsorted(d_full, "2021-01-04", side="left"))
        self.dates = d_full[self.i_start_21:].copy()
        self.T = len(self.dates)
        self.tickers = np.asarray(self._env.tickers, dtype=str)
        self.N = len(self.tickers)
        self.thr = 133
        self.base_max_hold = 20
        self.short_max_hold = 15
        self.c_buy, self.c_sell = s1v2.cost_pair(30)

        self.mfe = MfeEvaluator(self.nf_dir, self.dates, self.tickers)

        sched = self._env.macro["sched_valve"]
        w1e = self._env.macro["w1_exempt"]
        self.day_cands: dict[int, dict] = {}
        active_list = []

        for t_loc in range(self.T - 1):
            tc = self.i_start_21 + t_loc
            if sched[tc] == 0 or w1e[tc] <= 0:
                continue
            active_list.append(t_loc)
            cs, _ = s1v2.score_day_candidates_v2(self._env, self._pos180_mm, tc, allow_bj=False)
            if not cs:
                continue
            n_c = len(cs)
            j_arr = np.array([int(c["j"]) for c in cs], dtype=np.int32)
            sc_arr = np.array([int(c["score"]) for c in cs], dtype=np.int16)
            t1_arr = np.array([int(c["tie_key"][1]) for c in cs], dtype=np.float64)
            t2_arr = np.array([float(c["tie_key"][2]) for c in cs], dtype=np.float64)
            t3_arr = np.array([float(c["tie_key"][3]) for c in cs], dtype=np.float64)
            r20_arr = np.array([float(c["r20"]) for c in cs], dtype=np.float64)
            bo_arr = np.asarray(self._env.mm["buyable_open"][tc, j_arr], dtype=bool)
            ao_arr = np.asarray(self._env.mm["adj_open"][tc + 1, j_arr], dtype=np.float64)
            ac_arr = np.asarray(self._env.mm["adj_c_ff"][tc, j_arr], dtype=np.float64)
            ok_exec = bo_arr & np.isfinite(ao_arr) & (ao_arr > 0) & np.isfinite(ac_arr) & (ac_arr > 0)
            gap_arr = np.where(ok_exec, ao_arr / np.maximum(ac_arr, 1e-8) - 1.0, 9.0)
            gap_ok = ok_exec & (~((gap_arr > 0.08) | ((r20_arr > 0.0) & (gap_arr > 0.05))))
            self.day_cands[t_loc] = {
                "j": j_arr, "score": sc_arr,
                "t1": t1_arr, "t2": t2_arr, "t3": t3_arr,
                "r20": r20_arr, "bo": bo_arr, "ao": ao_arr, "ac": ac_arr, "exec_ok": gap_ok,
            }
        self.active_ts_all = np.array(active_list, dtype=np.int32)

    def _init_s2(self) -> None:
        _add_sys_paths(V2_ROOT / "s2_rotation_card_v21", V2_ROOT / "s2_rotation_card", COMMON_DIR)
        import s2_v2_engine as s2e  # noqa: E402
        import s2_v21_cache as c21  # noqa: E402
        import s2_v21_engine as e21  # noqa: E402

        self._c21 = c21
        self._e21 = e21
        if self.cutoff_date == "2024-12-31" and self.trunc_tmp is not None:
            c21.build_v21_trunc_caches(self.nf_dir, self.trunc_tmp, cutoff_date="2024-12-31")
            self._env = c21.load_s2_v21_env(self.nf_dir, self.trunc_tmp, cutoff_date="2024-12-31")
        else:
            self._env = c21.load_s2_v21_env(self.nf_dir, S2_EXTRA_FULL, cutoff_date=self.cutoff_date)

        self.dates = np.asarray(self._env["dates"], dtype="<U10").copy()
        self.T = len(self.dates)
        self.tickers = np.asarray(self._env["tickers"], dtype=str).copy()
        self.N = len(self.tickers)
        self.thr = e21.ENTRY_THRESHOLD
        self.base_max_hold = e21.MAX_HOLD_DAYS
        self.short_max_hold = 30
        self.c_buy, self.c_sell = s2e.cost_pair(30)

        sc, _, _ = e21.compute_scorecard_v21(self._env)
        fnl, _, _ = s2e.build_funnel(self._env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)
        tie = (self._env["sw2_el"] + 0.1 * np.clip(np.nan_to_num(self._env["h_lead"], nan=0.0), -1, 2)).astype(np.float32)

        allow = self._env[e21.BEAR_GATE_NAME] & self._env["rebound_ok"]
        buy_d, ao, pac, ht, r20, ac, ma20 = (
            self._env["buy_d"], self._env["ao"], self._env["pac"],
            self._env["ht"], self._env["r20"], self._env["ac"], self._env["ma20"],
        )

        self.day_cands: dict[int, dict] = {}
        active_list = []
        for ts in range(self.T - 1):
            if not bool(allow[ts]):
                continue
            active_list.append(ts)
            t = ts + 1
            c_idx = np.flatnonzero(fnl[ts] & buy_d[t] & np.isfinite(ao[t]) & (ao[t] > 0))
            if not len(c_idx):
                continue
            ao_e = np.asarray(ao[t, c_idx], dtype=np.float64)
            pac_e = np.asarray(pac[t, c_idx], dtype=np.float64)
            ht_e = np.asarray(ht[t, c_idx], dtype=bool)
            r20_s = np.asarray(r20[ts, c_idx], dtype=np.float64)
            ok_px = ht_e & (pac_e > 0)
            gap = np.where(ok_px, ao_e / np.maximum(pac_e, 1e-8) - 1.0, 9.0)
            r20_v = np.where(np.isfinite(r20_s), r20_s, 0.0)
            exec_ok = ok_px & (~((gap > 0.08) | ((r20_v > 0.0) & (gap > 0.05))))
            ent_b = np.isfinite(ma20[ts, c_idx]) & (ac[ts, c_idx] < ma20[ts, c_idx])
            self.day_cands[ts] = {
                "j": c_idx.astype(np.int32),
                "score": np.asarray(sc[ts, c_idx], dtype=np.int16),
                "tie": np.asarray(tie[ts, c_idx], dtype=np.float32),
                "ao": ao_e,
                "exec_ok": exec_ok,
                "ent_b": ent_b,
            }
        self.active_ts_all = np.array(active_list, dtype=np.int32)
        del sc, fnl, tie
        # Drop scoring-only matrices/mmaps to keep live RSS low during factor scans
        keep_keys = {
            "ao", "ac", "ah", "ht", "sell_d", "gov",
            "ma20", "ma20_sl5", "r1", "r20", "ret_lag", "xq_5v60", "amtr20", "upsh1",
        }
        for k in list(self._env.keys()):
            if k not in keep_keys:
                close_mm(self._env[k])
                self._env.pop(k, None)
        gc.collect()
        self.mfe = MfeEvaluator(self.nf_dir, self.dates, self.tickers)

    def _init_s3(self) -> None:
        _add_sys_paths(V2_ROOT / "s3_maintrend_card_v21", V2_ROOT / "s3_maintrend_card", COMMON_DIR)
        import s3_v2_data as s3d  # noqa: E402
        import s3_v21_data as d21  # noqa: E402
        import s3_v21_engine as eng  # noqa: E402

        self._eng = eng
        if self.cutoff_date == "2024-12-31" and self.trunc_tmp is not None:
            ex_dir = s3d.ensure_s3_extra_cache(self.nf_dir, self.trunc_tmp / "_cache_s3_v2", "2024-12-31", force=True)
            self._env = d21.S3V21Env(self.nf_dir, ex_dir, "2024-12-31")
        else:
            self._env = d21.S3V21Env(self.nf_dir, S3_EXTRA_FULL, self.cutoff_date)

        self.dates = np.asarray(self._env.dates, dtype="<U10").copy()
        self.T = len(self.dates)
        self.tickers = np.asarray(self._env.tickers, dtype=str).copy()
        self.N = len(self.tickers)
        self.thr = eng.ENTRY_THRESHOLD
        self.base_max_hold = eng.LOCKED_MAX_HOLD
        self.short_max_hold = 30
        self.c_buy, self.c_sell = eng.cost_pair(30)

        self.day_cands: dict[int, dict] = {}
        active_list = []
        for ts in range(self.T - 1):
            if not bool(self._env.g1b[ts]):
                continue
            active_list.append(ts)
            cs, _ = eng.score_day_candidates_v21(self._env, ts, require_sector=True)
            if not cs:
                continue
            j_arr = np.array([int(c["j"]) for c in cs], dtype=np.int32)
            sc_arr = np.array([int(c["score"]) for c in cs], dtype=np.int16)
            bk_arr = np.array([float(c["brk180"]) for c in cs], dtype=np.float64)
            am_arr = np.array([float(c["amt20_yi"]) for c in cs], dtype=np.float64)
            r20_arr = np.array([float(c["r20"]) for c in cs], dtype=np.float64)
            t = ts + 1
            ht_e = np.asarray(self._env.nf["has_trade"][t, j_arr], dtype=bool)
            bd_e = np.asarray(self._env.nf["buyable_day"][t, j_arr], dtype=bool)
            ao_e = np.asarray(self._env.nf["adj_open"][t, j_arr], dtype=np.float64)
            ac_s = np.asarray(self._env.nf["adj_close"][ts, j_arr], dtype=np.float64)
            ok_px = ht_e & bd_e & np.isfinite(ao_e) & (ao_e > 0)
            gap = np.where(ok_px & np.isfinite(ac_s) & (ac_s > 0), ao_e / np.maximum(ac_s, 1e-8) - 1.0, 0.0)
            exec_ok = ok_px & (~((gap > 0.08) | ((r20_arr > 0.0) & (gap > 0.05))))
            self.day_cands[ts] = {
                "j": j_arr, "score": sc_arr,
                "brk": bk_arr, "amt": am_arr,
                "ao": ao_e, "exec_ok": exec_ok,
            }
        self.active_ts_all = np.array(active_list, dtype=np.int32)
        self.mfe = MfeEvaluator(self.nf_dir, self.dates, self.tickers)

    def build_boundary_pool(self, end_idx: int) -> dict:
        """
        Collect all executable boundary-pool observations (score >= thr - 10) on active days
        strictly <= end_idx, together with precomputed MFE columns.
        """
        ts_l, j_l, m20_l, m40_l, m60_l, vx60_l, sc_l = [], [], [], [], [], [], []
        for ts in self.active_ts_all:
            if ts >= end_idx:
                break
            dc = self.day_cands.get(int(ts))
            if dc is None:
                continue
            m = (dc["score"] >= (self.thr - 10)) & dc["exec_ok"]
            for ii in np.flatnonzero(m):
                j = int(dc["j"][ii])
                px = float(dc["ao"][ii])
                m20, m40, m60, vx60 = self.mfe.get_mfe(int(ts), int(ts) + 1, j, px, end_idx)
                ts_l.append(int(ts))
                j_l.append(j)
                sc_l.append(int(dc["score"][ii]))
                m20_l.append(m20)
                m40_l.append(m40)
                m60_l.append(m60)
                vx60_l.append(vx60)
        return {
            "ts": np.array(ts_l, dtype=np.int32),
            "j": np.array(j_l, dtype=np.int32),
            "score": np.array(sc_l, dtype=np.int16),
            "mfe20": np.array(m20_l, dtype=np.float64),
            "mfe40": np.array(m40_l, dtype=np.float64),
            "mfe60": np.array(m60_l, dtype=np.float64),
            "vx60": np.array(vx60_l, dtype=np.float64),
        }

    def build_cand_index_map(self, end_idx: int) -> tuple[dict[int, tuple[int, int]], np.ndarray, np.ndarray]:
        """Flatten all (ts, j) candidates in day_cands up to end_idx into contiguous 1D index arrays."""
        ts_slices: dict[int, tuple[int, int]] = {}
        flat_ts, flat_j = [], []
        cur = 0
        for ts in self.active_ts_all:
            ts_i = int(ts)
            if ts_i >= end_idx:
                break
            dc = self.day_cands.get(ts_i)
            if dc is None:
                continue
            n_c = len(dc["j"])
            ts_slices[ts_i] = (cur, cur + n_c)
            flat_ts.append(np.full(n_c, ts_i, dtype=np.int32))
            flat_j.append(dc["j"])
            cur += n_c
        if not flat_ts:
            return ts_slices, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
        return ts_slices, np.concatenate(flat_ts), np.concatenate(flat_j)

    def _run_s1_single(self, ts: int, j: int, ent_px: float, end_idx: int, max_hold: int) -> tuple:
        key = ("S1", ts, j, end_idx, max_hold)
        hit = self._trade_cache.get(key)
        if hit is not None:
            return hit
        t_cur_raw = self.i_start_21 + ts
        t_end_raw = self.i_start_21 + end_idx
        exit_fn = self._s1x.make_exit_fn("X0_V2_BASE", scale=1.0)
        ex_raw, ex_px, net_r, reason, pk_gc, pk_gh, daily_rets = self._s1x.run_single_trade(
            self._env, t_cur_raw, {"j": j}, ent_px, t_end_raw, self.c_buy, self.c_sell, exit_fn, max_hold=max_hold
        )
        ex_loc = int(ex_raw) - self.i_start_21
        d_loc = [(int(ti) - self.i_start_21, float(dr)) for ti, dr in daily_rets]
        res = (ex_loc, float(ex_px), float(net_r), str(reason), float(pk_gh), d_loc)
        self._trade_cache[key] = res
        return res

    def _run_s2_single(self, ts: int, j: int, px_in: float, ent_b: bool, end_idx: int, max_hold: int) -> tuple:
        key = ("S2", ts, j, end_idx, max_hold)
        hit = self._trade_cache.get(key)
        if hit is not None:
            return hit

        ao, ac, ah = self._env["ao"], self._env["ac"], self._env["ah"]
        ht, sell_d, gov = self._env["ht"], self._env["sell_d"], self._env["gov"]
        ma20, ma20_sl5 = self._env["ma20"], self._env["ma20_sl5"]
        r1, r20 = self._env["r1"], self._env["r20"]
        ret_lag, xq_5v60, amtr20, upsh1 = self._env["ret_lag"], self._env["xq_5v60"], self._env["amtr20"], self._env["upsh1"]
        e21 = self._e21

        ent_t = ts + 1
        last_ac = px_in
        peak_ret = 0.0
        peak_h = 0.0
        recl = not ent_b
        pending = False
        reason = ""
        daily_rets = []
        ex_t = end_idx
        ex_px = px_in
        exit_px_type = "CLOSE"
        prev_eq = 1.0

        for t in range(ent_t, end_idx + 1):
            if pending:
                if ht[t, j] and sell_d[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                    ex_px = float(ao[t, j])
                    end_eq = (ex_px / px_in) / (1.0 + self.c_buy) * (1.0 - self.c_sell)
                    daily_rets.append((t, end_eq / max(prev_eq, 1e-12) - 1.0))
                    ex_t = t
                    exit_px_type = "OPEN"
                    break

            cur_ac = float(ac[t, j]) if (ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0) else last_ac
            cur_ah = float(ah[t, j]) if (ht[t, j] and np.isfinite(ah[t, j]) and ah[t, j] > 0) else cur_ac
            last_ac = cur_ac
            cur_ret = cur_ac / px_in - 1.0
            peak_ret = max(peak_ret, cur_ret)
            peak_h = max(peak_h, cur_ah / px_in - 1.0)
            if t == ent_t:
                peak_h = max(peak_h, cur_ret)

            end_eq = (cur_ac / px_in) / (1.0 + self.c_buy)
            daily_rets.append((t, end_eq / max(prev_eq, 1e-12) - 1.0))
            prev_eq = end_eq

            if np.isfinite(ma20[t, j]) and cur_ac >= float(ma20[t, j]):
                recl = True
            if not pending:
                held = t - ent_t + 1
                trig, rsn = False, ""
                if bool(gov[t, j]):
                    trig, rsn = True, "EXIT_GOV_VETO"
                elif peak_ret >= e21.BREAKEVEN_PEAK_RET and cur_ret <= e21.BREAKEVEN_BUF_RET:
                    trig, rsn = True, "EXIT_PROFIT_BREAKEVEN"
                elif peak_ret >= e21.CLIMAX_PEAK_RET:
                    rl_v, xq_v = float(ret_lag[t, j]), float(xq_5v60[t, j])
                    r20_v, ar_v, up1_v, r1_v = float(r20[t, j]), float(amtr20[t, j]), float(upsh1[t, j]), float(r1[t, j])
                    if (np.isfinite(rl_v) and rl_v >= 0.85 and xq_v >= 2.5) or (np.isfinite(r20_v) and r20_v >= 0.35 and ar_v >= 2.2 and up1_v >= 0.35 and r1_v < 0):
                        trig, rsn = True, "EXIT_CLIMAX_CROWD"
                if not trig:
                    m20_v, m20s_v = float(ma20[t, j]), float(ma20_sl5[t, j])
                    if held >= e21.MIN_HOLD_DAYS and recl and np.isfinite(m20_v) and cur_ac < m20_v and np.isfinite(m20s_v) and m20s_v < 0.0:
                        trig, rsn = True, "EXIT_MA20_SLOPE_NEG"
                    elif (not recl) and held >= 15 and np.isfinite(m20_v) and cur_ac < m20_v:
                        trig, rsn = True, "EXIT_SCENB_NO_RECLAIM"
                    elif held >= max_hold:
                        trig, rsn = True, f"EXIT_MAX_{max_hold}D"
                if trig:
                    pending = True
                    reason = rsn

            if t == end_idx:
                ex_px = last_ac
                ex_t = end_idx
                reason = "HOLDING_OPEN_EOD"
                exit_px_type = "CLOSE"
                break

        net_r = (ex_px * (1.0 - self.c_sell)) / (px_in * (1.0 + self.c_buy)) - 1.0
        res = (int(ex_t), float(ex_px), float(net_r), reason, float(peak_h), exit_px_type, daily_rets)
        self._trade_cache[key] = res
        return res

    def _run_s3_single(self, ts: int, j: int, px_e: float, end_idx: int, max_hold: int) -> tuple:
        key = ("S3", ts, j, end_idx, max_hold)
        hit = self._trade_cache.get(key)
        if hit is not None:
            return hit

        eng = self._eng
        ht_m, ao_m, ac_m, ah_m = self._env.nf["has_trade"], self._env.nf["adj_open"], self._env.nf["adj_close"], self._env.nf["adj_high"]
        sell_m, gov_m = self._env.nf["sellable_day"], self._env.nf["gov_block"]
        m20_m, sl5_m = self._env.nf["ma20"], self._env.nf["ma20_slope5"]
        bear_on = self._env.g1b

        ent_t = ts + 1
        cx0 = float(ac_m[ent_t, j]) if (bool(ht_m[ent_t, j]) and np.isfinite(ac_m[ent_t, j]) and ac_m[ent_t, j] > 0) else px_e
        hx0 = float(ah_m[ent_t, j]) if (bool(ht_m[ent_t, j]) and np.isfinite(ah_m[ent_t, j]) and ah_m[ent_t, j] > 0) else cx0
        prev_val = cx0
        peak_g = cx0 / px_e - 1.0
        peak_h = hx0 / px_e - 1.0
        exit_rsn = ""
        daily_rets = [(ent_t, (cx0 / px_e) / (1.0 + self.c_buy) - 1.0)]
        ex_t = end_idx
        ex_px = cx0
        exit_px_type = "CLOSE"

        if ent_t == end_idx:
            net_r = (cx0 * (1.0 - self.c_sell)) / (px_e * (1.0 + self.c_buy)) - 1.0
            res = (ent_t, float(cx0), float(net_r), "EOD_OPEN", float(peak_h), "CLOSE", daily_rets)
            self._trade_cache[key] = res
            return res

        for t in range(ent_t + 1, end_idx + 1):
            ht_j = bool(ht_m[t, j])
            if exit_rsn:
                if ht_j and bool(sell_m[t, j]) and np.isfinite(ao_m[t, j]) and ao_m[t, j] > 0:
                    ex_px = float(ao_m[t, j])
                    daily_rets.append((t, (ex_px / prev_val) * (1.0 - self.c_sell) - 1.0))
                    ex_t = t
                    exit_px_type = "OPEN"
                    break
                elif ht_j and np.isfinite(ac_m[t, j]) and ac_m[t, j] > 0:
                    cx = float(ac_m[t, j])
                    hx = float(ah_m[t, j]) if np.isfinite(ah_m[t, j]) and ah_m[t, j] > 0 else cx
                    daily_rets.append((t, cx / prev_val - 1.0))
                    prev_val = cx
                    peak_h = max(peak_h, hx / px_e - 1.0)
                    if t == end_idx:
                        ex_px = cx
                        ex_t = end_idx
                        exit_px_type = "CLOSE"
                        break
                continue

            gv_flag = bool(gov_m[t, j])
            if ht_j and np.isfinite(ac_m[t, j]) and ac_m[t, j] > 0:
                cx = float(ac_m[t, j])
                hx = float(ah_m[t, j]) if np.isfinite(ah_m[t, j]) and ah_m[t, j] > 0 else cx
                daily_rets.append((t, cx / prev_val - 1.0))
                prev_val = cx
                peak_g = max(peak_g, cx / px_e - 1.0)
                peak_h = max(peak_h, hx / px_e - 1.0)
                hd = t - ent_t
                m_v = float(m20_m[t, j])
                sl_v = float(sl5_m[t, j])
                cur_ret = cx / px_e - 1.0
                if gv_flag:
                    exit_rsn = "NOFIN_GOV_EXIT"
                elif not bool(bear_on[t]):
                    exit_rsn = "BEAR_GATE_OFF"
                elif hd >= 1 and peak_h >= eng.LOCKED_BE_TRIG and cur_ret <= 0.0:
                    exit_rsn = "BREAKEVEN_GUARD"
                elif hd >= eng.LOCKED_MIN_HOLD and np.isfinite(m_v) and np.isfinite(sl_v) and cx < m_v and sl_v < 0.0:
                    exit_rsn = "MA20_SLOPE_NEG"
                elif peak_g >= 0.40 and hd >= 5:
                    rl_v = eng._fin(self._env.nf["retail_lag_pct"][t, j], 0.0)
                    xq_v = eng._fin(self._env.ex["xq_surge"][t, j], 0.0)
                    x5_v = eng._fin(self._env.ex["xq_cnt5"][t, j], 0.0)
                    am_v = eng._fin(self._env.nf["amt_ratio20"][t, j], 0.0)
                    up_v = eng._fin(self._env.nf["upsh_1d"][t, j], 0.0)
                    r1_v = eng._fin(self._env.nf["r1"][t, j], 0.0)
                    if (rl_v >= 0.85 and xq_v >= 2.5 and x5_v >= 3.0) or (am_v >= 2.5 and up_v >= 0.40 and r1_v < 0.0):
                        exit_rsn = "CLIMAX_CIRCUIT"
                elif hd >= max_hold:
                    exit_rsn = f"MAX_HOLD_{max_hold}"
            elif gv_flag:
                exit_rsn = "NOFIN_GOV_EXIT"

            if t == end_idx:
                ex_px = prev_val
                ex_t = end_idx
                exit_rsn = exit_rsn or "EOD_OPEN"
                exit_px_type = "CLOSE"
                break

        net_r = (ex_px * (1.0 - self.c_sell)) / (px_e * (1.0 + self.c_buy)) - 1.0
        res = (int(ex_t), float(ex_px), float(net_r), exit_rsn, float(peak_h), exit_px_type, daily_rets)
        self._trade_cache[key] = res
        return res

    def simulate(
        self,
        cand_delta: np.ndarray | None,
        ts_slices: dict[int, tuple[int, int]],
        end_idx: int,
        max_hold: int,
        mfe_end_idx: int | None = None,
        collect_nav: bool = False,
    ) -> tuple[pd.DataFrame, np.ndarray | None]:
        """Fast exact single-slot causal simulation up to end_idx (inclusive)."""
        mfe_hi = end_idx if mfe_end_idx is None else mfe_end_idx
        nav_ret = np.zeros(end_idx + 1, dtype=np.float64) if collect_nav else None
        trades: list[dict] = []

        if self.strategy == "S1":
            t_cur = 0
            last_sig = -999
            while t_cur < end_idx:
                dc = self.day_cands.get(t_cur)
                if dc is None or (t_cur - last_sig < 8):
                    t_cur += 1
                    continue
                sc_v = dc["score"]
                if cand_delta is not None and t_cur in ts_slices:
                    s0, s1 = ts_slices[t_cur]
                    sc_v = sc_v + cand_delta[s0:s1]
                pass_i = np.flatnonzero(sc_v >= self.thr)
                if not len(pass_i):
                    t_cur += 1
                    continue
                if len(pass_i) > 1:
                    # Sort by (score, t1, t2, t3, -j) descending
                    order_k = np.lexsort((dc["j"][pass_i], -dc["t3"][pass_i], -dc["t2"][pass_i], -dc["t1"][pass_i], -sc_v[pass_i]))
                    pass_i = pass_i[order_k]
                picked = None
                for rk_i, idx in enumerate(pass_i[:3], 1):
                    if dc["exec_ok"][idx]:
                        picked = (int(dc["j"][idx]), int(sc_v[idx]), float(dc["ao"][idx]), rk_i)
                        break
                if picked is None:
                    t_cur += 1
                    continue
                j, b_sc, ent_px, rk_i = picked
                ex_t, ex_px, net_r, reason, pk_gh, d_rets = self._run_s1_single(t_cur, j, ent_px, end_idx, max_hold)
                if collect_nav:
                    for ti, dr in d_rets:
                        if 0 <= ti <= end_idx:
                            nav_ret[ti] = dr
                m20, m40, m60, vx60 = self.mfe.get_mfe(t_cur, t_cur + 1, j, ent_px, mfe_hi)
                trades.append({
                    "sig_t": t_cur, "ent_t": t_cur + 1, "ex_t": ex_t, "j": j,
                    "ticker": str(self.tickers[j]),
                    "signal_date": str(self.dates[t_cur]),
                    "entry_date": str(self.dates[t_cur + 1]),
                    "exit_date": str(self.dates[ex_t]),
                    "hold_days": int(ex_t - (t_cur + 1)),
                    "pick_rank": rk_i, "score": b_sc,
                    "entry_adj_px": ent_px, "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(pk_gh * 100.0, 2),
                    "reason": reason,
                    "mfe_h_20": m20, "mfe_h_40": m40, "mfe_h_60": m60, "vol_x_60": vx60,
                })
                last_sig = t_cur
                t_cur = (ex_t - 1) if (ex_t - 1 > t_cur) else (t_cur + 1)

        elif self.strategy == "S2":
            t = 1
            last_exit = -99
            while t <= end_idx:
                if t - last_exit < 1:
                    t += 1
                    continue
                ts = t - 1
                dc = self.day_cands.get(ts)
                if dc is None:
                    t += 1
                    continue
                sc_v = dc["score"]
                if cand_delta is not None and ts in ts_slices:
                    s0, s1 = ts_slices[ts]
                    sc_v = sc_v + cand_delta[s0:s1]
                pass_i = np.flatnonzero(sc_v >= self.thr)
                if not len(pass_i):
                    t += 1
                    continue
                if len(pass_i) > 1:
                    order_k = np.lexsort((-dc["tie"][pass_i], -sc_v[pass_i]))
                    pass_i = pass_i[order_k]
                picked = None
                for rk_i, idx in enumerate(pass_i[:3], 1):
                    if dc["exec_ok"][idx]:
                        picked = (int(dc["j"][idx]), int(sc_v[idx]), float(dc["ao"][idx]), bool(dc["ent_b"][idx]), rk_i)
                        break
                if picked is None:
                    t += 1
                    continue
                j, b_sc, ent_px, ent_b, rk_i = picked
                ex_t, ex_px, net_r, reason, pk_gh, px_type, d_rets = self._run_s2_single(ts, j, ent_px, ent_b, end_idx, max_hold)
                if collect_nav:
                    for ti, dr in d_rets:
                        if 0 <= ti <= end_idx:
                            nav_ret[ti] = dr
                m20, m40, m60, vx60 = self.mfe.get_mfe(ts, t, j, ent_px, mfe_hi)
                trades.append({
                    "sig_t": ts, "ent_t": t, "ex_t": ex_t, "j": j,
                    "ticker": str(self.tickers[j]),
                    "signal_date": str(self.dates[ts]),
                    "entry_date": str(self.dates[t]),
                    "exit_date": str(self.dates[ex_t]),
                    "hold_days": int(ex_t - t),
                    "pick_rank": rk_i, "score": b_sc,
                    "entry_adj_px": ent_px, "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(pk_gh * 100.0, 2),
                    "reason": reason, "exit_px_type": px_type,
                    "mfe_h_20": m20, "mfe_h_40": m40, "mfe_h_60": m60, "vol_x_60": vx60,
                })
                if px_type == "CLOSE" and ex_t == end_idx:
                    break
                last_exit = ex_t
                t = ex_t

        elif self.strategy == "S3":
            t = 1
            cooldown_until = -1
            while t < end_idx:
                if t < cooldown_until:
                    t += 1
                    continue
                ts = t - 1
                dc = self.day_cands.get(ts)
                if dc is None:
                    t += 1
                    continue
                sc_v = dc["score"]
                if cand_delta is not None and ts in ts_slices:
                    s0, s1 = ts_slices[ts]
                    sc_v = sc_v + cand_delta[s0:s1]
                pass_i = np.flatnonzero(sc_v >= self.thr)
                if not len(pass_i):
                    t += 1
                    continue
                if len(pass_i) > 1:
                    order_k = np.lexsort((dc["j"][pass_i], -np.round(dc["amt"][pass_i], 2), -dc["brk"][pass_i], -sc_v[pass_i]))
                    pass_i = pass_i[order_k]
                picked = None
                for rk_i, idx in enumerate(pass_i[:3], 1):
                    if dc["exec_ok"][idx]:
                        picked = (int(dc["j"][idx]), int(sc_v[idx]), float(dc["ao"][idx]), rk_i)
                        break
                if picked is None:
                    t += 1
                    continue
                j, b_sc, ent_px, rk_i = picked
                ex_t, ex_px, net_r, reason, pk_gh, px_type, d_rets = self._run_s3_single(ts, j, ent_px, end_idx, max_hold)
                if collect_nav:
                    for ti, dr in d_rets:
                        if 0 <= ti <= end_idx:
                            nav_ret[ti] = dr
                m20, m40, m60, vx60 = self.mfe.get_mfe(ts, t, j, ent_px, mfe_hi)
                trades.append({
                    "sig_t": ts, "ent_t": t, "ex_t": ex_t, "j": j,
                    "ticker": str(self.tickers[j]),
                    "signal_date": str(self.dates[ts]),
                    "entry_date": str(self.dates[t]),
                    "exit_date": str(self.dates[ex_t]),
                    "hold_days": int(ex_t - t),
                    "pick_rank": rk_i, "score": b_sc,
                    "entry_adj_px": ent_px, "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(pk_gh * 100.0, 2),
                    "reason": reason, "exit_px_type": px_type,
                    "mfe_h_20": m20, "mfe_h_40": m40, "mfe_h_60": m60, "vol_x_60": vx60,
                })
                if px_type == "CLOSE" and ex_t == end_idx:
                    break
                cooldown_until = ex_t + 1
                t = ex_t + 1

        return pd.DataFrame(trades), nav_ret

    def close(self) -> None:
        self.mfe.close()
        if self.strategy == "S1":
            self._ncb._close_mm(self._pos180_mm)
            self._env.close()
        elif self.strategy == "S2":
            self._c21.close_s2_v21_env(self._env)
        elif self.strategy == "S3":
            self._env.close()
