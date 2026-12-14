import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
"""RD066 D15 evaluation, L5.3 variant applier, Joint50, truncation & spot-check verifier."""

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from pathlib import Path
from typing import Any, Callable
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
sys.path.insert(0, str(SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"))
sys.path.insert(0, str(SIM / "l51_factor_lab"))
sys.path.insert(0, str(SIM / "l51_factor_lab/track3_replacement"))
sys.path.insert(0, str(SIM / "backtests_astock2/l50_ground_up_20261209"))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import l51_lab_core as core  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402

IS_LO = "2021-01-04"
IS_HI = "2023-12-31"
VAL_LO = "2024-01-01"
DEV_CUT = "2025-12-31"
TRUNC_CUT = "2024-12-31"
OOS26_LO = "2026-01-01"
FULL_END = "2026-12-02"

WINDOWS_DEV = [
    ("IS", IS_LO, IS_HI),
    ("VAL", VAL_LO, DEV_CUT),
    ("DEV_ZSXQ", "2025-02-13", DEV_CUT),
    ("DEV25", IS_LO, DEV_CUT),
]

WINDOWS_FULL = [
    ("IS", IS_LO, IS_HI),
    ("VAL", VAL_LO, DEV_CUT),
    ("DEV25", IS_LO, DEV_CUT),
    ("DEV_ZSXQ", "2025-02-13", DEV_CUT),
    ("NEAR3Y", "2023-12-01", FULL_END),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26_07", "2026-07-01", "2026-07-31"),
    ("26_0812", "2026-08-01", FULL_END),
    ("OOS26", OOS26_LO, FULL_END),
    ("FULL", IS_LO, FULL_END),
]


def apply_l53_variant(
    df: pd.DataFrame, b52: dict[str, Any], sc53_base: np.ndarray, l53_orig_top1: dict[int, int],
    delta: np.ndarray | None = None, veto_mask: np.ndarray | None = None,
    branch_target: str = "ALL", mode: str = "rerank_only", equalize_tr: bool = False,
    l53_nb_veto_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply variant cleanly onto L5.3 baseline preserving C6, NPOL>=2, and L5.3 NB_MISS2_GE13T_NONPOL."""
    br = b52["br"]
    tr_use = np.ones(len(br), dtype=np.int32) if equalize_tr else b52["tr"]
    if branch_target == "ALL":
        m_br = (br != "ROT") & (br != "NONE")
    elif branch_target == "NONPOL":
        m_br = (br != "POL") & (br != "ROT") & (br != "NONE")
    elif branch_target == "SGPB":
        m_br = (br == "SG") | (br == "PB")
    else:
        m_br = br == branch_target

    d = np.zeros(len(br), dtype=np.float64) if delta is None else np.nan_to_num(np.asarray(delta, dtype=np.float64), nan=0.0)
    v = np.zeros(len(br), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)

    if mode == "rerank_only":
        sc0 = sc53_base.copy()
        m_act = m_br & (sc0 >= 95.0)
        sc_new = np.where(m_act, np.maximum(sc0 + d, 95.01), sc0)
        return sc_new, tr_use

    if mode == "passed_unclamp":
        sc0 = sc53_base.copy()
        m_act = m_br & (sc0 >= 95.0)
        sc_new = np.where(m_act, np.where(v, -1e9, sc0 + d), sc0)
        return s4a._apply_npol_ge2(df, sc_new, br), tr_use

    if mode == "non_bumping":
        sc_new = sc53_base.copy()
        ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
        bad_ets = [et for et, r0 in l53_orig_top1.items() if m_br[r0] and (v[r0] or (sc_new[r0] + d[r0] < 95.0))]
        if bad_ets:
            sc_new[np.isin(ent_ti, bad_ets)] = -1e9
        return sc_new, tr_use

    if mode == "rescue_unclamp":
        # Allows stocks in [80, 95) (e.g., 10cm core leaders) to cross >=95, then preserves C6, NPOL>=2 & L5.3 NB veto
        sc0 = b52["sc_pre_l52"].copy()
        m_act = m_br & (sc0 > -1e8)
        sc_new = np.where(m_act, np.where(v, -1e9, sc0 + d), sc0)
        sc_new = np.where((sc_new >= 95.0) & b52["c6_mask"], -1e9, sc_new)
        sc_new = s4a._apply_npol_ge2(df, sc_new, br)
        if l53_nb_veto_mask is not None:
            i1_c = int(b52["i1_cut"])
            t1_n, *_ = ref._pick_and_sort_pool(df, sc_new, b52["hd"], None, None, -2.0, 4.5, 95.0, tr_use, b52["tie"], b52["veto"], i1_c)
            bad_53 = [et for et, r0 in t1_n.items() if br[r0] != "POL" and l53_nb_veto_mask[r0]]
            if bad_53:
                ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
                sc_new[np.isin(ent_ti, bad_53)] = -1e9
        return sc_new, tr_use

    raise ValueError(f"Unknown mode: {mode}")


class FastL53Evaluator:
    """Fast cached D15 evaluator for L5.3 variants on DEV25 or FULL (with trade diff autopsy)."""

    def __init__(self, df: pd.DataFrame, b52: dict[str, Any], sc53_base: np.ndarray, px: dict[str, Any], end_date: str) -> None:
        self.df = df
        self.b52 = b52
        self.sc53_base = sc53_base
        self.px = px
        self.end_date = end_date
        self.dates = px["dates"]
        self.c300 = px["c300_c"]
        self.i0 = int(np.searchsorted(self.dates, IS_LO, side="left"))
        self.i1_cut = int(np.searchsorted(self.dates, end_date, side="right")) - 1
        self.sig_ti = df["sig_ti"].to_numpy(np.int32)
        self.ent_ti = self.sig_ti + 1
        self.jj = df["j"].to_numpy(np.int32)
        self.ds = df["date"].astype(str).to_numpy()
        self.c6 = df["code6"].astype(str).to_numpy()
        self.hd = b52["hd"]
        self.tr_base = b52["tr"]
        self.tie = b52["tie"]
        self.br = b52["br"]
        self.gap = df["t1_open_gap_pct"].to_numpy(np.float64)
        self.buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
        self.m_924 = (self.ds >= ref.CUTOFF_924_LO) & (self.ds <= ref.CUTOFF_924_HI)
        self.elig = self.buy_ok & (self.ent_ti < self.i1_cut) & (~self.m_924) & (self.gap >= -2.0) & (self.gap <= 4.5) & (self.ds <= end_date)
        self.fees = {b: core.calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}
        self._trace_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] = {}
        self._res_cache: dict[bytes, dict[str, Any]] = {}
        self.windows = WINDOWS_DEV if end_date <= DEV_CUT else WINDOWS_FULL
        self.base_pass = (sc53_base >= 95.0) & self.elig
        self.base_res = self.eval_variant("L53_BASELINE", sc53_base, self.tr_base, is_base=True)
        self.base_top1 = self.base_res["_top1"]

    def _get_trace(self, r0: int, rt_bps: float) -> tuple[int, np.ndarray, float]:
        hb = int(self.hd[r0])
        key = (r0, hb, rt_bps)
        if key not in self._trace_cache:
            et = int(self.ent_ti[r0])
            m = int(self.jj[r0])
            cb, cs = self.fees[rt_bps]
            self._trace_cache[key] = ref._trace_trade_px(self.px, m, et, self.i1_cut, hb, float(self.px["ao"][et, m]), cb, cs)
        return self._trace_cache[key]

    def _kslot2(self, pool: dict[int, list[int]], rt_bps: float) -> dict[str, Any]:
        Tw = self.i1_cut - self.i0 + 1
        slot_dr = np.zeros((2, Tw), dtype=np.float64)
        slot_act = np.zeros((2, Tw), dtype=bool)
        busy, held_j = [-1, -1], [-1, -1]
        trades: list[dict[str, Any]] = []
        for t in range(self.i0, self.i1_cut):
            ds_t = str(self.dates[t])
            if ref.CUTOFF_924_LO <= ds_t <= ref.CUTOFF_924_HI:
                continue
            free_s = [k for k in (0, 1) if t > busy[k]]
            if not free_s or t not in pool:
                continue
            hj = {held_j[k] for k in (0, 1) if busy[k] >= t and held_j[k] >= 0}
            ch = next((int(rid) for rid in pool[t] if int(self.sig_ti[rid]) >= self.i0 and int(self.jj[rid]) not in hj), -1)
            if ch < 0:
                continue
            ex_t, dr, net_r = self._get_trace(ch, rt_bps)
            k0 = free_s[0]
            dur = min(len(dr), self.i1_cut - t + 1)
            slot_dr[k0, t - self.i0 : t - self.i0 + dur] = dr[:dur]
            slot_act[k0, t - self.i0 : t - self.i0 + dur] = True
            busy[k0], held_j[k0] = int(ex_t), int(self.jj[ch])
            trades.append({"entry_date": ds_t, "exit_date": str(self.dates[min(ex_t, self.i1_cut)]), "ret": float(net_r)})
        p_dr, p_hf = np.mean(slot_dr, axis=0), np.any(slot_act, axis=0).astype(np.float64)
        t_df = pd.DataFrame(trades)
        d_sub, c_sub = self.dates[self.i0 : self.i1_cut + 1], self.c300[self.i0 : self.i1_cut + 1]
        return {nm: ref._slice_metrics(d_sub, p_dr, p_hf, c_sub, t_df, lo, hi) for nm, lo, hi in self.windows}
    def eval_variant(
        self, spec_name: str, sc: np.ndarray, tr_use: np.ndarray | None = None,
        is_base: bool = False,
    ) -> dict[str, Any]:
        sc_a = np.asarray(sc, dtype=np.float64)
        tr_a = self.tr_base if tr_use is None else np.asarray(tr_use, dtype=np.int32)
        m_ok = np.isfinite(sc_a) & (sc_a >= 95.0) & self.elig
        idxs = np.flatnonzero(m_ok)
        if not len(idxs):
            return {"Spec": spec_name, "nD": 0, "_top1": {}, "_tr80": {}, "_p80": np.zeros(self.i1_cut + 1)}
        order = np.lexsort((self.c6[idxs], -self.tie[idxs], -sc_a[idxs], -tr_a[idxs], self.ent_ti[idxs]))
        idxs_s = idxs[order]
        sig_key = idxs_s.tobytes()
        if (not is_base) and sig_key in self._res_cache:
            c = dict(self._res_cache[sig_key])
            c["Spec"] = spec_name
            return c

        et_s = self.ent_ti[idxs_s]
        splits = np.flatnonzero(np.diff(et_s)) + 1
        starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])
        top1: dict[int, int] = {}
        pool: dict[int, list[int]] = {}
        for s, e in zip(starts, ends):
            et = int(et_s[s])
            rids = idxs_s[s:e].tolist()
            pool[et] = rids
            top1[et] = rids[0]

        Tw = self.i1_cut + 1
        dr30, dr80, dr120 = [[] for _ in range(Tw)], [[] for _ in range(Tw)], [[] for _ in range(Tw)]
        tr30, tr80, tr120 = {}, {}, {}
        ew_r30, ew_r80, ew_r120 = [], [], []
        for et in sorted(top1):
            if ref.CUTOFF_924_LO <= str(self.dates[et]) <= ref.CUTOFF_924_HI:
                continue
            r0 = top1[et]
            ex30, d30, n30 = self._get_trace(r0, 30.0)
            ex80, d80, n80 = self._get_trace(r0, 80.0)
            ex120, d120, n120 = self._get_trace(r0, 120.0)
            tr30[et] = (ex30, d30, n30, int(self.sig_ti[r0]))
            tr80[et] = (ex80, d80, n80, int(self.sig_ti[r0]))
            tr120[et] = (ex120, d120, n120, int(self.sig_ti[r0]))
            for si in range(len(d30)):
                if et + si < Tw:
                    dr30[et + si].append(float(d30[si]))
                    dr80[et + si].append(float(d80[si]))
                    dr120[et + si].append(float(d120[si]))
            ed_s, ex_s = str(self.dates[et]), str(self.dates[min(ex30, self.i1_cut)])
            ew_r30.append({"entry_date": ed_s, "exit_date": ex_s, "ret": n30})
            ew_r80.append({"entry_date": ed_s, "exit_date": ex_s, "ret": n80, "code6": self.c6[r0], "br": str(self.br[r0])})
            ew_r120.append({"entry_date": ed_s, "exit_date": ex_s, "ret": n120})

        d_cut, c_cut = self.dates[:Tw], self.c300[:Tw]
        hf = np.array([1.0 if x else 0.0 for x in dr30], dtype=np.float64)
        p30 = np.array([float(np.mean(x)) if x else 0.0 for x in dr30], dtype=np.float64)
        p80 = np.array([float(np.mean(x)) if x else 0.0 for x in dr80], dtype=np.float64)
        p120 = np.array([float(np.mean(x)) if x else 0.0 for x in dr120], dtype=np.float64)
        df30, df80, df120 = pd.DataFrame(ew_r30), pd.DataFrame(ew_r80), pd.DataFrame(ew_r120)
        s2_80 = self._kslot2(pool, 80.0)
        s2_30 = self._kslot2(pool, 30.0)

        out: dict[str, Any] = {"Spec": spec_name, "nD": len(ew_r30)}
        for w_nm, w_lo, w_hi in self.windows:
            m30 = ref._slice_metrics(d_cut, p30, hf, c_cut, df30, w_lo, w_hi)
            m80 = ref._slice_metrics(d_cut, p80, hf, c_cut, df80, w_lo, w_hi)
            m12 = ref._slice_metrics(d_cut, p120, hf, c_cut, df120, w_lo, w_hi)
            i0_w = int(np.searchsorted(d_cut, w_lo, side="left"))
            i1_w = int(np.searchsorted(d_cut, w_hi, side="right")) - 1
            a30 = ref._replay_single_slot(tr30, d_cut, c_cut, i0_w, i1_w, 0) if i1_w > i0_w else {"mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0}
            a80 = ref._replay_single_slot(tr80, d_cut, c_cut, i0_w, i1_w, 0) if i1_w > i0_w else {"mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0}
            a12 = ref._replay_single_slot(tr120, d_cut, c_cut, i0_w, i1_w, 0) if i1_w > i0_w else {"mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0}
            sub_t = df80[(df80["entry_date"] >= w_lo) & (df80["entry_date"] <= w_hi)] if not df80.empty else df80
            r80_v = sub_t["ret"].to_numpy(np.float64) * 100.0 if len(sub_t) else np.array([], dtype=np.float64)
            # True daily-EW ExTop3 within window (drop top 3 trades in [w_lo, w_hi] from daily EW)
            w_ets = [(et, tr80[et][2]) for et in tr80 if w_lo <= str(d_cut[et]) <= w_hi]
            w_ets.sort(key=lambda x: x[1], reverse=True)
            drop_ets = {x[0] for x in w_ets[:3]} if len(w_ets) > 3 else set()
            if drop_ets:
                d_ex3 = [[] for _ in range(Tw)]
                for et_x, (_, dr_x, _, _) in tr80.items():
                    if et_x in drop_ets:
                        continue
                    for si, rv in enumerate(dr_x):
                        if et_x + si < Tw:
                            d_ex3[et_x + si].append(float(rv))
                p80_ex3 = np.array([float(np.mean(x)) if x else 0.0 for x in d_ex3], dtype=np.float64)
                ew80_ex3_val = ref._slice_metrics(d_cut, p80_ex3, hf, c_cut, pd.DataFrame(), w_lo, w_hi)["mult"]
            else:
                ew80_ex3_val = m80["mult"]
            out[f"{w_nm}_n"] = m80["n"]
            out[f"{w_nm}_EW30"] = m30["mult"]
            out[f"{w_nm}_EW80"] = m80["mult"]
            out[f"{w_nm}_EW120"] = m12["mult"]
            out[f"{w_nm}_EW80_Ex3"] = ew80_ex3_val
            out[f"{w_nm}_Ex300_80"] = m80["ex300_pct"]
            out[f"{w_nm}_WR80"] = m80["wr_pct"]
            out[f"{w_nm}_Mean80"] = round(float(r80_v.mean()), 2) if len(r80_v) else 0.0
            out[f"{w_nm}_Med80"] = round(float(np.median(r80_v)), 2) if len(r80_v) else 0.0
            out[f"{w_nm}_PLR80"] = m80["pnl_ratio"]
            out[f"{w_nm}_MDD80"] = m80["mdd_pct"]
            out[f"{w_nm}_2S30"] = s2_30[w_nm]["mult"]
            out[f"{w_nm}_2S80"] = s2_80[w_nm]["mult"]
            out[f"{w_nm}_1S30"] = a30["mult"]
            out[f"{w_nm}_1S80"] = a80["mult"]
            out[f"{w_nm}_1S120"] = a12["mult"]
            out[f"{w_nm}_1S30_Ex3"] = a30["ex3_mult"]
            out[f"{w_nm}_1S80_Ex3"] = a80["ex3_mult"]
            out[f"{w_nm}_1S80_MDD"] = a80["mdd_pct"]
        mc80, _ = rext.eval_mc50_perturb5_window(tr80, d_cut, c_cut, self.i0, self.i1_cut, 0.05, 50, 42, None)
        mc30, _ = rext.eval_mc50_perturb5_window(tr30, d_cut, c_cut, self.i0, self.i1_cut, 0.05, 50, 42, None)
        out["MC50_80_Med"] = mc80["Perturb5_Med"]
        out["MC50_80_P10"] = mc80["Perturb5_P10"]
        out["MC50_30_Med"] = mc30["Perturb5_Med"]
        out["MC50_30_P10"] = mc30["Perturb5_P10"]

        # Trade diff autopsy vs L5.3 baseline
        if is_base:
            out.update({"diff_days": 0, "rerank_days": 0, "to_cash": 0, "add_days": 0, "diff_dmean80": 0.0, "diff_dex1_80": 0.0, "diff_win_pct": 0.0})
        else:
            all_ets = sorted(set(self.base_top1.keys()) | set(top1.keys()))
            deltas, n_rr, n_tc, n_ad = [], 0, 0, 0
            for et in all_ets:
                rb, rn = self.base_top1.get(et), top1.get(et)
                if rb == rn:
                    continue
                if rn is None:
                    n_tc += 1
                elif rb is None:
                    n_ad += 1
                else:
                    n_rr += 1
                r_b = self._get_trace(rb, 80.0)[2] * 100.0 if rb is not None else 0.0
                r_n = self._get_trace(rn, 80.0)[2] * 100.0 if rn is not None else 0.0
                deltas.append(r_n - r_b)
            da = np.asarray(deltas, dtype=np.float64)
            out["diff_days"] = len(deltas)
            out["rerank_days"] = n_rr
            out["to_cash"] = n_tc
            out["add_days"] = n_ad
            out["diff_dmean80"] = round(float(da.mean()), 2) if len(da) else 0.0
            out["diff_dex1_80"] = round(float(np.sort(da)[:-1].mean()), 2) if len(da) > 1 else np.nan
            out["diff_win_pct"] = round(float((da > 0).mean() * 100.0), 1) if len(da) else np.nan

        out["_top1"] = top1
        out["_tr80"] = tr80
        out["_p80"] = p80
        if not is_base:
            self._res_cache[sig_key] = dict(out)
        return out


def eval_joint50_l53(
    df: pd.DataFrame, b52: dict[str, Any], px: dict[str, Any],
    fv: dict[str, Any], l53_nb_veto_fn: Callable[[dict[str, Any], float], np.ndarray],
    spec_fn: Callable[[dict[str, Any], np.ndarray, np.ndarray, float, float], tuple[np.ndarray, np.ndarray]],
    end_date: str, n_runs: int = 50,
) -> dict[str, Any]:
    """50x +-10% simultaneous perturbation of L5.2 core + L5.3 NB gate + candidate parameters."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, OOS26_LO, side="left"))
    cb80, cs80 = core.calc_fee_rates(80.0)
    jj, sig_ti, hd = df["j"].to_numpy(np.int32), df["sig_ti"].to_numpy(np.int32), b52["hd"]
    tr_cache: dict[tuple[int, int], tuple[int, np.ndarray, float]] = {}
    s2_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] = {}
    rng = np.random.default_rng(20261214)
    ew_ms, s2_ms, a1_ms, o26_ms = [], [], [], []
    br = b52["br"]
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])

    for _ in range(n_runs):
        sc_pre_p, c6_p = core._build_perturbed_l5_pre(df, b52, rng)
        new_pb_p = np.where((dma20 >= -0.03 * rng.uniform(0.9, 1.1)) & (dma20 <= 0.08 * rng.uniform(0.9, 1.1)), 15.0 * rng.uniform(0.9, 1.1), 0.0)
        sc_pre_l52_p = np.where((br == "PB") & (sc_pre_p > -1e8), sc_pre_p - old_pb + new_pb_p, sc_pre_p)
        sc_l52_p = s4a._apply_npol_ge2(df, np.where((sc_pre_l52_p >= 95.0) & c6_p, -1e9, sc_pre_l52_p), br)

        ws, ts = float(rng.uniform(0.9, 1.1)), float(rng.uniform(0.9, 1.1))
        # Apply L5.3 NB_MISS2_GE13T_NONPOL with +-10% threshold perturbation
        nb_v = l53_nb_veto_fn(fv, ts)
        top1_52, *_ = ref._pick_and_sort_pool(df, sc_l52_p, hd, None, None, -2.0, 4.5, 95.0, b52["tr"], b52["tie"], b52["veto"], i1_cut)
        bad_52 = [et for et, r0 in top1_52.items() if br[r0] != "POL" and nb_v[r0]]
        sc53_p = sc_l52_p.copy()
        if bad_52:
            sc53_p[np.isin(sig_ti + 1, bad_52)] = -1e9

        sc_p, tr_p = spec_fn(fv, sc_pre_l52_p, sc53_p, ws, ts)
        top1, pool, *_ = ref._pick_and_sort_pool(df, sc_p, hd, None, None, -2.0, 4.5, 95.0, tr_p, b52["tie"], b52["veto"], i1_cut)
        dr_l: list[list[float]] = [[] for _ in range(i1_cut + 1)]
        tr80_p = {}
        for et, r0 in sorted(top1.items()):
            if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
                continue
            k = (r0, int(hd[r0]))
            if k not in tr_cache:
                tr_cache[k] = ref._trace_trade_px(px, int(jj[r0]), et, i1_cut, int(hd[r0]), float(px["ao"][et, int(jj[r0])]), cb80, cs80)
            ex_t, dr_t, net_t = tr_cache[k]
            tr80_p[et] = (ex_t, dr_t, net_t, int(sig_ti[r0]))
            for si, rv in enumerate(dr_t):
                if et + si <= i1_cut:
                    dr_l[et + si].append(float(rv))
        p80_a = np.array([float(np.mean(x)) if x else 0.0 for x in dr_l], dtype=np.float64)
        ew_ms.append(float(np.prod(1.0 + p80_a[i0_full:])))
        a1_ms.append(ref._replay_single_slot(tr80_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_full, i1_cut, 0)["mult"])
        if i0_o26 < i1_cut:
            o26_ms.append(ref._replay_single_slot(tr80_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_o26, i1_cut, 0)["mult"])
        s2_ms.append(rext.eval_k_slot_portfolio(px, df, pool, sig_ti, jj, hd, None, None, b52["veto"], i0_full, i1_cut, K=2, rt_bps=80.0, trace_cache=s2_cache)["FULL"]["mult"])
    return {
        "Joint50_EW80_Med": round(float(np.median(ew_ms)), 2),
        "Joint50_EW80_P10": round(float(np.percentile(ew_ms, 10)), 2),
        "Joint50_2S80_Med": round(float(np.median(s2_ms)), 2),
        "Joint50_1S80_Med": round(float(np.median(a1_ms)), 2),
        "Joint50_1S80_P10": round(float(np.percentile(a1_ms, 10)), 2),
        "Joint50_OOS26_1S80_Med": round(float(np.median(o26_ms)), 2) if o26_ms else np.nan,
    }


def spot_check_a_daily_l53(
    df: pd.DataFrame, sc_base: np.ndarray, sc_new: np.ndarray, tr_new: np.ndarray,
    b52: dict[str, Any], px: dict[str, Any], end_date: str = FULL_END, top_k: int = 5,
) -> list[dict[str, Any]]:
    """Verify top-k changed trades (by |ret|) against raw a_daily + a_delisted_daily (< 1e-6)."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    top1_b, *_ = ref._pick_and_sort_pool(df, sc_base, b52["hd"], None, None, -2.0, 4.5, 95.0, b52["tr"], b52["tie"], b52["veto"], i1_cut)
    top1_n, *_ = ref._pick_and_sort_pool(df, sc_new, b52["hd"], None, None, -2.0, 4.5, 95.0, tr_new, b52["tie"], b52["veto"], i1_cut)
    cb80, cs80 = core.calc_fee_rates(80.0)
    jj, hd = df["j"].to_numpy(np.int32), b52["hd"]
    diffs = []
    for et in sorted(set(top1_b) | set(top1_n)):
        rb, rn = top1_b.get(et), top1_n.get(et)
        if rb == rn:
            continue
        r_chk = rn if rn is not None else rb
        m = int(jj[r_chk])
        ex_t, _, net_r = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r_chk]), float(px["ao"][et, m]), cb80, cs80)
        diffs.append((abs(net_r), int(r_chk), et, ex_t, float(net_r)))
    diffs.sort(reverse=True)
    picked = diffs[:top_k]
    if not picked:
        return []

    tks = {str(px["tickers"][int(jj[r])]) for _, r, _, _, _ in picked}
    ad_parts = []
    for pq_p in (SIM / "data/cn_hk_price_db/a_daily.parquet", SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"):
        if pq_p.exists():
            part = pd.read_parquet(pq_p, columns=["date", "ticker", "open", "close", "adj_close"], filters=[("ticker", "in", list(tks))])
            if not part.empty:
                ad_parts.append(part)
    ad = pd.concat(ad_parts, ignore_index=True)
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad_lu = ad.drop_duplicates(["ticker", "ds"]).set_index(["ticker", "ds"])

    out = []
    for _, r, et, ex_t, net_r in picked:
        m = int(jj[r])
        tk = str(px["tickers"][m])
        d_in, d_out = str(dates[et]), str(dates[ex_t])
        if (tk, d_in) not in ad_lu.index:
            continue
        row_in = ad_lu.loc[(tk, d_in)]
        if (tk, d_out) in ad_lu.index:
            row_out = ad_lu.loc[(tk, d_out)]
        else:
            sub_tk = ad[(ad["ticker"] == tk) & (ad["ds"] <= d_out)].sort_values("ds")
            if sub_tk.empty:
                continue
            row_out = sub_tk.iloc[-1]
        q_in = float(row_in["adj_close"]) / float(row_in["close"]) if float(row_in["close"]) > 0 else 1.0
        q_out = float(row_out["adj_close"]) / float(row_out["close"]) if float(row_out["close"]) > 0 else 1.0
        px_in_raw = float(row_in["open"]) * q_in
        px_out_raw = float(row_out["adj_close"]) if ex_t == i1_cut else float(row_out["open"]) * q_out
        raw_ret = float((px_out_raw * (1.0 - cs80)) / (px_in_raw * (1.0 + cb80)) - 1.0)
        err = abs(raw_ret - net_r)
        out.append({
            "ticker": tk, "code6": str(df["code6"].iat[r]), "name": str(df["name"].iat[r]),
            "entry_date": d_in, "exit_date": d_out, "bt_ret80_pct": round(net_r * 100.0, 4),
            "raw_ret80_pct": round(raw_ret * 100.0, 4), "abs_diff": float(f"{err:.2e}"), "pass": err < 1e-6,
        })
    return out


def extract_2026_swaps(
    df: pd.DataFrame, sc_base: np.ndarray, sc_new: np.ndarray, tr_new: np.ndarray,
    b52: dict[str, Any], fv: dict[str, Any], px: dict[str, Any], end_date: str = FULL_END,
) -> list[dict[str, Any]]:
    """Extract exact 2026 Top-1 stock swaps vs L5.3 baseline with 80bps net returns."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    top1_b, *_ = ref._pick_and_sort_pool(df, sc_base, b52["hd"], None, None, -2.0, 4.5, 95.0, b52["tr"], b52["tie"], b52["veto"], i1_cut)
    top1_n, *_ = ref._pick_and_sort_pool(df, sc_new, b52["hd"], None, None, -2.0, 4.5, 95.0, tr_new, b52["tie"], b52["veto"], i1_cut)
    cb80, cs80 = core.calc_fee_rates(80.0)
    jj, hd = df["j"].to_numpy(np.int32), b52["hd"]
    swaps = []
    for et in sorted(set(top1_b) | set(top1_n)):
        ed = str(dates[et])
        if ed < OOS26_LO:
            continue
        rb, rn = top1_b.get(et), top1_n.get(et)
        if rb == rn:
            continue
        r_b = ref._trace_trade_px(px, int(jj[rb]), et, i1_cut, int(hd[rb]), float(px["ao"][et, int(jj[rb])]), cb80, cs80)[2] * 100.0 if rb is not None else 0.0
        r_n = ref._trace_trade_px(px, int(jj[rn]), et, i1_cut, int(hd[rn]), float(px["ao"][et, int(jj[rn])]), cb80, cs80)[2] * 100.0 if rn is not None else 0.0
        swaps.append({
            "entry_date": ed,
            "old": f"{df['code6'].iat[rb]} {df['name'].iat[rb]}({b52['br'][rb]},{fv['core_tier_str'][rb][:2]})" if rb is not None else "CASH",
            "old_ret80": round(r_b, 2),
            "new": f"{df['code6'].iat[rn]} {df['name'].iat[rn]}({b52['br'][rn]},{fv['core_tier_str'][rn][:2]})" if rn is not None else "CASH",
            "new_ret80": round(r_n, 2),
            "delta_pct": round(r_n - r_b, 2),
        })
    return swaps
