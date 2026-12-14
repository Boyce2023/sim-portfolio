#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_prepare_caches.py — Build pre-switch V3 ledgers, L2_M30 main pools, and universal stk_map."""
from __future__ import annotations

import json, os, pickle, subprocess, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _w4c_common as wc  # noqa: E402

for _p in (wc.W3_DIR, wc.TRACK4):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from _t2_yield_data import dt_px_half_up, load_universal_stk_map, rescale_native_mtm  # noqa: E402
from s5_tier2_uncond_yield_engine import run_s5_tier2_forward_mirror  # noqa: E402

PY = "/opt/homebrew/bin/python3.13"


def _extract_nosw_subprocesses() -> dict[str, pd.DataFrame]:
    """Run clean isolated subprocesses to avoid sys.path module collisions across Track 2 & Track 3."""
    abn_pq = wc.CACHE_DIR / "abn_combo_v3_nosw.parquet"
    c1_pq = wc.CACHE_DIR / "c1_v3_dt10_nosw.parquet"
    d4b_pq = wc.CACHE_DIR / "duli4b_v3_nosw.parquet"

    if not abn_pq.exists():
        code_abn = f"""
import sys, pandas as pd
sys.path.insert(0, '{wc.SIM}/backtests_astock/rd_subacct_v3_opt_20261214/track2_abn_m5b')
import _v3_common as vc, _v3_loader as vl, _common_26h2 as c26
from importlib import import_module
abn_audit = import_module('02c_abn_v3_audit')
ctx = c26.load_market_context()
s4 = pd.read_parquet(vc.CACHE_DIR / 's4_mother_pool.parquet')
c3 = pd.read_parquet(vc.CACHE_DIR / 'c3_mother_pool.parquet')
stk_map, rst_map = vl.load_stk_and_rst(ctx, set(s4['code6']) | set(c3['code6']))
df = abn_audit.build_combo_df(s4, c3, stk_map, rst_map, ctx, sp_lo=0.01, c3_hold=2, c3_zt=True, use_a14_c3=True, use_ge13t=False)
df.to_parquet('{abn_pq}', index=False)
print('abn_nosw rows:', len(df))
"""
        subprocess.run([PY, "-c", code_abn], check=True)

    if not c1_pq.exists():
        code_c1 = f"""
import sys, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, '{wc.SIM}/backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b')
import _lib_core as lc
from importlib import import_module
c1m = import_module('c1_deepdip.06_build_c1_v3')
u = pd.read_parquet(lc.RD1_W2 / '_cache/univ_full_pit.parquet')
u['buy_date'] = u['date'].astype(str).str[:10]
u['sig_date'] = u['t1_date'].astype(str).str[:10]
u['code6'] = u['code6'].astype(str).str.zfill(6)
mb = pd.read_parquet(lc.BREADTH_PQ)
mb['date'] = mb['date'].astype(str).str[:10]
u = u.merge(mb[['date', 't1_adv_pct', 't1_zt_cnt', 't1_dt_cnt', 't1_mkt_amt_ratio_20d']], left_on='buy_date', right_on='date', how='left', suffixes=('', '_mb'))
codes = sorted(u.loc[(u['mkt'] == '20cm') & (u['t1_ret'] <= -0.05), 'code6'].unique())
sfc = pq.read_table(lc.SFC_PQ, columns=['date','code6','open','high','close','adj_close','qfq_factor','is_zt','is_dt','is_yizi'], filters=[('code6','in',codes),('date','>=','2021-01-01')]).to_pandas()
sfc['date'] = sfc['date'].astype(str).str[:10]; sfc['code6'] = sfc['code6'].astype(str).str.zfill(6)
sfc = sfc.sort_values(['code6','date']).drop_duplicates(['code6','date'], keep='last')
stk_px = {{c6: {{'dates': g['date'].tolist(), 'd2i': {{d: i for i, d in enumerate(g['date'])}}, 'open': g['open'].to_numpy(float), 'high': g['high'].to_numpy(float), 'close': g['close'].to_numpy(float), 'adj_c': g['adj_close'].to_numpy(float), 'qfs': g['qfq_factor'].to_numpy(float), 'is_zt': g['is_zt'].fillna(False).to_numpy(bool), 'is_dt': g['is_dt'].fillna(False).to_numpy(bool), 'is_yz': g['is_yizi'].fillna(False).to_numpy(bool)}} for c6, g in sfc.groupby('code6', sort=False)}}
df = c1m.attach_mtm(c1m.build_c1_slice(u, dt_min=10, min_mkt_t=0.0), stk_px)
df.to_parquet('{c1_pq}', index=False)
print('c1_nosw rows:', len(df))
"""
        subprocess.run([PY, "-c", code_c1], check=True)

    if not d4b_pq.exists():
        code_d4b = f"""
import sys, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, '{wc.SIM}/backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b')
import _lib_core as lc
from importlib import import_module
d4m = import_module('duli4b.04_build_duli4b_v3')
ctx = lc.c26.load_market_context(); cal = ctx['cal']
d4b = d4m.le.norm_ledger(pd.read_parquet(lc.TRANS_DIR / 'duli4b_trades.parquet'))
d4b['zdjk_ext'] = [lc.is_zdjk_pit(r.sig_date, r.buy_date, r.code6) for r in d4b.itertuples(index=False)]
codes = sorted(d4b['code6'].unique())
sfc = pq.read_table(lc.SFC_PQ, columns=['date','code6','mkt','listed_days','open','high','low','close','pre_close','adj_close','qfq_factor','is_zt','is_dt','is_yizi','reg_letter_10d','tox_90d','amt_yi'], filters=[('code6','in',codes),('date','>=','2021-01-01')]).to_pandas()
sfc['date'] = sfc['date'].astype(str).str[:10]; sfc['code6'] = sfc['code6'].astype(str).str.zfill(6)
sfc = sfc.sort_values(['code6','date'], kind='mergesort').drop_duplicates(['code6','date'], keep='last')
sp_map, _ = lc.c26.compute_abn_series_for_codes(sfc, cal, ctx['idx_maps'])
stk_px = {{c6: {{'dates': g['date'].tolist(), 'd2i': {{d: i for i, d in enumerate(g['date'])}}, 'open': g['open'].to_numpy(float), 'high': g['high'].to_numpy(float), 'close': g['close'].to_numpy(float), 'pre_close': g['pre_close'].to_numpy(float), 'adj_c': g['adj_close'].to_numpy(float), 'qfs': g['qfq_factor'].to_numpy(float), 'is_zt': g['is_zt'].fillna(False).to_numpy(bool), 'is_dt': g['is_dt'].fillna(False).to_numpy(bool), 'is_yz': g['is_yizi'].fillna(False).to_numpy(bool)}} for c6, g in sfc.groupby('code6', sort=False)}}
sig_f = sfc[['date','code6','reg_letter_10d','tox_90d','amt_yi']].rename(columns={{'date':'buy_date'}})
d4b = d4b.merge(sig_f, on=['buy_date','code6'], how='left')
d4b['sp10'] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[0] for r in d4b.itertuples(index=False)]
d4b['sp30'] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[1] for r in d4b.itertuples(index=False)]
d4b['a14_ok'] = (~d4b['zdjk_ext']) & (d4b['reg_letter_10d'].fillna(0)==0) & (~d4b['tox_90d'].fillna(False)) & (d4b['sp10']>0.0) & (d4b['sp30']>18.0)
op_map = dict(zip(zip(sfc['date'], sfc['code6']), sfc['open'].astype(float)))
cl_map = dict(zip(zip(sfc['date'], sfc['code6']), sfc['close'].astype(float)))
bars_un = lc.load_5m_bars(set(codes), op_map, cl_map, only_all_strat=False)
tr = d4m.sim_d4b_ledger(d4b[d4b['a14_ok']].copy(), stk_px, bars_un, '5M_1345_NOTZT')
tr.to_parquet('{d4b_pq}', index=False)
print('d4b_nosw rows:', len(tr))
"""
        subprocess.run([PY, "-c", code_d4b], check=True)

    return {
        "AbnCombo_V3_NoSw": pd.read_parquet(abn_pq),
        "C1_V3_DT10_NoSw": pd.read_parquet(c1_pq),
        "Duli4b_V3_NoSw": pd.read_parquet(d4b_pq),
    }


def _apply_l2_m30(df: pd.DataFrame, stk_map: dict[str, dict[str, Any]], cal_set: set[str], thr: float = -0.030) -> pd.DataFrame:
    recs = []
    for r in df.to_dict("records"):
        if str(r["sid"]) == "s_20cm_l2_inst" and not bool(r.get("is_untrig", False)):
            c6 = str(r["code6"]).zfill(6)
            stk = stk_map.get(c6)
            bd, ed = str(r["buy_date"])[:10], str(r["exit_date"])[:10]
            segs = json.loads(r["mtm_pairs_json"]) if isinstance(r["mtm_pairs_json"], str) else list(r["mtm_pairs_json"])
            if stk and bd in stk["d2i"] and ed in stk["d2i"] and segs:
                b0, e_nat = stk["d2i"][bd], stk["d2i"][ed]
                if (not bool(stk["is_zt"][b0])) and b0 + 1 <= e_nat:
                    k1 = b0 + 1
                    pc1, o1 = float(stk["pre_close"][k1]), float(stk["open"][k1])
                    dt1 = dt_px_half_up(pc1, str(stk["mkt"][k1]), bool(stk["is_st"][k1]))
                    if pc1 > 0 and (o1 / pc1 - 1.0) < thr and o1 > dt1 + 0.005:
                        buy_adj = float(stk["ao"][b0]) if int(r["buy_hhmm"]) <= 925 else float(stk["ac"][b0]) / float(segs[0][1])
                        ex_adj = float(stk["ao"][k1])
                        nr = (ex_adj / buy_adj) * 0.992 - 1.0
                        pairs = []
                        if stk["dates"][b0] in cal_set:
                            pairs.append([stk["dates"][b0], float(stk["ac"][b0]) / buy_adj])
                        if stk["dates"][k1] in cal_set:
                            pairs.append([stk["dates"][k1], (ex_adj * 0.992) / float(stk["ac"][b0])])
                        r = {**r, "exit_date": stk["dates"][k1], "exit_hhmm": 925, "net_ret": float(nr), "mtm_pairs_json": json.dumps(pairs)}
        recs.append(r)
    return pd.DataFrame(recs)


def main() -> None:
    t0 = time.time()
    manifest = json.load(open(wc.MANIFEST_JSON, encoding="utf-8"))
    v3_canon = {s["id"]: wc.norm_v3_ledger(pd.read_parquet(s["parquet_path"]), s["id"]) for s in manifest["subacct_7"]}
    v3_nosw_raw = _extract_nosw_subprocesses()
    v3_nosw = {k: wc.norm_v3_ledger(df, k) for k, df in v3_nosw_raw.items()}
    # Also split AbnCombo_V3_NoSw into S4_Pure_NoSw and C3_A14_NoSw
    abn_raw = v3_nosw_raw["AbnCombo_V3_NoSw"]
    v3_nosw["S4_Pure_NoSw"] = wc.norm_v3_ledger(abn_raw[abn_raw["leg"] == "S4_Pure"], "S4_Pure_NoSw")
    v3_nosw["C3_A14_NoSw"] = wc.norm_v3_ledger(abn_raw[abn_raw["leg"] == "C3_A14"], "C3_A14_NoSw")

    ctx = load_track1_fast_ctx()
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]

    all_codes = set()
    for df in list(v3_canon.values()) + list(v3_nosw.values()):
        all_codes.update(df["code6"].astype(str).str.zfill(6).tolist())
    for df in (cache["v2_p13"], cache["v3_clean"]):
        all_codes.update(df.loc[df["sid"] == "s_20cm_l2_inst", "code6"].astype(str).str.zfill(6).tolist())

    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")
    cal_set = set(cache["cal_h"]) | set(cache["cal_l"])
    v2_l2m30 = _apply_l2_m30(cache["v2_p13"], stk_map, cal_set, -0.030)
    v3_l2m30 = _apply_l2_m30(cache["v3_clean"], stk_map, cal_set, -0.030)

    r2_p = run_s5_tier2_forward_mirror(base["assets"], v2_l2m30, None, stk_map, ctx["rk_h"], cache["cal_h"], prev_all, rp["hs300_map"], fee_bps=80.0, ice_3d_map=rp["ice_3d_max"])
    r3_p = run_s5_tier2_forward_mirror(base["assets"], v3_l2m30, None, stk_map, ctx["rk_l"], cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=80.0, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    m2_p = float(np.prod(1.0 + r2_p["dr"]))
    m3_p = float(np.prod(1.0 + r3_p["dr"]))
    print(f"[L2_M30 PARITY 80bps] M2={m2_p:.2f}x (exp 42429.80x) | M3={m3_p:.2f}x (exp 128536.91x)")

    with open(wc.CACHE_DIR / "w4c_master_cache.pkl", "wb") as f:
        pickle.dump({
            "v3_canon": v3_canon, "v3_nosw": v3_nosw,
            "v2_l2m30": v2_l2m30, "v3_l2m30": v3_l2m30,
            "stk_map": stk_map,
        }, f)
    print(f"[STEP0 DONE in {time.time()-t0:.1f}s] stk_map={len(stk_map)} codes")


if __name__ == "__main__":
    main()
