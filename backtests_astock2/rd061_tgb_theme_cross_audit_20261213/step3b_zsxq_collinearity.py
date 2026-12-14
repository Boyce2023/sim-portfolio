import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

THIS = Path(__file__).resolve().parent
DATA = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
scores = pd.read_parquet(THIS / "tgb_pit_theme_scores.parquet")
mkt = pd.read_parquet(THIS / "mkt_daily_pit.parquet")
cal = mkt["date"].astype(str).tolist()
c2i = {d: i for i, d in enumerate(cal)}

sc = scores[scores["day_n_kol"] >= 3].copy()
sc["sig_date"] = sc["buy_date"].map(lambda d: cal[c2i[d] - 1] if (d in c2i and c2i[d] > 0) else None)

# 1. Collinearity vs ZSXQ Theme PIT features
z1 = pq.read_table(DATA / "feature_store/zsxq_theme_pit_features.parquet",
                   columns=["trade_date", "theme_layer", "theme_id", "eod_indep_cnt", "eod_all_z60", "eod_all_surge60", "eod_price_hike_z60"]).to_pandas()
z1 = z1[(z1["theme_layer"] == "SUB_THEME") & (z1["trade_date"] >= "2025-01-01")].copy()
z2 = pq.read_table(DATA / "feature_store/zsxq_v2_event_state_pit.parquet",
                   columns=["trade_date", "theme_layer", "theme_id", "sm_S_3d", "sm_S_10d", "sm_lifecycle_code"]).to_pandas()
z2 = z2[(z2["theme_layer"] == "SUB_THEME") & (z2["trade_date"] >= "2025-01-01")].copy()

m1 = sc.merge(z1, left_on=["sig_date", "sub_theme"], right_on=["trade_date", "theme_id"], how="inner")
m2 = sc.merge(z2, left_on=["sig_date", "sub_theme"], right_on=["trade_date", "theme_id"], how="inner")

out = {"n_zsxq_theme": len(m1), "n_zsxq_v2": len(m2), "zsxq_theme": {}, "zsxq_v2": {}}
print(f"=== TRACK 3 COLLINEARITY vs ZSXQ THEME (n={len(m1)}) & ZSXQ V2 STATE (n={len(m2)}) ===")
for sc_col in ("s_raw", "s_reg_pit", "s_reg_warm", "s_th_pit"):
    r1 = {}
    for fc in ("eod_indep_cnt", "eod_all_z60", "eod_all_surge60", "eod_price_hike_z60"):
        ok = m1[[sc_col, fc]].dropna()
        r1[fc] = round(float(ok[sc_col].corr(ok[fc])), 4) if len(ok) > 10 and ok[sc_col].std() > 0 else 0.0
    r2 = {}
    for fc in ("sm_S_3d", "sm_S_10d", "sm_lifecycle_code"):
        ok = m2[[sc_col, fc]].dropna()
        r2[fc] = round(float(ok[sc_col].corr(ok[fc])), 4) if len(ok) > 10 and ok[sc_col].std() > 0 else 0.0
    out["zsxq_theme"][sc_col] = r1
    out["zsxq_v2"][sc_col] = r2
    print(f"  {sc_col:10s} | zsxq_theme={r1} | zsxq_v2={r2}")

(THIS / "step3b_zsxq_collinearity.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
