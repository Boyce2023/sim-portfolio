#encoding:gbk
"""
中金财富大 QMT 原生内置接口 1分钟线 / tick 探针 v3 (彻底不碰 xtquant)
"""
from datetime import datetime
import json
import os

BRIDGE_DIR = r"\\tsclient\qmt_bridge"
TEST_CODE = "000001.SZ"
TASKS = [
    ("1m", "2026", "20261201092500", "20261201150500"),
    ("1m", "2025", "20250616092500", "20250616150500"),
    ("1m", "2024", "20240614092500", "20240614150500"),
    ("1m", "2023", "20230615092500", "20230615150500"),
    ("1m", "2022", "20220615092500", "20220615150500"),
    ("1m", "2021", "20210615092500", "20210615150500"),
    ("tick", "2026", "20261201092500", "20261201150500"),
    ("tick", "2025", "20251201092500", "20251201150500"),
    ("tick", "2024", "20241202092500", "20241202150500"),
]

_ST = {"idx": 0, "done": False, "apis": [], "results": []}


def _log(msg):
    print("[{0}][1M_PROBE_V3] {1}".format(datetime.now().strftime("%H:%M:%S"), msg))


def _save():
    out = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_code": TEST_CODE,
        "done": _ST["done"],
        "progress": "{0}/{1}".format(_ST["idx"], len(TASKS)),
        "ctx_apis": _ST["apis"],
        "results": _ST["results"],
    }
    try:
        with open(os.path.join(BRIDGE_DIR, "qmt_1m_probe_result.json"), "wb") as f:
            f.write(json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8"))
    except Exception as e:
        _log("写盘失败: {0}".format(e))


def _summ(obj):
    if obj is None:
        return {"rows": 0}
    try:
        if isinstance(obj, dict):
            if TEST_CODE in obj:
                return _summ(obj[TEST_CODE])
            return {"rows": len(obj), "type": "dict", "keys": list(obj.keys())[:5]}
        if hasattr(obj, "shape"):
            n = int(obj.shape[0])
            cols = list(obj.columns)[:6] if hasattr(obj, "columns") else []
            f0 = str(obj.index[0]) if (n > 0 and hasattr(obj, "index")) else ""
            f1 = str(obj.index[-1]) if (n > 0 and hasattr(obj, "index")) else ""
            return {"rows": n, "cols": cols, "first": f0, "last": f1}
        return {"rows": len(obj), "type": type(obj).__name__}
    except Exception as e:
        return {"rows": -1, "err": str(e)}


def init(ContextInfo):
    _ST["idx"] = 0
    _ST["done"] = False
    _ST["results"] = []
    _ST["apis"] = [k for k in dir(ContextInfo) if any(w in k.lower() for w in ("data", "download", "history", "market", "tick", "kline"))]
    _log("原生接口探测启动 | 可用接口={0}".format(_ST["apis"]))
    _save()
    ContextInfo.run_time("on_timer", "1nSecond", datetime.now().strftime("%Y-%m-%d 00:00:00"))


def on_timer(ContextInfo):
    if _ST["done"]:
        return
    if _ST["idx"] >= len(TASKS):
        _ST["done"] = True
        _save()
        _log("全部{0}项探测完成!".format(len(TASKS)))
        return
    period, yr, s_dt, e_dt = TASKS[_ST["idx"]]
    _ST["idx"] += 1
    item = {"period": period, "year": yr, "date": s_dt[:8]}
    dl_fn = getattr(ContextInfo, "download_history_data", None) or globals().get("download_history_data")
    if callable(dl_fn):
        try:
            dl_fn(TEST_CODE, period, s_dt[:8], e_dt[:8])
            item["dl"] = "ok"
        except Exception as e:
            item["dl_err"] = str(e)
    else:
        item["dl"] = "no_api"

    gm = getattr(ContextInfo, "get_market_data_ex", None)
    if callable(gm):
        try:
            d = gm(["open", "high", "low", "close", "volume", "amount"], [TEST_CODE], period=period, start_time=s_dt, end_time=e_dt, count=-1, dividend_type="none", fill_data=False)
            item["ex"] = _summ(d)
        except Exception as e:
            item["ex_err"] = str(e)
    _ST["results"].append(item)
    _save()
    _log("完成 {0} {1} -> {2}".format(period, yr, json.dumps(item, ensure_ascii=False)))


def handlebar(ContextInfo):
    pass
