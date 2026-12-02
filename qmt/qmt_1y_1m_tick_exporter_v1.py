#encoding:gbk
"""
中金财富大 QMT 过去 1 年回测数据批量只读导出器 v2 (零读盘+纯wb分块版)
====================================================================
- 零交易代码; 零文件读取(内置 420 条任务清单); 全程仅用已验证允许的 wb 模式写盘
"""
from datetime import datetime
import json
import os

BRIDGE_DIR = r"\\tsclient\qmt_bridge"
BATCH_SIZE = 3
FLUSH_EVERY = 21

_PACKED_PAIRS = """
603366.SH:20261120 603366.SH:20261116 603366.SH:20261113 301052.SZ:20261113 603366.SH:20261112 601599.SH:20261112 301052.SZ:20261112 002313.SZ:20261112 002578.SZ:20261111 002313.SZ:20261111
601599.SH:20261109 300709.SZ:20261109 300709.SZ:20261106 688809.SH:20261105 688200.SH:20261105 688037.SH:20261105 001219.SZ:20261105 603587.SH:20261104 002578.SZ:20261104 603587.SH:20261103
001219.SZ:20261103 001219.SZ:20261102 000678.SZ:20261029 300916.SZ:20261028 002724.SZ:20261028 300916.SZ:20261027 002724.SZ:20261027 000678.SZ:20261027 603278.SH:20261026 603696.SH:20261023
603278.SH:20261023 600825.SH:20261023 300006.SZ:20261023 002929.SZ:20261023 002724.SZ:20261023 603696.SH:20261022 300006.SZ:20261022 002929.SZ:20261022 605488.SH:20261021 300852.SZ:20261021
002829.SZ:20261021 002696.SZ:20261021 605488.SH:20261020 300852.SZ:20261020 600825.SH:20261019 002829.SZ:20261016 002696.SZ:20261016 688517.SH:20261014 002242.SZ:20261014 688517.SH:20261013
002242.SZ:20261013 688244.SH:20260930 688244.SH:20260929 603230.SH:20260929 001216.SZ:20260928 300324.SZ:20260924 001216.SZ:20260924 603230.SH:20260923 300324.SZ:20260923 001216.SZ:20260923
601579.SH:20260922 002965.SZ:20260922 300992.SZ:20260921 002965.SZ:20260921 000993.SZ:20260921 000993.SZ:20260918 601579.SH:20260917 300992.SZ:20260917 000993.SZ:20260917 000993.SZ:20260916
600088.SH:20260915 000993.SZ:20260915 600088.SH:20260914 000993.SZ:20260914 000978.SZ:20260914 000978.SZ:20260911 000759.SZ:20260911 000759.SZ:20260910 601086.SH:20260908 601086.SH:20260907
600657.SH:20260907 601086.SH:20260904 600657.SH:20260904 600371.SH:20260904 002297.SZ:20260904 600371.SH:20260903 300189.SZ:20260903 002297.SZ:20260903 002084.SZ:20260903 300189.SZ:20260902
003040.SZ:20260902 002084.SZ:20260902 688152.SH:20260901 688152.SH:20260831 603002.SH:20260831 000017.SZ:20260831 603002.SH:20260828 301177.SZ:20260828 003040.SZ:20260828 301177.SZ:20260827
003040.SZ:20260827 000017.SZ:20260827 002412.SZ:20260826 002412.SZ:20260825 301129.SZ:20260820 301129.SZ:20260819 603221.SH:20260818 603118.SH:20260818 002081.SZ:20260818 002081.SZ:20260817
603118.SH:20260814 002552.SZ:20260814 002552.SZ:20260811 605179.SH:20260807 603221.SH:20260807 300270.SZ:20260807 300489.SZ:20260806 002827.SZ:20260806 688661.SH:20260805 688530.SH:20260805
300843.SZ:20260805 300489.SZ:20260805 300270.SZ:20260805 002827.SZ:20260805 000815.SZ:20260805 605179.SH:20260804 603261.SH:20260804 300795.SZ:20260804 603261.SH:20260803 300795.SZ:20260803
000815.SZ:20260803 300169.SZ:20260731 002879.SZ:20260731 300169.SZ:20260730 601606.SH:20260729 601606.SH:20260728 002879.SZ:20260728 001258.SZ:20260728 300510.SZ:20260727 001258.SZ:20260727
300510.SZ:20260724 002695.SZ:20260724 001259.SZ:20260724 600744.SH:20260723 003026.SZ:20260723 688072.SH:20260722 301421.SZ:20260722 300137.SZ:20260722 002695.SZ:20260722 001259.SZ:20260722
600664.SH:20260721 003026.SZ:20260721 600744.SH:20260720 600664.SH:20260717 301520.SZ:20260717 301520.SZ:20260716 605090.SH:20260715 600664.SH:20260715 301520.SZ:20260715 605090.SH:20260714
600793.SH:20260714 301520.SZ:20260714 000004.SZ:20260709 600793.SH:20260708 301191.SZ:20260708 002141.SZ:20260708 301191.SZ:20260707 002141.SZ:20260707 301008.SZ:20260706 000004.SZ:20260706
301008.SZ:20260703 002929.SZ:20260703 603983.SH:20260702 600076.SH:20260702 002929.SZ:20260702 002674.SZ:20260702 603983.SH:20260701 600076.SH:20260701 688376.SH:20260629 002674.SZ:20260629
688376.SH:20260626 300721.SZ:20260625 002830.SZ:20260625 002580.SZ:20260625 000571.SZ:20260625 600397.SH:20260624 600353.SH:20260624 600162.SH:20260624 300721.SZ:20260624 002830.SZ:20260624
002580.SZ:20260624 000571.SZ:20260624 600353.SH:20260623 600162.SH:20260623 600397.SH:20260622 000032.SZ:20260622 300964.SZ:20260618 000032.SZ:20260618 300964.SZ:20260617 688170.SH:20260616
600962.SH:20260616 301566.SZ:20260616 301458.SZ:20260616 000506.SZ:20260616 000032.SZ:20260616 600962.SH:20260615 000506.SZ:20260615 000032.SZ:20260615 688216.SH:20260612 002165.SZ:20260612
688216.SH:20260611 600403.SH:20260611 002165.SZ:20260611 300197.SZ:20260610 300626.SZ:20260609 300353.SZ:20260609 300197.SZ:20260609 600403.SH:20260608 300626.SZ:20260608 300353.SZ:20260608
600726.SH:20260604 600162.SH:20260603 301329.SZ:20260603 600162.SH:20260602 301329.SZ:20260602 000539.SZ:20260602 600726.SH:20260601 600162.SH:20260601 600162.SH:20260529 002957.SZ:20260529
000759.SZ:20260529 600162.SH:20260528 000759.SZ:20260528 000539.SZ:20260528 002957.SZ:20260527 688055.SH:20260526 001259.SZ:20260526 603779.SH:20260525 688055.SH:20260522 603779.SH:20260522
688143.SH:20260521 002918.SZ:20260521 001259.SZ:20260521 600850.SH:20260520 688143.SH:20260519 600850.SH:20260519 002918.SZ:20260518 600396.SH:20260515 601991.SH:20260514 600396.SH:20260514
002081.SZ:20260513 601991.SH:20260511 002081.SZ:20260511 688584.SH:20260508 002081.SZ:20260508 688584.SH:20260507 600379.SH:20260507 603318.SH:20260506 600379.SH:20260506 603318.SH:20260430
002081.SZ:20260429 603060.SH:20260428 603060.SH:20260427 600961.SH:20260424 002081.SZ:20260424 600961.SH:20260423 600961.SH:20260422 600683.SH:20260420 300798.SZ:20260420 002580.SZ:20260420
300798.SZ:20260417 600683.SH:20260416 002580.SZ:20260416 603950.SH:20260415 600743.SH:20260415 603950.SH:20260414 002580.SZ:20260414 600488.SH:20260410 300571.SZ:20260410 688655.SH:20260409
600743.SH:20260409 301232.SZ:20260409 300571.SZ:20260409 300475.SZ:20260409 600488.SH:20260407 002560.SZ:20260407 603538.SH:20260403 002560.SZ:20260403 002361.SZ:20260402 688156.SH:20260401
603585.SH:20260401 600955.SH:20260401 002361.SZ:20260401 688156.SH:20260331 603601.SH:20260331 603585.SH:20260331 603538.SH:20260331 600955.SH:20260331 603601.SH:20260327 603538.SH:20260327
600396.SH:20260327 600396.SH:20260324 300042.SZ:20260320 600683.SH:20260319 301099.SZ:20260319 300042.SZ:20260319 002445.SZ:20260319 600726.SH:20260318 600683.SH:20260318 600726.SH:20260317
301099.SZ:20260317 301396.SZ:20260316 002445.SZ:20260316 301396.SZ:20260313 000815.SZ:20260311 000815.SZ:20260310 300895.SZ:20260309 300895.SZ:20260306 688530.SH:20260303 001896.SZ:20260302
688530.SH:20260227 603533.SH:20260227 300719.SZ:20260225 001896.SZ:20260225 603533.SH:20260224 300719.SZ:20260224 603616.SH:20260213 300528.SZ:20260212 603618.SH:20260211 300528.SZ:20260211
002506.SZ:20260211 603626.SH:20260210 603616.SH:20260210 002506.SZ:20260210 603626.SH:20260209 603616.SH:20260209 603334.SH:20260209 002506.SZ:20260209 688429.SH:20260206 603618.SH:20260206
603334.SH:20260206 002506.SZ:20260206 688429.SH:20260205 600916.SH:20260204 000995.SZ:20260204 002931.SZ:20260203 300063.SZ:20260202 002931.SZ:20260202 000995.SZ:20260202 600916.SH:20260130
300063.SZ:20260130 603078.SH:20260129 600531.SH:20260129 688158.SH:20260128 601212.SH:20260128 600531.SH:20260128 688158.SH:20260127 601212.SH:20260127 603078.SH:20260126 300454.SZ:20260126
300454.SZ:20260123 600785.SH:20260122 001255.SZ:20260122 000048.SZ:20260122 600785.SH:20260121 000048.SZ:20260121 603216.SH:20260120 003007.SZ:20260120 603216.SH:20260119 002202.SZ:20260119
001255.SZ:20260119 003007.SZ:20260115 002173.SZ:20260115 002202.SZ:20260113 688651.SH:20260112 002173.SZ:20260112 688651.SH:20260108 600266.SH:20260108 002413.SZ:20260108 002413.SZ:20260107
002361.SZ:20260106 001331.SZ:20260106 600266.SH:20260105 688585.SH:20251231 603278.SH:20251231 002361.SZ:20251231 688585.SH:20251230 002361.SZ:20251230 603278.SH:20251229 301469.SZ:20251229
002788.SZ:20251229 001331.SZ:20251229 301469.SZ:20251226 002788.SZ:20251224 000863.SZ:20251223 002865.SZ:20251222 000863.SZ:20251222 603123.SH:20251219 600865.SH:20251219 002865.SZ:20251219
002361.SZ:20251219 603601.SH:20251218 603123.SH:20251218 600865.SH:20251218 603601.SH:20251217 600693.SH:20251217 300423.SZ:20251217 600693.SH:20251216 300423.SZ:20251216 603386.SH:20251215
600693.SH:20251215 600693.SH:20251212 603696.SH:20251210 603386.SH:20251210 603696.SH:20251209 002632.SZ:20251209 002702.SZ:20251208 000078.SZ:20251208 002702.SZ:20251204 002632.SZ:20251204
"""

_ST = {
    "pairs": [],
    "idx": 0,
    "chunk_id": 0,
    "m1_buf": [],
    "tk_buf": [],
    "done": False,
    "m1_ok": 0,
    "m1_rows": 0,
    "tk_ok": 0,
    "tk_rows": 0,
    "errs": [],
}


def _log(msg):
    print("[{0}][1Y_EXPORT_V2] {1}".format(datetime.now().strftime("%H:%M:%S"), msg))


def _save_prog():
    out = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "done": _ST["done"],
        "progress": "{0}/{1}".format(_ST["idx"], len(_ST["pairs"])),
        "chunks_written": _ST["chunk_id"],
        "m1_ok": _ST["m1_ok"],
        "m1_rows": _ST["m1_rows"],
        "tk_ok": _ST["tk_ok"],
        "tk_rows": _ST["tk_rows"],
        "err_cnt": len(_ST["errs"]),
        "last_errs": _ST["errs"][-5:],
    }
    try:
        with open(os.path.join(BRIDGE_DIR, "export_1y_progress.json"), "wb") as f:
            f.write(json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8"))
    except Exception as e:
        _log("进度写盘异常: {0}".format(e))


def _flush_chunk():
    cid = _ST["chunk_id"]
    if _ST["m1_buf"]:
        fn1 = os.path.join(BRIDGE_DIR, "m1_chunk_{0:03d}.csv".format(cid))
        body1 = "code,trade_date,time,open,high,low,close,volume,amount\n" + "".join(_ST["m1_buf"])
        with open(fn1, "wb") as f:
            f.write(body1.encode("utf-8"))
        _ST["m1_buf"] = []
    if _ST["tk_buf"]:
        fn2 = os.path.join(BRIDGE_DIR, "tk_chunk_{0:03d}.csv".format(cid))
        body2 = "code,trade_date,time,last,open,high,low,volume,amount,ask1,bid1,askv1,bidv1\n" + "".join(_ST["tk_buf"])
        with open(fn2, "wb") as f:
            f.write(body2.encode("utf-8"))
        _ST["tk_buf"] = []
    _ST["chunk_id"] = cid + 1


def _first_elem(v):
    if v is None:
        return 0.0
    if isinstance(v, (list, tuple)):
        return float(v[0]) if len(v) > 0 else 0.0
    try:
        if hasattr(v, "__len__") and (not isinstance(v, str)):
            return float(v[0]) if len(v) > 0 else 0.0
    except Exception:
        pass
    try:
        return float(v)
    except Exception:
        return 0.0


def init(ContextInfo):
    pairs = []
    for tok in _PACKED_PAIRS.split():
        if ":" in tok:
            c, d = tok.split(":", 1)
            pairs.append((c.strip(), d.strip()))
    _ST["pairs"] = pairs
    _ST["idx"] = 0
    _ST["chunk_id"] = 0
    _ST["m1_buf"] = []
    _ST["tk_buf"] = []
    _ST["done"] = False
    _ST["m1_ok"] = 0
    _ST["m1_rows"] = 0
    _ST["tk_ok"] = 0
    _ST["tk_rows"] = 0
    _ST["errs"] = []
    _log("启动批量导出 v2: 内置 {0} 条任务, 纯 wb 分块写盘, 零交易权限".format(len(pairs)))
    _save_prog()
    ContextInfo.run_time("on_timer", "1nSecond", datetime.now().strftime("%Y-%m-%d 00:00:00"))


def on_timer(ContextInfo):
    if _ST["done"]:
        return
    total = len(_ST["pairs"])
    if _ST["idx"] >= total:
        if _ST["m1_buf"] or _ST["tk_buf"]:
            _flush_chunk()
        _ST["done"] = True
        _save_prog()
        _log("全部 {0} 条导出完成! 1m命中={1}({2}行) | tick命中={3}({4}行)".format(
            total, _ST["m1_ok"], _ST["m1_rows"], _ST["tk_ok"], _ST["tk_rows"]))
        return

    dl_fn = getattr(ContextInfo, "download_history_data", None) or globals().get("download_history_data")
    gm_fn = getattr(ContextInfo, "get_market_data_ex", None)
    if not callable(gm_fn):
        _ST["done"] = True
        _ST["errs"].append("no get_market_data_ex")
        _save_prog()
        return

    end_idx = min(total, _ST["idx"] + BATCH_SIZE)
    while _ST["idx"] < end_idx:
        code, d8 = _ST["pairs"][_ST["idx"]]
        _ST["idx"] += 1
        s_m1 = d8 + "092500"
        e_m1 = d8 + "150500"
        e_tk = d8 + "094005"

        try:
            if callable(dl_fn):
                dl_fn(code, "1m", d8, d8)
            res_m1 = gm_fn(["open", "high", "low", "close", "volume", "amount"], [code],
                           period="1m", start_time=s_m1, end_time=e_m1, count=-1,
                           dividend_type="none", fill_data=False)
            df1 = res_m1.get(code) if isinstance(res_m1, dict) else None
            if df1 is not None and hasattr(df1, "shape") and int(df1.shape[0]) > 0:
                _ST["m1_ok"] += 1
                _ST["m1_rows"] += int(df1.shape[0])
                for ts, row in df1.iterrows():
                    _ST["m1_buf"].append("{0},{1},{2},{3:.4f},{4:.4f},{5:.4f},{6:.4f},{7:.2f},{8:.2f}\n".format(
                        code, d8, str(ts),
                        float(row["open"]), float(row["high"]), float(row["low"]),
                        float(row["close"]), float(row["volume"]), float(row["amount"])))
        except Exception as e:
            _ST["errs"].append("1m {0} {1}: {2}".format(code, d8, e))

        try:
            if callable(dl_fn):
                dl_fn(code, "tick", d8, d8)
            res_tk = gm_fn([], [code], period="tick", start_time=s_m1, end_time=e_tk,
                           count=-1, dividend_type="none", fill_data=False)
            df2 = res_tk.get(code) if isinstance(res_tk, dict) else None
            if df2 is not None and hasattr(df2, "shape") and int(df2.shape[0]) > 0:
                _ST["tk_ok"] += 1
                _ST["tk_rows"] += int(df2.shape[0])
                cols = set(df2.columns) if hasattr(df2, "columns") else set()
                for ts, row in df2.iterrows():
                    lp = float(row["lastPrice"]) if "lastPrice" in cols else (float(row["close"]) if "close" in cols else 0.0)
                    op = float(row["open"]) if "open" in cols else 0.0
                    hi = float(row["high"]) if "high" in cols else 0.0
                    lo = float(row["low"]) if "low" in cols else 0.0
                    vo = float(row["volume"]) if "volume" in cols else 0.0
                    am = float(row["amount"]) if "amount" in cols else 0.0
                    a1 = _first_elem(row["askPrice"]) if "askPrice" in cols else 0.0
                    b1 = _first_elem(row["bidPrice"]) if "bidPrice" in cols else 0.0
                    av1 = _first_elem(row["askVol"]) if "askVol" in cols else 0.0
                    bv1 = _first_elem(row["bidVol"]) if "bidVol" in cols else 0.0
                    _ST["tk_buf"].append("{0},{1},{2},{3:.4f},{4:.4f},{5:.4f},{6:.4f},{7:.2f},{8:.2f},{9:.4f},{10:.4f},{11:.0f},{12:.0f}\n".format(
                        code, d8, str(ts), lp, op, hi, lo, vo, am, a1, b1, av1, bv1))
        except Exception as e:
            _ST["errs"].append("tick {0} {1}: {2}".format(code, d8, e))

    if (_ST["idx"] % FLUSH_EVERY == 0) or (_ST["idx"] >= total):
        _flush_chunk()
        _save_prog()
        _log("进度 {0}/{1} | 已写{2}块 | 1m命中={3} | tick命中={4}".format(
            _ST["idx"], total, _ST["chunk_id"], _ST["m1_ok"], _ST["tk_ok"]))


def handlebar(ContextInfo):
    pass
