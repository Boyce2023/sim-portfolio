#!/usr/bin/env python3
"""Weekly Incremental SEC EDGAR XBRL + 20-F/40-F Foreign Giant Sync.

Reads `xbrl_master_enriched_2009_2026.parquet` (never modifies it), fast-filters
SEC `submissions` for filings after `2026-11-09` plus missing 20-F/40-F foreign
giants, updates local `raw_sec_cache/companyfacts_gz/` atomically, extracts all
20+ PIT buy-side primitives (14+ base + 6 V3 extra accounting tags + TTM), and
writes `xbrl_incremental_post_20261109.parquet` + `xbrl_incremental_status.json`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import socket
import sys
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def _ensure_local_proxy() -> None:
    """Auto-detect local 127.0.0.1:1082 proxy when env vars are absent."""
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return
    try:
        with socket.create_connection(("127.0.0.1", 1082), timeout=0.5):
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                os.environ[k] = "http://127.0.0.1:1082"
            os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
    except OSError:
        pass


_ensure_local_proxy()

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
FUND_DIR = ROOT / "sim-portfolio/data/us_fundamentals_30y_permanent"
MASTER_PARQUET = FUND_DIR / "xbrl_master_enriched_2009_2026.parquet"
OUT_PARQUET = FUND_DIR / "xbrl_incremental_post_20261109.parquet"
STATUS_JSON = FUND_DIR / "xbrl_incremental_status.json"
CACHE_DIR = FUND_DIR / "raw_sec_cache"
GZ_DIR = CACHE_DIR / "companyfacts_gz"
IXBRL_DIR = CACHE_DIR / "ixbrl_xml"
SUB_CACHE_JSON = CACHE_DIR / "submissions_check_cache.json"
TICKERS_CACHE_JSON = CACHE_DIR / "company_tickers.json"
FX_CACHE_PARQUET = CACHE_DIR / "fx_daily_to_usd.parquet"
PORTFOLIO_STATE = ROOT / "sim-portfolio/portfolio_state.json"
V4_CORE_CSV = ROOT / "sim-portfolio/data/us_v4_live/live_buwen_v4_core_board_latest.csv"
CIK_MAP_FALLBACK = ROOT / "sim-portfolio/data/us_jump_tracker_cache/sec_cik_map.json"
DEXUSEU_PARQUET = ROOT / "sim-portfolio/data/us_price_db/macro/DEXUSEU.parquet"

TZ_BJ = timezone(timedelta(hours=8))
CUTOFF_FILED = "2026-11-09"
BACKFILL_MIN_END = "2009-01-01"
SEC_USER_AGENT = "OHIM Research buwen@ohim.com"
SEC_MIN_INTERVAL_S = 0.22   # P0 crawler standard: data.sec.gov >= 0.22s, concurrency <= 3

VALID_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A", "6-K"}
ANNUAL_FOREIGN_FORMS = {"20-F", "20-F/A", "40-F", "40-F/A"}

FOREIGN_20F_CORE = ["TSM", "ASML", "CP", "AEM", "B", "CLS", "NVO", "SAP", "IAG"]
FOREIGN_20F_EXTRA = ["ARM", "SE", "SPOT", "NU", "RACE", "VIK"]
RESEARCH_WATCH = [
    "NTRA", "IAG", "LLY", "NET", "LRCX", "RGLD", "MSFT", "TSM", "NVDA", "SPCX", "LNG", "AAPL",
    "DUOL", "VRT", "GEV", "AMZN", "HWM", "STX", "ISRG", "TXN",
    "ADBE", "CRM", "INTU", "ADSK", "FIX", "EME", "BE", "EQT", "KMI",
]

SUPPORTED_CURRENCIES = ("USD", "EUR", "TWD", "DKK", "CAD")
FX_TICKERS = {
    "EUR": ("EURUSD=X", "mul"),
    "TWD": ("TWD=X", "div"),
    "DKK": ("DKK=X", "div"),
    "CAD": ("CAD=X", "div"),
}
FX_BOUNDS = {
    "EUR": (0.70, 1.70),
    "TWD": (0.020, 0.050),
    "DKK": (0.080, 0.250),
    "CAD": (0.50, 1.25),
}

# ── US-GAAP Tag Dictionaries (aligned with w1_03, enrich_xbrl, 12_extract) ───
GAAP_REV = [
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
    "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense",
    "InterestAndDividendIncomeOperating", "TotalRevenuesAndOtherIncome",
    "HealthCareOrganizationRevenue", "RealEstateRevenueNet",
    "ElectricUtilityRevenue", "RegulatedAndUnregulatedOperatingRevenue",
]
GAAP_GP = ["GrossProfit"]
GAAP_COR = ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold", "CostOfServices"]
GAAP_OPINC_P = ["OperatingIncomeLoss"]
GAAP_OPINC_S = [
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
]
GAAP_NI = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
GAAP_RD = [
    "ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
    "ResearchAndDevelopmentExpenseSoftwareExcludingAcquiredInProcessCost",
    "ResearchDevelopmentAndEngineeringExpense", "DevelopmentExpense",
]
GAAP_SGA_MAIN = ["SellingGeneralAndAdministrativeExpense"]
GAAP_SGA_GA = ["GeneralAndAdministrativeExpense"]
GAAP_SGA_SM = ["SellingAndMarketingExpense", "MarketingAndAdvertisingExpense", "SellingExpense"]
GAAP_SBC = [
    "ShareBasedCompensation", "AllocatedShareBasedCompensationExpense",
    "ShareBasedCompensationArrangementByShareBasedPaymentAwardCompensationCost",
    "EmployeeServiceShareBasedCompensation",
    "ShareBasedCompensationArrangementsByShareBasedPaymentAwardOptionsGrantsInPeriod",
    "AdjustmentsToAdditionalPaidInCapitalSharebasedCompensationRequisiteServicePeriodRecognitionValue",
]
GAAP_OCF = ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
GAAP_CAPEX = ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]
GAAP_ASSETS = ["Assets"]
GAAP_CASH = [
    "CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",  # NTRA patch
]
GAAP_EQUITY = ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
GAAP_DEBT_LT = [
    "LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations",
    "ConvertibleDebtNoncurrent",  # NET/PANW/SNOW convertible debt patch
]
GAAP_DEBT_ST = [
    "ShortTermBorrowings", "LongTermDebtCurrent", "DebtCurrent",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
]
GAAP_DEF_CURR = ["ContractWithCustomerLiabilityCurrent", "DeferredRevenueCurrent", "DeferredRevenueAndCreditsCurrent"]
GAAP_DEF_NONCURR = ["ContractWithCustomerLiabilityNoncurrent", "DeferredRevenueNoncurrent"]
GAAP_DEF_TOTAL = ["ContractWithCustomerLiability", "DeferredRevenue"]
GAAP_INV = ["InventoryNet", "InventoryGross", "Inventories", "InventoryFinishedGoodsAndWorkInProcessNet"]
GAAP_BUYBACK = [
    "PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity",
    "PaymentsForRepurchaseOfCommonStockAndWarrants", "StockRepurchasedAndRetiredDuringPeriodValue",
    "PaymentsForRepurchaseOfInitialPublicOfferingShares", "StockRepurchasedDuringPeriodValue",
]
GAAP_DIV = [
    "PaymentsOfDividendsCommonStock", "PaymentsOfDividends",
    "PaymentsOfDividendsMinorityInterestAndCommonStock", "DividendsCommonStockCash",
    "DividendsCash", "Dividends", "PaymentsOfOrdinaryDividends",
]
GAAP_SHARES_DUR = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
GAAP_SHARES_INST = ["CommonStockSharesOutstanding"]

GAAP_DA_COMB = [
    "DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
    "DepreciationAmortizationAndAccretionNet", "OtherDepreciationAndAmortization",
]
GAAP_DEP_ONLY = ["Depreciation"]
GAAP_AMORT_ONLY = ["AmortizationOfIntangibleAssets", "FiniteLivedIntangibleAssetsAmortizationExpense"]
GAAP_GOODWILL = ["Goodwill"]
GAAP_INTANG_P = ["IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"]
GAAP_INTANG_I = ["IndefiniteLivedIntangibleAssetsExcludingGoodwill"]
GAAP_PPE_P = [
    "PropertyPlantAndEquipmentNet",
    "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
]
GAAP_PPE_G = ["PropertyPlantAndEquipmentGross"]
GAAP_PPE_A = ["AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipment"]
GAAP_INT_EXP = ["InterestExpense", "InterestExpenseDebt", "InterestAndDebtExpense", "InterestExpenseNonoperating"]
GAAP_AR = [
    "AccountsReceivableNetCurrent", "AccountsReceivableNet", "ReceivablesNetCurrent",
    "AccountsAndNotesReceivableNet", "AccountsAndOtherReceivablesNetCurrent",
]
GAAP_AP_PURE = ["AccountsPayableCurrent", "AccountsPayableTradeCurrent"]
GAAP_AP_BROAD = ["AccountsPayableAndAccruedLiabilitiesCurrent", "AccountsPayableAndOtherAccruedLiabilitiesCurrent"]
DEI_SHARES = ["EntityCommonStockSharesOutstanding"]

# ── IFRS Tag Dictionaries (`ifrs-full`) ───────────────────────────────────────
IFRS_REV = [
    "Revenue", "RevenueFromContractsWithCustomers", "RevenueFromSaleOfGoods",
    "RevenueFromRenderingOfServices",
]
IFRS_GP = ["GrossProfit"]
IFRS_COR = ["CostOfSales"]
IFRS_OPINC_P = ["ProfitLossFromOperatingActivities", "OperatingIncomeLoss"]
IFRS_OPINC_S = ["ProfitLossBeforeTax"]
IFRS_NI = ["ProfitLoss", "ProfitLossAttributableToOwnersOfParent"]
IFRS_RD = ["ResearchAndDevelopmentExpense"]
IFRS_SGA = ["SellingGeneralAndAdministrativeExpense", "AdministrativeExpense", "DistributionCosts"]
IFRS_SBC = ["AdjustmentsForSharebasedPayments", "ExpenseFromSharebasedPaymentTransactionsWithEmployees"]
IFRS_OCF = [
    "CashFlowsFromUsedInOperatingActivities",
    "CashFlowsFromUsedInOperatingActivitiesContinuingOperations",
]
IFRS_CAPEX = [
    "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
    "AdditionsOtherThanThroughBusinessCombinationsPropertyPlantAndEquipment",
    "AdditionsOtherThanThroughBusinessCombinationsPropertyPlantAndEquipmentIncludingRightofuseAssets",
    "PurchaseOfPropertyPlantAndEquipmentIntangibleAssetsOtherThanGoodwillInvestmentPropertyAndOtherNoncurrentAssets",
    "InvestmentsInPropertyPlantAndEquipmentAndIntangibleAssets",
]
IFRS_ASSETS = ["Assets"]
IFRS_CASH = ["CashAndCashEquivalents", "Cash"]
IFRS_EQUITY = ["EquityAttributableToOwnersOfParent", "Equity"]
IFRS_DEBT_LT = ["LongtermBorrowings", "NoncurrentLeaseLiabilities"]
IFRS_DEBT_ST = [
    "CurrentPortionOfLongtermBorrowings", "ShorttermBorrowings",
    "CurrentBorrowingsAndCurrentPortionOfNoncurrentBorrowings", "CurrentLeaseLiabilities",
]
IFRS_DEBT_TOT_FB = ["Borrowings"]
IFRS_DEF_CURR = ["CurrentContractLiabilities", "CurrentDeferredIncomeIncludingCurrentContractLiabilities"]
IFRS_DEF_NONCURR = ["NoncurrentContractLiabilities"]
IFRS_DEF_TOTAL = ["ContractLiabilities"]
IFRS_INV = ["Inventories", "InventoriesTotal"]
IFRS_BUYBACK = ["PaymentsToAcquireOrRedeemEntitysShares", "PurchaseOfTreasuryShares"]
IFRS_DIV = [
    "DividendsPaid", "DividendsPaidClassifiedAsFinancingActivities",
    "DividendsPaidToEquityHoldersOfParentClassifiedAsFinancingActivities", "DividendsPaidOrdinaryShares",
]
IFRS_SHARES_DUR = ["AdjustedWeightedAverageShares", "WeightedAverageShares"]
IFRS_SHARES_INST = ["NumberOfSharesOutstanding", "NumberOfSharesIssued"]
IFRS_DA_COMB = [
    "AdjustmentsForDepreciationAndAmortisationExpense",
    "AdjustmentsForDepreciationAndAmortisationExpenseAndImpairmentLossReversalOfImpairmentLossRecognisedInProfitOrLoss",
    "DepreciationAndAmortisationExpense",
]
IFRS_DEP_ONLY = [
    "DepreciationExpense", "AdjustmentsForDepreciationExpense",
    "DepreciationPropertyPlantAndEquipmentIncludingRightofuseAssets",
    "DepreciationPropertyPlantAndEquipment",
]
IFRS_AMORT_ONLY = [
    "AmortisationIntangibleAssetsOtherThanGoodwill",
    "AdjustmentsForAmortisationExpense",
    "AmortisationExpense",
]
IFRS_GOODWILL = ["Goodwill"]
IFRS_INTANG = ["IntangibleAssetsOtherThanGoodwill"]
IFRS_PPE = ["PropertyPlantAndEquipment", "PropertyPlantAndEquipmentIncludingRightofuseAssets"]
IFRS_INT_EXP = ["InterestExpense", "InterestExpenseOnBorrowings", "FinanceCosts"]
IFRS_AR = ["CurrentTradeReceivables", "TradeAndOtherCurrentReceivables", "TradeReceivables"]
IFRS_AP_PURE = ["TradeAndOtherCurrentPayablesToTradeSuppliers", "TradeAndOtherPayablesToTradeSuppliers"]
IFRS_AP_BROAD = ["TradeAndOtherCurrentPayables", "OtherPayables"]


class SecClient:
    """Guarded SEC EDGAR HTTP client (CircuitBreaker outside Retry, >=0.22s pacing, tuple timeout)."""

    def __init__(self, user_agent: str = SEC_USER_AGENT, min_interval: float = SEC_MIN_INTERVAL_S):
        scripts_root = str(Path(__file__).resolve().parents[1])
        if scripts_root not in sys.path:
            sys.path.insert(0, scripts_root)
        from crawler_http_client import CrawlerBlockedError, GuardedHttpSession
        self._blocked_exc = CrawlerBlockedError
        self._min_interval = max(0.22, float(min_interval))
        self._sess = GuardedHttpSession(
            domain="data.sec.gov",
            timeout=(6.0, 35.0),
            max_retries=2,
            pool_maxsize=3,
            default_headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
        )

    def close(self) -> None:
        self._sess.close()

    def get_bytes(self, url: str, timeout: int = 30) -> Optional[bytes]:
        eff_timeout = (6.0, float(timeout)) if isinstance(timeout, (int, float)) else timeout
        try:
            resp = self._sess.get(url, timeout=eff_timeout, min_delay=self._min_interval)
            if resp.status_code == 200:
                return resp.content
            return None
        except self._blocked_exc as e:
            print(f"[SEC_GUARD_BLOCK] {e}", flush=True)
            return None
        except Exception:
            return None

    def get_json(self, url: str, timeout: int = 30) -> Optional[dict]:
        raw = self.get_bytes(url, timeout=timeout)
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8", errors="ignore"))
        except Exception:
            return None


def _atomic_write_bytes(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(obj: Any, path: Path) -> None:
    raw = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(raw, path)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".parquet.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def load_fx_rates(force_refresh: bool = False) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load daily FX->USD multiplier series (EUR, TWD, DKK, CAD) with backward PIT lookup."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stale = True
    if FX_CACHE_PARQUET.exists() and not force_refresh:
        age_h = (time.time() - FX_CACHE_PARQUET.stat().st_mtime) / 3600.0
        if age_h < 24.0:
            stale = False

    if stale:
        import yfinance as yf  # FX rates only (never A-shares per D12)
        tickers = [v[0] for v in FX_TICKERS.values()]
        dl = yf.download(tickers, start="2008-01-01", progress=False, auto_adjust=False, threads=3)
        close = dl["Close"] if isinstance(dl.columns, pd.MultiIndex) else dl[["Close"]]
        out = pd.DataFrame(index=pd.to_datetime(close.index).tz_localize(None))
        for cur, (yf_tk, mode) in FX_TICKERS.items():
            s = pd.to_numeric(close[yf_tk], errors="coerce").dropna()
            mul = s if mode == "mul" else (1.0 / s.replace(0, np.nan))
            lo, hi = FX_BOUNDS[cur]
            mul = mul[(mul >= lo) & (mul <= hi)]
            out[cur] = mul.reindex(out.index).ffill()
        # Backfill EUR with local FRED DEXUSEU if earlier dates needed
        try:
            if DEXUSEU_PARQUET.exists():
                deu = pd.read_parquet(DEXUSEU_PARQUET).reset_index()
                dc = [c for c in deu.columns if "date" in c.lower() or c == "index"][0]
                vc = [c for c in deu.columns if c != dc][0]
                deu[dc] = pd.to_datetime(deu[dc]).dt.tz_localize(None)
                s_deu = pd.to_numeric(deu.set_index(dc)[vc], errors="coerce").dropna()
                out["EUR"] = out["EUR"].combine_first(s_deu.reindex(out.index).ffill())
        except Exception:
            pass
        out = out.sort_index().ffill().bfill()
        out.index.name = "date"
        out = out.reset_index()
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        _atomic_write_parquet(out, FX_CACHE_PARQUET)

    fx_df = pd.read_parquet(FX_CACHE_PARQUET)
    fx_df = fx_df.sort_values("date").drop_duplicates("date", keep="last")
    d_ords = np.array([datetime.strptime(d[:10], "%Y-%m-%d").toordinal() for d in fx_df["date"]], dtype=np.int64)
    res: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for cur in FX_TICKERS:
        if cur in fx_df.columns:
            s = fx_df[cur].to_numpy(dtype=float)
            ok = np.isfinite(s) & (s > 0)
            res[cur] = (d_ords[ok], s[ok])
    return res


def lookup_fx_to_usd(fx_map: Dict[str, Tuple[np.ndarray, np.ndarray]], currency: str, end_ord: int) -> float:
    if currency == "USD":
        return 1.0
    pair = fx_map.get(currency)
    if not pair or len(pair[0]) == 0:
        return np.nan
    ords, vals = pair
    idx = int(np.searchsorted(ords, end_ord, side="right")) - 1
    if idx < 0:
        idx = 0
    return float(vals[idx])


def load_sec_ticker_map(client: SecClient) -> Dict[str, int]:
    """Load official SEC company_tickers.json mapping normalized ticker -> CIK."""
    use_cache = TICKERS_CACHE_JSON.exists() and (time.time() - TICKERS_CACHE_JSON.stat().st_mtime) < 86400.0
    if use_cache:
        raw = json.loads(TICKERS_CACHE_JSON.read_text(encoding="utf-8"))
    else:
        raw = client.get_json("https://www.sec.gov/files/company_tickers.json", timeout=30)
        if raw:
            _atomic_write_json(raw, TICKERS_CACHE_JSON)
        elif TICKERS_CACHE_JSON.exists():
            raw = json.loads(TICKERS_CACHE_JSON.read_text(encoding="utf-8"))
        else:
            raw = {}
    out: Dict[str, int] = {}
    for item in (raw.values() if isinstance(raw, dict) else []):
        tk = str(item.get("ticker", "")).upper().strip()
        if tk and item.get("cik_str"):
            out[tk] = int(item["cik_str"])
            if "-" in tk:
                out[tk.replace("-", ".")] = int(item["cik_str"])
    if CIK_MAP_FALLBACK.exists():
        fb = json.loads(CIK_MAP_FALLBACK.read_text(encoding="utf-8"))
        for tk, cik in fb.items():
            utk = str(tk).upper().strip()
            if utk not in out and cik:
                out[utk] = int(cik)
    return out


def build_candidate_pool(
    sec_tmap: Dict[str, int],
    scope: str = "priority",
    min_mcap_b: float = 9.0,
) -> Tuple[List[Dict[str, Any]], set]:
    """Build deduplicated target pool of (ticker, cik, in_master, reason) from master + holdings + 20-F."""
    cols = ["ticker", "cik", "name", "end", "filed", "form", "mcap_usd_b", "sector", "industry", "sector_type"]
    xb = pd.read_parquet(MASTER_PARQUET, columns=cols)
    xb["end"] = xb["end"].astype(str).str.slice(0, 10)
    xb["filed"] = xb["filed"].astype(str).str.slice(0, 10)
    latest = xb.sort_values(["ticker", "end", "filed"]).drop_duplicates("ticker", keep="last")
    master_tickers = set(latest["ticker"].astype(str).unique())
    master_max_end_map = xb.groupby("ticker")["end"].max().to_dict()
    master_max_filed_map = xb.groupby("ticker")["filed"].max().to_dict()

    holdings: set = set()
    if PORTFOLIO_STATE.exists():
        ps = json.loads(PORTFOLIO_STATE.read_text(encoding="utf-8"))
        for pos in ps.get("accounts", {}).get("us", {}).get("positions", []):
            if pos.get("shares", 0) != 0 and pos.get("ticker"):
                holdings.add(str(pos["ticker"]).upper().strip())

    v4_live_tks: set = set()
    if scope == "priority" and min_mcap_b <= 10.0 and V4_CORE_CSV.exists():
        try:
            v4_df = pd.read_csv(V4_CORE_CSV, usecols=["ticker"])
            v4_live_tks = {str(t).upper().strip() for t in v4_df["ticker"].dropna()}
        except Exception:
            v4_live_tks = set()

    priority_set = set(FOREIGN_20F_CORE) | set(FOREIGN_20F_EXTRA) | set(RESEARCH_WATCH) | holdings | v4_live_tks
    if scope == "all":
        sel = latest.copy()
    elif scope == "core":
        sel = latest[latest["ticker"].isin(priority_set)].copy()
    else:
        sel = latest[(latest["mcap_usd_b"] >= min_mcap_b) | (latest["ticker"].isin(priority_set))].copy()

    master_by_tk = sel.set_index("ticker").to_dict("index")
    all_tks = sorted(set(master_by_tk.keys()) | priority_set)

    candidates: List[Dict[str, Any]] = []
    seen_cik: set = set()
    for tk in all_tks:
        m_info = master_by_tk.get(tk)
        cik = sec_tmap.get(tk) or sec_tmap.get(tk.replace("-", ".")) or (int(m_info["cik"]) if m_info and pd.notna(m_info.get("cik")) else None)
        if not cik:
            continue
        cik = int(cik)
        if cik in seen_cik and tk not in master_tickers and tk not in priority_set:
            continue
        seen_cik.add(cik)
        in_master = tk in master_tickers
        is_20f = tk in (set(FOREIGN_20F_CORE) | set(FOREIGN_20F_EXTRA))
        candidates.append({
            "ticker": tk,
            "cik": cik,
            "name": str(m_info.get("name")) if m_info and pd.notna(m_info.get("name")) else "",
            "in_master": in_master,
            "is_foreign_pool": is_20f,
            "master_max_filed": str(master_max_filed_map.get(tk) or (m_info["filed"] if m_info else "")) or None,
            "master_max_end": str(master_max_end_map.get(tk) or (m_info["end"] if m_info else "")) or None,
            "mcap_master_b": float(m_info["mcap_usd_b"]) if m_info and pd.notna(m_info.get("mcap_usd_b")) else None,
            "sector": str(m_info["sector"]) if m_info and pd.notna(m_info.get("sector")) else None,
            "industry": str(m_info["industry"]) if m_info and pd.notna(m_info.get("industry")) else None,
            "sector_type": str(m_info["sector_type"]) if m_info and pd.notna(m_info.get("sector_type")) else None,
        })
    return candidates, master_tickers


def _prefetch_sec_submissions_async(
    cik_keys: List[str],
    max_rate_rps: float = 6.5,
    batch_size: int = 24,
) -> Dict[str, Dict[str, Any]]:
    """Polite HTTP/2 SEC submissions batch prefetcher (`per_host=3`, `<=6.5 req/s` << SEC 10 req/s)."""
    if not cik_keys:
        return {}
    root_s = str(ROOT)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    from infra.async_http_client import fetch_many

    out: Dict[str, Dict[str, Any]] = {}
    hdrs = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
    for i in range(0, len(cik_keys), batch_size):
        chunk = cik_keys[i : i + batch_size]
        urls = [f"https://data.sec.gov/submissions/CIK{ck}.json" for ck in chunk]
        t_b = time.monotonic()
        res = fetch_many(
            urls, concurrency=3, per_host=3, timeout=25.0, retries=2, headers=hdrs,
        )
        for ck, r in zip(chunk, res):
            if r.get("ok") and r.get("text"):
                try:
                    data = json.loads(r["text"])
                    if isinstance(data, dict):
                        out[ck] = data
                except Exception:
                    pass
        min_s = len(chunk) / max(1.0, max_rate_rps)
        rem = min_s - (time.monotonic() - t_b)
        if rem > 0 and (i + batch_size) < len(cik_keys):
            time.sleep(rem)
    return out


def inspect_submissions_and_sync_cache(
    candidates: List[Dict[str, Any]],
    client: SecClient,
    cutoff_filed: str = CUTOFF_FILED,
    sub_ttl_hours: float = 12.0,
    force_submissions: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Query SEC submissions/{cik}.json, fast-skip stale tickers, update companyfacts_gz."""
    GZ_DIR.mkdir(parents=True, exist_ok=True)
    IXBRL_DIR.mkdir(parents=True, exist_ok=True)
    sub_cache: Dict[str, Any] = {}
    if SUB_CACHE_JSON.exists() and not force_submissions:
        try:
            sub_cache = json.loads(SUB_CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            sub_cache = {}

    now_ts = time.time()
    ttl_s = sub_ttl_hours * 3600.0
    sub_hits = 0
    sub_api_calls = 0
    cf_downloads = 0
    cf_cache_reused = 0
    skipped_no_new = 0
    failed_submissions: List[Dict[str, str]] = []
    failed_companyfacts: List[Dict[str, str]] = []
    tsm_ixbrl_fallback_used = False
    tsm_flag: Optional[str] = None
    tsm_detail: Dict[str, Any] = {}

    # Wave 4: polite HTTP/2 batch prefetch for uncached SEC submissions (<=6.5 req/s, per_host=3)
    uncached_ciks: List[str] = []
    seen_unc: set[str] = set()
    for c in candidates:
        ck = f"{c['cik']:010d}"
        cached = sub_cache.get(ck)
        use_cached = (
            not force_submissions
            and cached is not None
            and (now_ts - float(cached.get("checked_ts", 0))) < ttl_s
            and not c["is_foreign_pool"]
        )
        if not use_cached and ck not in seen_unc:
            seen_unc.add(ck)
            uncached_ciks.append(ck)
    prefetched_subs: Dict[str, Dict[str, Any]] = {}
    if len(uncached_ciks) >= 4:
        try:
            prefetched_subs = _prefetch_sec_submissions_async(uncached_ciks)
        except Exception:
            prefetched_subs = {}

    active_targets: List[Dict[str, Any]] = []
    for idx, c in enumerate(candidates):
        tk, cik = c["ticker"], c["cik"]
        cik_key = f"{cik:010d}"
        cached = sub_cache.get(cik_key)
        use_cached = (
            not force_submissions
            and cached is not None
            and (now_ts - float(cached.get("checked_ts", 0))) < ttl_s
            and not c["is_foreign_pool"]
        )
        if use_cached:
            sub_meta = cached
            sub_hits += 1
        else:
            sub = prefetched_subs.pop(cik_key, None) or client.get_json(f"https://data.sec.gov/submissions/CIK{cik_key}.json", timeout=25)
            sub_api_calls += 1
            if not sub:
                failed_submissions.append({"ticker": tk, "cik": cik_key})
                continue
            rec = sub.get("filings", {}).get("recent", {})
            forms = rec.get("form", [])
            fdates = rec.get("filingDate", [])
            rdates = rec.get("reportDate", [])
            ixs = rec.get("isXBRL", [])
            iixs = rec.get("isInlineXBRL", [])
            accs = rec.get("accessionNumber", [])
            fin_filings = []
            for f, fd, rd, ix, iix, acc in zip(forms, fdates, rdates, ixs, iixs, accs):
                if f not in VALID_FORMS:
                    continue
                if f == "6-K" and not (ix or iix):
                    continue
                fin_filings.append({
                    "form": f, "filed": fd, "end": rd,
                    "is_xbrl": int(bool(ix or iix)), "acc": acc,
                })
            max_fin_filed = max((x["filed"] for x in fin_filings), default="")
            max_fin_end = max((x["end"] for x in fin_filings if x.get("end")), default="")
            post_cutoff = [x for x in fin_filings if x["filed"] >= cutoff_filed]
            sub_meta = {
                "checked_ts": now_ts,
                "entity_name": sub.get("name", ""),
                "max_fin_filed": max_fin_filed,
                "max_fin_end": max_fin_end,
                "post_cutoff_count": len(post_cutoff),
                "post_cutoff_latest": post_cutoff[0] if post_cutoff else None,
                "latest_annual_foreign": next((x for x in fin_filings if x["form"] in ANNUAL_FOREIGN_FORMS), None),
                "xbrl_foreign_filings": [
                    x for x in fin_filings
                    if x.get("is_xbrl") and (x["form"] in ANNUAL_FOREIGN_FORMS or x["form"] == "6-K")
                ][:12],
                "xbrl_domestic_filings": [
                    x for x in fin_filings
                    if x.get("is_xbrl") and x["form"] in ("10-Q", "10-K")
                ][:6],
                "latest_fin": fin_filings[0] if fin_filings else None,
            }
            sub_cache[cik_key] = sub_meta

        if not c["name"] and sub_meta.get("entity_name"):
            c["name"] = sub_meta["entity_name"]

        max_fin_filed = str(sub_meta.get("max_fin_filed") or "")
        sub_latest_fin = sub_meta.get("latest_fin") or {}
        sub_latest_filed = str(sub_latest_fin.get("filed") or max_fin_filed or "")
        sub_latest_end = str(sub_meta.get("max_fin_end") or sub_latest_fin.get("end") or "")
        master_max_end = str(c.get("master_max_end") or "")
        master_max_filed = str(c.get("master_max_filed") or "")

        has_new = (sub_meta.get("post_cutoff_count", 0) > 0) or (max_fin_filed >= cutoff_filed)
        has_master_gap = bool(c["in_master"]) and (
            (bool(sub_latest_end) and bool(master_max_end) and sub_latest_end > master_max_end)
            or (bool(sub_latest_filed) and bool(master_max_filed) and sub_latest_filed > master_max_filed)
        )
        need_extract = has_new or has_master_gap or (not c["in_master"]) or c["is_foreign_pool"]
        if not need_extract:
            skipped_no_new += 1
            continue

        gz_path = GZ_DIR / f"CIK{cik_key}.json.gz"
        cf_max_filed, cf_max_end = ("", "")
        if gz_path.exists() and gz_path.stat().st_size >= 100:
            cf_max_filed, cf_max_end = _quick_companyfacts_max_filed_and_end(gz_path)
        need_cf_dl = (
            (not gz_path.exists())
            or (gz_path.stat().st_size < 100)
            or (bool(sub_latest_filed) and cf_max_filed < sub_latest_filed)
            or (bool(sub_latest_end) and cf_max_end < sub_latest_end)
        )
        if need_cf_dl:
            cf_raw = client.get_bytes(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_key}.json", timeout=45)
            if cf_raw and len(cf_raw) > 50:
                gz_bytes = gzip.compress(cf_raw, compresslevel=6)
                _atomic_write_bytes(gz_bytes, gz_path)
                cf_downloads += 1
                cf_max_filed, cf_max_end = _quick_companyfacts_max_filed_and_end(gz_path)
            else:
                failed_companyfacts.append({"ticker": tk, "cik": cik_key})
                if not gz_path.exists():
                    continue
        else:
            cf_cache_reused += 1

        # Foreign 20-F/6-K iXBRL fallback: recover filings whose end > SEC companyfacts max_end (e.g. TSM, NU, VIK)
        c["ixbrl_xml_path"] = None
        c["ixbrl_meta"] = None
        c["ixbrl_items"] = []
        if c["is_foreign_pool"]:
            f_cands = sub_meta.get("xbrl_foreign_filings") or (
                [sub_meta["latest_annual_foreign"]] if sub_meta.get("latest_annual_foreign") else []
            )
            newer_xbrl = [
                xf for xf in f_cands
                if xf and xf.get("is_xbrl") and xf.get("end") and xf["end"] > cf_max_end
            ]
            # If a foreign filer has 6-K filings past companyfacts max_end, include its anchor 20-F/40-F
            # and prior-year 6-Ks (>=2025-01-01) so YTD + FY_{t-1} - YTD_{t-4} TTM has complete tags (e.g. VIK CapEx).
            if newer_xbrl:
                has_newer_6k = any(x.get("form") == "6-K" for x in newer_xbrl)
                seen_acc = {x.get("acc") for x in newer_xbrl}
                for xf in f_cands:
                    if not xf or not xf.get("is_xbrl") or xf.get("acc") in seen_acc:
                        continue
                    if (xf.get("form") in ANNUAL_FOREIGN_FORMS and xf.get("end") == cf_max_end) or (
                        has_newer_6k and xf.get("form") == "6-K" and xf.get("end", "") >= "2025-01-01"
                    ):
                        newer_xbrl.append(xf)
                        seen_acc.add(xf.get("acc"))
            # Sort oldest->newest by end, filed so earlier filings merge cleanly
            newer_xbrl.sort(key=lambda x: (x.get("end", ""), x.get("filed", "")))
            for xf in newer_xbrl:
                xml_gz = _fetch_ixbrl_instance_xml(cik, xf["acc"], client)
                if xml_gz is not None:
                    c["ixbrl_items"].append((str(xml_gz), xf))
            if tk == "TSM":
                lat_ann = sub_meta.get("latest_annual_foreign")
                if lat_ann and lat_ann.get("end", "") > cf_max_end:
                    tsm_flag = "TSM_needs_ixbrl_or_xlsx_fallback"
                    tsm_ixbrl_fallback_used = any(
                        m.get("acc") == lat_ann.get("acc") for _, m in c["ixbrl_items"]
                    )
                    print(
                        f"[WARNING] {tsm_flag}: SEC companyfacts for TSM max_end={cf_max_end} "
                        f"lags submission {lat_ann['form']} end={lat_ann['end']} filed={lat_ann['filed']}"
                    )
                    if c["ixbrl_items"]:
                        c["ixbrl_xml_path"], c["ixbrl_meta"] = c["ixbrl_items"][-1]
                    tsm_detail = {
                        "flag": tsm_flag,
                        "companyfacts_max_end": cf_max_end,
                        "latest_20f_submission": lat_ann,
                        "ixbrl_fallback_recovered": tsm_ixbrl_fallback_used,
                    }
        else:
            # Domestic 10-Q/10-K iXBRL fallback when SEC companyfacts API lags recent filings (e.g. C, NEE, ROST, PLD, DUK)
            dom_cands = sub_meta.get("xbrl_domestic_filings") or (
                [sub_latest_fin] if sub_latest_fin and sub_latest_fin.get("is_xbrl") else []
            )
            newer_dom = [
                xf for xf in dom_cands
                if xf and xf.get("is_xbrl") and xf.get("acc") and xf.get("end")
                and (xf["end"] > cf_max_end or (bool(xf.get("filed")) and xf["filed"] > cf_max_filed))
            ]
            newer_dom.sort(key=lambda x: (x.get("end", ""), x.get("filed", "")))
            for xf in newer_dom[:4]:
                xml_gz = _fetch_ixbrl_instance_xml(cik, xf["acc"], client)
                if xml_gz is not None:
                    c["ixbrl_items"].append((str(xml_gz), xf))

        c["sub_max_fin_filed"] = max_fin_filed
        c["sub_max_fin_end"] = sub_latest_end
        c["sub_post_cutoff_count"] = max(
            int(sub_meta.get("post_cutoff_count", 0)),
            1 if max_fin_filed >= cutoff_filed else 0,
        )
        active_targets.append(c)

        if (idx + 1) % 100 == 0:
            _atomic_write_json(sub_cache, SUB_CACHE_JSON)
            print(
                f"  [Submissions {idx+1}/{len(candidates)}] api={sub_api_calls} "
                f"cache={sub_hits} cf_dl={cf_downloads} active={len(active_targets)}"
            )

    _atomic_write_json(sub_cache, SUB_CACHE_JSON)
    summary = {
        "candidates_scanned": len(candidates),
        "submissions_api_calls": sub_api_calls,
        "submissions_cache_hits": sub_hits,
        "skipped_no_new_filing": skipped_no_new,
        "failed_submissions_count": len(failed_submissions),
        "failed_submissions": failed_submissions,
        "failed_companyfacts_count": len(failed_companyfacts),
        "failed_companyfacts": failed_companyfacts,
        "companyfacts_downloaded": cf_downloads,
        "companyfacts_cache_reused": cf_cache_reused,
        "active_targets_for_extraction": len(active_targets),
        "tsm_status": tsm_detail if tsm_detail else {"flag": "OK_or_not_in_pool"},
    }
    return active_targets, summary


def _quick_companyfacts_max_filed_and_end(gz_path: Path) -> Tuple[str, str]:
    """Return internal (max_filed, max_end) from cached companyfacts_gz (ignoring TZ/mtime and future maturity/typo end dates)."""
    try:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
            facts = json.load(f).get("facts", {})
        today_str = datetime.now(TZ_BJ).strftime("%Y-%m-%d")
        max_f, max_e = "", ""
        max_f_any, max_e_any = "", ""
        for tax in ("ifrs-full", "us-gaap"):
            for node in facts.get(tax, {}).values():
                for arr in node.get("units", {}).values():
                    for it in arr:
                        fd = str(it.get("filed") or "")[:10]
                        ed = str(it.get("end") or "")[:10]
                        valid_fd = len(fd) == 10 and fd <= today_str
                        valid_ed = len(ed) == 10 and ed <= today_str and (not valid_fd or ed <= fd)
                        if valid_fd and fd > max_f_any:
                            max_f_any = fd
                        if valid_ed and ed > max_e_any:
                            max_e_any = ed
                        if it.get("form") in VALID_FORMS:
                            if valid_fd and fd > max_f:
                                max_f = fd
                            if valid_ed and ed > max_e:
                                max_e = ed
        return (max_f or max_f_any, max_e or max_e_any)
    except Exception:
        return "", ""


def _quick_companyfacts_max_end(gz_path: Path) -> str:
    return _quick_companyfacts_max_filed_and_end(gz_path)[1]


def _fetch_ixbrl_instance_xml(cik: int, acc: str, client: SecClient) -> Optional[Path]:
    acc_nd = acc.replace("-", "")
    out_gz = IXBRL_DIR / f"CIK{cik:010d}_{acc_nd}_htm.xml.gz"
    if out_gz.exists() and out_gz.stat().st_size > 1000:
        return out_gz
    idx_j = client.get_json(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nd}/index.json", timeout=25)
    if not idx_j:
        return None
    items = idx_j.get("directory", {}).get("item", [])
    xml_name = next((it["name"] for it in items if it["name"].endswith("_htm.xml")), None)
    if not xml_name:
        return None
    xml_bytes = client.get_bytes(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nd}/{xml_name}", timeout=45)
    if not xml_bytes or len(xml_bytes) < 1000:
        return None
    _atomic_write_bytes(gzip.compress(xml_bytes, compresslevel=6), out_gz)
    return out_gz


def merge_ixbrl_instance_into_facts(facts: Dict[str, Any], xml_gz_path: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Parse non-dimensional iXBRL *_htm.xml facts and merge into companyfacts schema."""
    with gzip.open(xml_gz_path, "rb") as f:
        root = ET.fromstring(f.read())
    units: Dict[str, str] = {}
    ctxs: Dict[str, Tuple[Optional[str], Optional[str], Optional[str]]] = {}
    for el in root:
        if el.tag.endswith("unit"):
            uid = el.attrib.get("id", "")
            meas = [c.text for c in el.iter() if c.tag.endswith("measure") and c.text]
            if len(meas) == 1 and meas[0].startswith("iso4217:"):
                units[uid] = meas[0].split(":", 1)[1].upper()
            elif len(meas) == 1 and meas[0].split(":")[-1].lower() == "shares":
                units[uid] = "shares"
        elif el.tag.endswith("context"):
            if any(c.tag.endswith("segment") for c in el.iter()):
                continue
            p = next((c for c in el if c.tag.endswith("period")), None)
            if p is None:
                continue
            sd = next((c.text for c in p if c.tag.endswith("startDate")), None)
            ed = next((c.text for c in p if c.tag.endswith("endDate")), None)
            inst = next((c.text for c in p if c.tag.endswith("instant")), None)
            ctxs[el.attrib.get("id", "")] = (sd, ed, inst)

    form_str = meta.get("form", "20-F")
    filed_str = meta.get("filed", "")
    acc_str = meta.get("acc", "")
    best_prec: Dict[Tuple[str, str, str, Optional[str], str], Tuple[float, Dict[str, Any]]] = {}
    for el in root:
        cid = el.attrib.get("contextRef")
        uid = el.attrib.get("unitRef")
        if cid not in ctxs or uid not in units or not el.text:
            continue
        txt = el.text.strip()
        try:
            val = float(txt)
        except ValueError:
            continue
        if not np.isfinite(val):
            continue
        ns_part, lname = (el.tag[1:].split("}", 1) if el.tag.startswith("{") else ("", el.tag))
        if "ifrs" in ns_part.lower() or lname == "InvestmentsInPropertyPlantAndEquipmentAndIntangibleAssets":
            tax = "ifrs-full"
        elif "us-gaap" in ns_part.lower():
            tax = "us-gaap"
        elif "dei" in ns_part.lower():
            tax = "dei"
        else:
            continue
        sd, ed, inst = ctxs[cid]
        unit_name = units[uid]
        rec = {"val": val, "accn": acc_str, "form": form_str, "filed": filed_str}
        if inst:
            sd_key, ed_key = None, inst[:10]
            rec["end"] = ed_key
        elif sd and ed:
            sd_key, ed_key = sd[:10], ed[:10]
            rec["start"] = sd_key
            rec["end"] = ed_key
        else:
            continue
        dec_raw = (el.attrib.get("decimals") or "").strip().upper()
        prec = 1e9 if dec_raw == "INF" else (float(dec_raw) if dec_raw.lstrip("+-").isdigit() else -1e6)
        pkey = (tax, lname, unit_name, sd_key, ed_key)
        if pkey not in best_prec or prec > best_prec[pkey][0]:
            best_prec[pkey] = (prec, rec)
    for (tax, lname, unit_name, _, _), (_, rec) in best_prec.items():
        facts.setdefault(tax, {}).setdefault(lname, {}).setdefault("units", {}).setdefault(unit_name, []).append(rec)
    return facts


def _parse_dt_ord(s: Optional[str]) -> Optional[int]:
    if not s or len(s) < 10:
        return None
    try:
        return datetime(int(s[0:4]), int(s[5:7]), int(s[8:10])).toordinal()
    except Exception:
        return None


def _get_dur_type(dur_days: int) -> Optional[int]:
    if 65 <= dur_days <= 122:
        return 1
    if 155 <= dur_days <= 210:
        return 2
    if 245 <= dur_days <= 305:
        return 3
    if 335 <= dur_days <= 395:
        return 4
    return None


def _detect_primary_currency(facts: Dict[str, Any]) -> str:
    """Detect canonical monetary reporting currency across us-gaap/ifrs-full."""
    counts: Dict[str, int] = {c: 0 for c in SUPPORTED_CURRENCIES}
    probe_tags = [
        ("us-gaap", "Revenues"),
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "Assets"),
        ("ifrs-full", "Revenue"),
        ("ifrs-full", "RevenueFromContractsWithCustomers"),
        ("ifrs-full", "Assets"),
    ]
    for tax, tag in probe_tags:
        units = facts.get(tax, {}).get(tag, {}).get("units", {})
        for cur in SUPPORTED_CURRENCIES:
            arr = units.get(cur, [])
            counts[cur] += sum(
                1 for it in arr
                if it.get("form") in VALID_FORMS and it.get("filed", "") >= "2018-01-01"
            )
    best_cur, best_n = "USD", -1
    for cur in SUPPORTED_CURRENCIES:
        if counts[cur] > best_n:
            best_cur, best_n = cur, counts[cur]
    if best_n <= 0:
        # Fallback check over all tags
        for tax in ("us-gaap", "ifrs-full"):
            for node in facts.get(tax, {}).values():
                for cur in SUPPORTED_CURRENCIES:
                    if cur in node.get("units", {}):
                        counts[cur] += len(node["units"][cur])
        for cur in SUPPORTED_CURRENCIES:
            if counts[cur] > best_n:
                best_cur, best_n = cur, counts[cur]
    return best_cur


def _extract_flow_multi(
    facts: Dict[str, Any],
    tax_tag_pairs: List[Tuple[str, List[str]]],
    currency: str,
    take_abs: bool = False,
) -> Dict[Tuple[int, int], Tuple[float, int, str, str]]:
    """Return {(end_ord, dur_type): (val, filed_ord, filed_str, form_str)} strictly PIT."""
    best: Dict[Tuple[int, int], Tuple[Tuple[int, int, int, int], Tuple[float, int, str, str]]] = {}
    for tax_idx, (tax, tag_list) in enumerate(tax_tag_pairs):
        domain = facts.get(tax, {})
        if not domain:
            continue
        for prio, tag in enumerate(tag_list):
            node = domain.get(tag)
            if not node:
                continue
            for it in node.get("units", {}).get(currency, []):
                form = it.get("form", "")
                if form not in VALID_FORMS:
                    continue
                val = it.get("val")
                if val is None:
                    continue
                d_s = _parse_dt_ord(it.get("start"))
                d_e = _parse_dt_ord(it.get("end"))
                f_str = it.get("filed", "")
                d_f = _parse_dt_ord(f_str)
                if d_s is None or d_e is None or d_f is None:
                    continue
                max_lag = 155 if form in ANNUAL_FOREIGN_FORMS else 130
                lag = d_f - d_e
                if not (0 < lag <= max_lag):
                    continue
                dtype = _get_dur_type(d_e - d_s)
                if dtype is None:
                    continue
                is_amend = 1 if "/A" in form else 0
                ckey = (d_f, is_amend, tax_idx, prio)
                fval = abs(float(val)) if take_abs else float(val)
                key = (d_e, dtype)
                if key not in best or ckey < best[key][0]:
                    best[key] = (ckey, (fval, d_f, f_str[:10], form))
    return {k: v[1] for k, v in best.items()}


def _extract_instant_multi(
    facts: Dict[str, Any],
    tax_tag_pairs: List[Tuple[str, List[str]]],
    unit: str,
) -> Dict[int, Tuple[float, int, str, str]]:
    """Return {end_ord: (val, filed_ord, filed_str, form_str)} strictly PIT."""
    best: Dict[int, Tuple[Tuple[int, int, int, int], Tuple[float, int, str, str]]] = {}
    for tax_idx, (tax, tag_list) in enumerate(tax_tag_pairs):
        domain = facts.get(tax, {})
        if not domain:
            continue
        for prio, tag in enumerate(tag_list):
            node = domain.get(tag)
            if not node:
                continue
            for it in node.get("units", {}).get(unit, []):
                form = it.get("form", "")
                if form not in VALID_FORMS:
                    continue
                val = it.get("val")
                if val is None:
                    continue
                d_e = _parse_dt_ord(it.get("end"))
                f_str = it.get("filed", "")
                d_f = _parse_dt_ord(f_str)
                if d_e is None or d_f is None:
                    continue
                max_lag = 155 if form in ANNUAL_FOREIGN_FORMS else 130
                lag = d_f - d_e
                if not (0 < lag <= max_lag):
                    continue
                is_amend = 1 if "/A" in form else 0
                ckey = (d_f, is_amend, tax_idx, prio)
                if d_e not in best or ckey < best[d_e][0]:
                    best[d_e] = (ckey, (float(val), d_f, f_str[:10], form))
    return {k: v[1] for k, v in best.items()}


def _extract_shares_series(facts: Dict[str, Any]) -> Tuple[Dict[Tuple[int, int], Tuple[float, int]], Dict[int, Tuple[float, int]]]:
    dur_raw = _extract_flow_multi(
        facts,
        [("us-gaap", GAAP_SHARES_DUR), ("ifrs-full", IFRS_SHARES_DUR)],
        currency="shares",
        take_abs=True,
    )
    dur_map = {k: (v[0], v[1]) for k, v in dur_raw.items() if v[0] > 0}
    inst_raw = _extract_instant_multi(
        facts,
        [("us-gaap", GAAP_SHARES_INST), ("dei", DEI_SHARES), ("ifrs-full", IFRS_SHARES_INST)],
        unit="shares",
    )
    inst_map = {k: (v[0], v[1]) for k, v in inst_raw.items() if v[0] > 0}
    return dur_map, inst_map


def _resolve_1q_series(
    flow_raw: Dict[Tuple[int, int], Tuple[float, int, str, str]],
    allow_negative: bool = True,
) -> Dict[int, Tuple[float, int]]:
    """Resolve standalone quarterly flows {end_ord: (val_1q, filed_ord)} strictly PIT."""
    res: Dict[int, Tuple[float, int]] = {}
    for (e_ord, dt), (val, f_ord, _, _) in flow_raw.items():
        if dt == 1:
            res[e_ord] = (val, f_ord)

    def _clamp(v: float) -> float:
        return v if allow_negative else max(0.0, v)

    for (e2, dt), (v2, f2, _, _) in sorted(flow_raw.items()):
        if dt == 2 and e2 not in res:
            for q1_e, (v1, f1) in res.items():
                if 60 <= (e2 - q1_e) <= 130 and f1 <= f2:
                    res[e2] = (_clamp(v2 - v1), f2)
                    break

    ytd2 = {e: (v, f) for (e, dt), (v, f, _, _) in flow_raw.items() if dt == 2}
    for (e3, dt), (v3, f3, _, _) in sorted(flow_raw.items()):
        if dt == 3 and e3 not in res:
            found = False
            for e2, (v2, f2) in ytd2.items():
                if 60 <= (e3 - e2) <= 130 and f2 <= f3:
                    res[e3] = (_clamp(v3 - v2), f3)
                    found = True
                    break
            if not found:
                pqs = sorted(k for k, (_, fk) in res.items() if 55 <= (e3 - k) <= 220 and fk <= f3)
                if len(pqs) >= 2 and 60 <= (pqs[-1] - pqs[-2]) <= 130:
                    res[e3] = (_clamp(v3 - (res[pqs[-1]][0] + res[pqs[-2]][0])), f3)

    ytd3 = {e: (v, f) for (e, dt), (v, f, _, _) in flow_raw.items() if dt == 3}
    for (e4, dt), (v4, f4, _, _) in sorted(flow_raw.items()):
        if dt == 4 and e4 not in res:
            found = False
            for e3, (v3, f3) in ytd3.items():
                if 60 <= (e4 - e3) <= 130 and f3 <= f4:
                    res[e4] = (_clamp(v4 - v3), f4)
                    found = True
                    break
            if not found:
                pqs = sorted(k for k, (_, fk) in res.items() if 55 <= (e4 - k) <= 315 and fk <= f4)
                if len(pqs) >= 3:
                    sel = [pqs[-1]]
                    for cand in reversed(pqs[:-1]):
                        if 60 <= (sel[-1] - cand) <= 130:
                            sel.append(cand)
                            if len(sel) == 3:
                                break
                    if len(sel) == 3:
                        res[e4] = (_clamp(v4 - sum(res[k][0] for k in sel)), f4)
    return res


def _lookup_instant_pit(inst_map: Dict[int, Tuple[float, int, str, str]], row_end: int, row_filed: int) -> float:
    hit = inst_map.get(row_end)
    if hit is not None and hit[1] <= row_filed:
        return hit[0]
    best_d, best_v = 99, np.nan
    for e_ord, (val, f_ord, _, _) in inst_map.items():
        d = abs(e_ord - row_end)
        if d <= 4 and f_ord <= row_filed and d < best_d:
            best_d, best_v = d, val
    return best_v


def _lookup_1q_pit(res_1q: Dict[int, Tuple[float, int]], row_end: int, row_filed: int) -> float:
    hit = res_1q.get(row_end)
    if hit is not None and hit[1] <= row_filed:
        return hit[0]
    best_d, best_v = 99, np.nan
    for e_ord, (val, f_ord) in res_1q.items():
        d = abs(e_ord - row_end)
        if d <= 4 and f_ord <= row_filed and d < best_d:
            best_d, best_v = d, val
    return best_v


def _lookup_ttm_pit(
    flow_raw: Dict[Tuple[int, int], Tuple[float, int, str, str]],
    res_1q: Dict[int, Tuple[float, int]],
    row_end: int,
    row_filed: int,
    allow_negative: bool = True,
) -> Tuple[float, str]:
    end_cands = [row_end]
    for d in range(1, 5):
        end_cands.extend([row_end - d, row_end + d])

    # 1. Direct FY (dtype=4) on this end_ord
    for ec in end_cands:
        fy_hit = flow_raw.get((ec, 4))
        if fy_hit is not None and fy_hit[1] <= row_filed:
            return float(fy_hit[0]), "fy"

    # 2. Sum of 4 consecutive standalone quarters
    q_ends_pit = sorted(e for e, (_, f) in res_1q.items() if f <= row_filed and e <= row_end + 4)
    for ec in end_cands:
        if ec in res_1q and res_1q[ec][1] <= row_filed:
            chain = [ec]
            cur = ec
            for prev_e in reversed(q_ends_pit):
                if prev_e >= cur:
                    continue
                step = cur - prev_e
                if 60 <= step <= 130:
                    chain.append(prev_e)
                    cur = prev_e
                    if len(chain) == 4:
                        break
                elif step > 130:
                    break
            if len(chain) == 4 and 240 <= (chain[0] - chain[-1]) <= 315:
                return float(sum(res_1q[k][0] for k in chain)), "4q"

    # 3. YTD_t + FY_{t-1} - YTD_{t-4}
    for ec in end_cands:
        for dt in (2, 3):
            ytd_cur = flow_raw.get((ec, dt))
            if ytd_cur is None or ytd_cur[1] > row_filed:
                continue
            fy_cands = [
                (e_fy, v_fy, f_fy)
                for (e_fy, dtf), (v_fy, f_fy, _, _) in flow_raw.items()
                if dtf == 4 and 140 <= (ec - e_fy) <= 305 and f_fy <= row_filed
            ]
            pytd_cands = [
                (e_p, v_p, f_p)
                for (e_p, dtp), (v_p, f_p, _, _) in flow_raw.items()
                if dtp == dt and 335 <= (ec - e_p) <= 395 and f_p <= row_filed
            ]
            if fy_cands and pytd_cands:
                fy_cands.sort(key=lambda x: x[0], reverse=True)
                pytd_cands.sort(key=lambda x: abs((ec - x[0]) - 365))
                val = ytd_cur[0] + fy_cands[0][1] - pytd_cands[0][1]
                if allow_negative or val >= 0:
                    return float(val), "ytd_diff"

    # 4. Carry forward latest prior FY within 400d (annual-only 20-F/40-F & VRT annual R&D)
    prior_fys = [
        (e_fy, v_fy)
        for (e_fy, dtf), (v_fy, f_fy, _, _) in flow_raw.items()
        if dtf == 4 and 0 <= (row_end - e_fy) <= 400 and f_fy <= row_filed
    ]
    if prior_fys:
        prior_fys.sort(key=lambda x: x[0], reverse=True)
        return float(prior_fys[0][1]), "fy_carry"

    return np.nan, "none"


def _extract_one_company(args: Tuple[Dict[str, Any], Dict[str, Tuple[np.ndarray, np.ndarray]], str]) -> List[Dict[str, Any]]:
    meta, fx_map, cutoff_filed = args
    tk, cik = meta["ticker"], int(meta["cik"])
    gz_path = GZ_DIR / f"CIK{cik:010d}.json.gz"
    if not gz_path.exists():
        return []
    try:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
            cf = json.load(f)
        facts = cf.get("facts", {})
        if not meta.get("name") and cf.get("entityName"):
            meta["name"] = cf["entityName"]
    except Exception:
        return []

    ix_items = meta.get("ixbrl_items") or (
        [(meta["ixbrl_xml_path"], meta["ixbrl_meta"])]
        if meta.get("ixbrl_xml_path") and meta.get("ixbrl_meta")
        else []
    )
    for xml_p, xml_meta in ix_items:
        try:
            facts = merge_ixbrl_instance_into_facts(facts, Path(xml_p), xml_meta)
        except Exception:
            pass

    if not facts.get("us-gaap") and not facts.get("ifrs-full"):
        return []

    cur = _detect_primary_currency(facts)

    # ── Extract raw flows (us-gaap + ifrs-full) ──
    rev_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_REV), ("ifrs-full", IFRS_REV)], cur)
    gp_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_GP), ("ifrs-full", IFRS_GP)], cur)
    cor_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_COR), ("ifrs-full", IFRS_COR)], cur)
    for k, (rv, rf, rfs, rfm) in rev_raw.items():
        if k not in gp_raw and k in cor_raw:
            cv, cf_ord, _, _ = cor_raw[k]
            if cf_ord <= rf and cv < 2.0 * abs(rv):
                gp_raw[k] = (rv - cv, max(rf, cf_ord), rfs, rfm)

    op_p_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_OPINC_P), ("ifrs-full", IFRS_OPINC_P)], cur)
    op_s_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_OPINC_S), ("ifrs-full", IFRS_OPINC_S)], cur)
    op_raw: Dict[Tuple[int, int], Tuple[float, int, str, str]] = dict(op_p_raw)
    op_is_ebt_keys = set()
    for k, v in op_s_raw.items():
        if k not in op_raw:
            op_raw[k] = v
            op_is_ebt_keys.add(k)

    ni_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_NI), ("ifrs-full", IFRS_NI)], cur)
    rd_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_RD), ("ifrs-full", IFRS_RD)], cur, take_abs=True)

    sga_m_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_SGA_MAIN), ("ifrs-full", IFRS_SGA)], cur, take_abs=True)
    sga_ga_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_SGA_GA)], cur, take_abs=True)
    sga_sm_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_SGA_SM)], cur, take_abs=True)
    sga_raw = dict(sga_m_raw)
    for k, (gv, gf, gfs, gfm) in sga_ga_raw.items():
        if k not in sga_raw:
            sm = sga_sm_raw.get(k)
            val = gv + (sm[0] if sm and sm[1] <= gf else 0.0)
            sga_raw[k] = (val, gf, gfs, gfm)

    sbc_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_SBC), ("ifrs-full", IFRS_SBC)], cur, take_abs=True)
    ocf_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_OCF), ("ifrs-full", IFRS_OCF)], cur)
    capex_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_CAPEX), ("ifrs-full", IFRS_CAPEX)], cur, take_abs=True)
    bb_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_BUYBACK), ("ifrs-full", IFRS_BUYBACK)], cur, take_abs=True)
    div_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_DIV), ("ifrs-full", IFRS_DIV)], cur, take_abs=True)
    da_comb_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_DA_COMB), ("ifrs-full", IFRS_DA_COMB)], cur, take_abs=True)
    dep_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_DEP_ONLY), ("ifrs-full", IFRS_DEP_ONLY)], cur, take_abs=True)
    amort_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_AMORT_ONLY), ("ifrs-full", IFRS_AMORT_ONLY)], cur, take_abs=True)
    int_raw = _extract_flow_multi(facts, [("us-gaap", GAAP_INT_EXP), ("ifrs-full", IFRS_INT_EXP)], cur, take_abs=True)

    # Resolve 1Q series
    rev_1q = _resolve_1q_series(rev_raw, allow_negative=True)
    gp_1q = _resolve_1q_series(gp_raw, allow_negative=True)
    cor_1q = _resolve_1q_series(cor_raw, allow_negative=True)
    op_1q = _resolve_1q_series(op_raw, allow_negative=True)
    ni_1q = _resolve_1q_series(ni_raw, allow_negative=True)
    rd_1q = _resolve_1q_series(rd_raw, allow_negative=False)
    sga_1q = _resolve_1q_series(sga_raw, allow_negative=False)
    sbc_1q = _resolve_1q_series(sbc_raw, allow_negative=False)
    ocf_1q = _resolve_1q_series(ocf_raw, allow_negative=True)
    capex_1q = _resolve_1q_series(capex_raw, allow_negative=False)
    bb_1q = _resolve_1q_series(bb_raw, allow_negative=False)
    div_1q = _resolve_1q_series(div_raw, allow_negative=False)
    da_comb_1q = _resolve_1q_series(da_comb_raw, allow_negative=False)
    dep_1q = _resolve_1q_series(dep_raw, allow_negative=False)
    amort_1q = _resolve_1q_series(amort_raw, allow_negative=False)
    int_1q = _resolve_1q_series(int_raw, allow_negative=False)

    # ── Extract instants ──
    assets_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_ASSETS), ("ifrs-full", IFRS_ASSETS)], cur)
    cash_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_CASH), ("ifrs-full", IFRS_CASH)], cur)
    eq_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_EQUITY), ("ifrs-full", IFRS_EQUITY)], cur)
    dlt_gaap = _extract_instant_multi(facts, [("us-gaap", GAAP_DEBT_LT)], cur)
    dst_gaap = _extract_instant_multi(facts, [("us-gaap", GAAP_DEBT_ST)], cur)
    dlt_ifrs = _extract_instant_multi(facts, [("ifrs-full", IFRS_DEBT_LT)], cur)
    dst_ifrs = _extract_instant_multi(facts, [("ifrs-full", IFRS_DEBT_ST)], cur)
    dtot_ifrs = _extract_instant_multi(facts, [("ifrs-full", IFRS_DEBT_TOT_FB)], cur)

    def_c = _extract_instant_multi(facts, [("us-gaap", GAAP_DEF_CURR), ("ifrs-full", IFRS_DEF_CURR)], cur)
    def_nc = _extract_instant_multi(facts, [("us-gaap", GAAP_DEF_NONCURR), ("ifrs-full", IFRS_DEF_NONCURR)], cur)
    def_t = _extract_instant_multi(facts, [("us-gaap", GAAP_DEF_TOTAL), ("ifrs-full", IFRS_DEF_TOTAL)], cur)
    inv_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_INV), ("ifrs-full", IFRS_INV)], cur)
    gw_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_GOODWILL), ("ifrs-full", IFRS_GOODWILL)], cur)
    intg_p_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_INTANG_P), ("ifrs-full", IFRS_INTANG)], cur)
    intg_i_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_INTANG_I)], cur)
    ppe_p_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_PPE_P), ("ifrs-full", IFRS_PPE)], cur)
    ppe_g_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_PPE_G)], cur)
    ppe_a_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_PPE_A)], cur)
    ar_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_AR), ("ifrs-full", IFRS_AR)], cur)
    ap_pure_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_AP_PURE), ("ifrs-full", IFRS_AP_PURE)], cur)
    ap_broad_inst = _extract_instant_multi(facts, [("us-gaap", GAAP_AP_BROAD), ("ifrs-full", IFRS_AP_BROAD)], cur)
    dur_sh, inst_sh = _extract_shares_series(facts)

    # ── Candidate period ends ──
    cand_ends: Dict[int, Tuple[int, str, str]] = {}
    for src in (rev_raw, ni_raw, ocf_raw, op_raw):
        for (e_ord, dt), (_, f_ord, f_str, form) in src.items():
            if dt in (1, 2, 4):
                if e_ord not in cand_ends or f_ord < cand_ends[e_ord][0]:
                    cand_ends[e_ord] = (f_ord, f_str, form)
    for e_ord, (_, f_ord, f_str, form) in assets_inst.items():
        if e_ord not in cand_ends or f_ord < cand_ends[e_ord][0]:
            cand_ends[e_ord] = (f_ord, f_str, form)

    in_master = bool(meta["in_master"])
    master_max_end = str(meta.get("master_max_end") or "")
    master_max_filed = str(meta.get("master_max_filed") or "")
    sync_mode = "incremental_post_20261109" if in_master else "foreign_20f_backfill"

    rows: List[Dict[str, Any]] = []
    for e_ord in sorted(cand_ends):
        f_ord, f_str, form_str = cand_ends[e_ord]
        end_str = datetime.fromordinal(e_ord).strftime("%Y-%m-%d")
        if in_master:
            is_post_cutoff = f_str >= cutoff_filed
            is_master_gap = (
                (bool(master_max_end) and end_str > master_max_end)
                or (bool(master_max_filed) and f_str > master_max_filed)
            )
            if not (is_post_cutoff or is_master_gap):
                continue
        else:
            if end_str < BACKFILL_MIN_END:
                continue

        fx = lookup_fx_to_usd(fx_map, cur, e_ord)
        if not np.isfinite(fx) or fx <= 0:
            continue

        def _usd(v: float) -> float:
            return float(v * fx) if np.isfinite(v) else np.nan

        rev_q = _usd(_lookup_1q_pit(rev_1q, e_ord, f_ord))
        gp_q = _usd(_lookup_1q_pit(gp_1q, e_ord, f_ord))
        cor_q = _usd(_lookup_1q_pit(cor_1q, e_ord, f_ord))
        op_q = _usd(_lookup_1q_pit(op_1q, e_ord, f_ord))
        op_ebt = int(((e_ord, 1) in op_is_ebt_keys) or ((e_ord, 4) in op_is_ebt_keys and not np.isfinite(op_q)))
        ni_q = _usd(_lookup_1q_pit(ni_1q, e_ord, f_ord))
        rd_q = _usd(_lookup_1q_pit(rd_1q, e_ord, f_ord))
        sga_q = _usd(_lookup_1q_pit(sga_1q, e_ord, f_ord))
        sbc_q = _usd(_lookup_1q_pit(sbc_1q, e_ord, f_ord))
        ocf_q = _usd(_lookup_1q_pit(ocf_1q, e_ord, f_ord))
        cap_q = _usd(_lookup_1q_pit(capex_1q, e_ord, f_ord))
        fcf_q = (ocf_q - cap_q) if (np.isfinite(ocf_q) and np.isfinite(cap_q)) else np.nan
        bb_q = _usd(_lookup_1q_pit(bb_1q, e_ord, f_ord))
        div_q = _usd(_lookup_1q_pit(div_1q, e_ord, f_ord))

        # TTMs
        rev_ttm_v, rev_ttm_src = _lookup_ttm_pit(rev_raw, rev_1q, e_ord, f_ord, allow_negative=True)
        gp_ttm_v, _ = _lookup_ttm_pit(gp_raw, gp_1q, e_ord, f_ord, allow_negative=True)
        op_ttm_v, _ = _lookup_ttm_pit(op_raw, op_1q, e_ord, f_ord, allow_negative=True)
        ni_ttm_v, _ = _lookup_ttm_pit(ni_raw, ni_1q, e_ord, f_ord, allow_negative=True)
        rd_ttm_v, _ = _lookup_ttm_pit(rd_raw, rd_1q, e_ord, f_ord, allow_negative=False)
        sga_ttm_v, _ = _lookup_ttm_pit(sga_raw, sga_1q, e_ord, f_ord, allow_negative=False)
        sbc_ttm_v, _ = _lookup_ttm_pit(sbc_raw, sbc_1q, e_ord, f_ord, allow_negative=False)
        ocf_ttm_v, _ = _lookup_ttm_pit(ocf_raw, ocf_1q, e_ord, f_ord, allow_negative=True)
        cap_ttm_v, _ = _lookup_ttm_pit(capex_raw, capex_1q, e_ord, f_ord, allow_negative=False)
        bb_ttm_v, _ = _lookup_ttm_pit(bb_raw, bb_1q, e_ord, f_ord, allow_negative=False)
        div_ttm_v, _ = _lookup_ttm_pit(div_raw, div_1q, e_ord, f_ord, allow_negative=False)

        rev_ttm = _usd(rev_ttm_v)
        gp_ttm = _usd(gp_ttm_v)
        op_ttm = _usd(op_ttm_v)
        ni_ttm = _usd(ni_ttm_v)
        rd_ttm = _usd(rd_ttm_v)
        sga_ttm = _usd(sga_ttm_v)
        sbc_ttm = _usd(sbc_ttm_v)
        ocf_ttm = _usd(ocf_ttm_v)
        cap_ttm = _usd(cap_ttm_v)
        fcf_ttm = (ocf_ttm - cap_ttm) if (np.isfinite(ocf_ttm) and np.isfinite(cap_ttm)) else np.nan
        bb_ttm = _usd(bb_ttm_v)
        div_ttm = _usd(div_ttm_v)

        # Balance sheet instants
        assets = _usd(_lookup_instant_pit(assets_inst, e_ord, f_ord))
        cash = _usd(_lookup_instant_pit(cash_inst, e_ord, f_ord))
        equity = _usd(_lookup_instant_pit(eq_inst, e_ord, f_ord))

        dlt_g = _lookup_instant_pit(dlt_gaap, e_ord, f_ord)
        dst_g = _lookup_instant_pit(dst_gaap, e_ord, f_ord)
        dlt_i = _lookup_instant_pit(dlt_ifrs, e_ord, f_ord)
        dst_i = _lookup_instant_pit(dst_ifrs, e_ord, f_ord)
        debt_lt = _usd(dlt_g if np.isfinite(dlt_g) else dlt_i)
        debt_st = _usd(dst_g if np.isfinite(dst_g) else dst_i)
        if np.isfinite(debt_lt) or np.isfinite(debt_st):
            total_debt = (debt_lt if np.isfinite(debt_lt) else 0.0) + (debt_st if np.isfinite(debt_st) else 0.0)
        else:
            dtot_i = _lookup_instant_pit(dtot_ifrs, e_ord, f_ord)
            total_debt = _usd(dtot_i)

        # Deferred revenue (exact enrich_xbrl logic)
        dc_v = _lookup_instant_pit(def_c, e_ord, f_ord)
        dnc_v = _lookup_instant_pit(def_nc, e_ord, f_ord)
        dt_v = _lookup_instant_pit(def_t, e_ord, f_ord)
        if np.isfinite(dc_v):
            def_rev = _usd(dc_v + (dnc_v if np.isfinite(dnc_v) else 0.0))
        elif np.isfinite(dt_v):
            def_rev = _usd(dt_v)
        else:
            def_rev = np.nan

        inventory = _usd(_lookup_instant_pit(inv_inst, e_ord, f_ord))

        # Shares (no FX!)
        shares = np.nan
        if (e_ord, 1) in dur_sh and dur_sh[(e_ord, 1)][1] <= f_ord:
            shares = dur_sh[(e_ord, 1)][0]
        elif (e_ord, 4) in dur_sh and dur_sh[(e_ord, 4)][1] <= f_ord:
            shares = dur_sh[(e_ord, 4)][0]
        elif e_ord in inst_sh and inst_sh[e_ord][1] <= f_ord:
            shares = inst_sh[e_ord][0]

        # ── 6 V3 extra tags (exact alignment with 12_extract) ──
        da_val, da_src = _lookup_ttm_pit(da_comb_raw, da_comb_1q, e_ord, f_ord, allow_negative=False)
        if np.isfinite(da_val):
            da_src = f"comb_{da_src}"
        else:
            dep_v, dep_s = _lookup_ttm_pit(dep_raw, dep_1q, e_ord, f_ord, allow_negative=False)
            amo_v, amo_s = _lookup_ttm_pit(amort_raw, amort_1q, e_ord, f_ord, allow_negative=False)
            if np.isfinite(dep_v) and np.isfinite(amo_v):
                da_val, da_src = dep_v + amo_v, f"dep_plus_amort_{dep_s}"
            elif np.isfinite(dep_v):
                da_val, da_src = dep_v, f"dep_only_{dep_s}"
            elif np.isfinite(amo_v):
                da_val, da_src = amo_v, f"amort_only_{amo_s}"
        da_ttm = _usd(da_val)

        goodwill = _usd(_lookup_instant_pit(gw_inst, e_ord, f_ord))
        intg_v = _lookup_instant_pit(intg_p_inst, e_ord, f_ord)
        if not np.isfinite(intg_v):
            intg_v = _lookup_instant_pit(intg_i_inst, e_ord, f_ord)
        intangibles_net = _usd(intg_v)

        ppe_v = _lookup_instant_pit(ppe_p_inst, e_ord, f_ord)
        if not np.isfinite(ppe_v):
            pg = _lookup_instant_pit(ppe_g_inst, e_ord, f_ord)
            pa = _lookup_instant_pit(ppe_a_inst, e_ord, f_ord)
            if np.isfinite(pg) and np.isfinite(pa):
                ppe_v = max(0.0, pg - abs(pa))
        ppe_net = _usd(ppe_v)

        int_exp_v, _ = _lookup_ttm_pit(int_raw, int_1q, e_ord, f_ord, allow_negative=False)
        interest_exp_ttm = _usd(int_exp_v)
        ar_xbrl = _usd(_lookup_instant_pit(ar_inst, e_ord, f_ord))

        ap_v = _lookup_instant_pit(ap_pure_inst, e_ord, f_ord)
        ap_pure = bool(np.isfinite(ap_v))
        if not np.isfinite(ap_v):
            ap_v = _lookup_instant_pit(ap_broad_inst, e_ord, f_ord)
        ap = _usd(ap_v)

        # Require at least one core financial anchor
        if not any(np.isfinite(x) for x in (rev_q, rev_ttm, ni_q, ni_ttm, assets)):
            continue

        # Convenience ratios aligned with master
        gm_q = (gp_q / rev_q) if (np.isfinite(gp_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
        opm_q = (op_q / rev_q) if (np.isfinite(op_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
        nm_q = (ni_q / rev_q) if (np.isfinite(ni_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
        rd_ratio_q = (rd_q / rev_q) if (np.isfinite(rd_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
        sga_ratio_q = (sga_q / rev_q) if (np.isfinite(sga_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
        fcf_margin_ttm = (fcf_ttm / rev_ttm) if (np.isfinite(fcf_ttm) and np.isfinite(rev_ttm) and rev_ttm > 0) else np.nan

        neg_eq = int((not np.isfinite(equity)) or equity <= 0 or (np.isfinite(assets) and equity <= 0.05 * assets))
        min_ic = 0.05 * assets if (np.isfinite(assets) and assets > 0) else 1e5
        eq_b = equity if (np.isfinite(equity) and equity > 0) else 0.0
        ic_v = max(eq_b + (total_debt if np.isfinite(total_debt) else 0.0) - (cash if np.isfinite(cash) else 0.0), min_ic)
        roic_ttm = ((op_ttm * 0.79) / ic_v) if (np.isfinite(op_ttm) and ic_v > 0) else np.nan
        roe_ttm = (ni_ttm / equity) if (not neg_eq and np.isfinite(ni_ttm) and np.isfinite(equity) and equity > 0) else np.nan

        rows.append({
            "ticker": tk,
            "cik": cik,
            "name": meta.get("name", ""),
            "form": form_str,
            "end": end_str,
            "filed": f_str,
            "end_dt": pd.Timestamp(end_str),
            "filed_dt": pd.Timestamp(f_str),
            "sync_mode": sync_mode,
            "orig_currency": cur,
            "fx_to_usd": float(fx),
            "rev": rev_q,
            "gp": gp_q,
            "cor": cor_q,
            "opinc": op_q,
            "opinc_is_ebt": op_ebt,
            "ni": ni_q,
            "rd": rd_q,
            "sga": sga_q,
            "sbc": sbc_q,
            "ocf": ocf_q,
            "capex": cap_q,
            "fcf_q": fcf_q,
            "assets": assets,
            "total_debt": total_debt,
            "debt_lt": debt_lt,
            "debt_st": debt_st,
            "cash": cash,
            "equity": equity,
            "deferred_rev": def_rev,
            "inventory": inventory,
            "shares": shares,
            "buyback_q": bb_q,
            "div_q": div_q,
            "rev_ttm": rev_ttm,
            "gp_ttm": gp_ttm,
            "opinc_ttm": op_ttm,
            "ni_ttm": ni_ttm,
            "rd_ttm": rd_ttm,
            "sga_ttm": sga_ttm,
            "sbc_ttm": sbc_ttm,
            "ocf_ttm": ocf_ttm,
            "capex_ttm": cap_ttm,
            "fcf_ttm": fcf_ttm,
            "buyback_ttm": bb_ttm,
            "div_ttm": div_ttm,
            "rev_ttm_source": rev_ttm_src,
            "da_ttm": da_ttm,
            "da_source": da_src,
            "goodwill": goodwill,
            "intangibles_net": intangibles_net,
            "ppe_net": ppe_net,
            "interest_exp_ttm": interest_exp_ttm,
            "ar_xbrl": ar_xbrl,
            "ar": ar_xbrl,
            "ap": ap,
            "ap_is_pure": ap_pure,
            "gm_q": gm_q,
            "opm_q": opm_q,
            "nm_q": nm_q,
            "rd_ratio_q": rd_ratio_q,
            "sga_ratio_q": sga_ratio_q,
            "fcf_margin_ttm": fcf_margin_ttm,
            "neg_equity": neg_eq,
            "roe_ttm": roe_ttm,
            "invested_cap": ic_v,
            "roic_ttm": roic_ttm,
            "sector": meta.get("sector"),
            "industry": meta.get("industry"),
            "sector_type": meta.get("sector_type"),
        })
    return rows


def run_incremental_sync(
    scope: str = "priority",
    min_mcap_b: float = 9.0,
    sub_ttl_hours: float = 12.0,
    force_submissions: bool = False,
    workers: int = 8,
) -> Dict[str, Any]:
    t0 = time.time()
    client = SecClient()
    fx_map = load_fx_rates(force_refresh=force_submissions)
    sec_tmap = load_sec_ticker_map(client)
    candidates, master_tickers = build_candidate_pool(sec_tmap, scope=scope, min_mcap_b=min_mcap_b)
    active_targets, sub_summary = inspect_submissions_and_sync_cache(
        candidates, client, cutoff_filed=CUTOFF_FILED,
        sub_ttl_hours=sub_ttl_hours, force_submissions=force_submissions,
    )

    all_rows: List[Dict[str, Any]] = []
    if active_targets:
        root_s = str(ROOT)
        if root_s not in sys.path:
            sys.path.insert(0, root_s)
        from infra.parallel_compute_policy import get_parallel_policy, map_parallel_cpu
        pol = get_parallel_policy("cpu_sweep")
        n_w = min(workers, int(pol["process_workers"]), len(active_targets))
        tasks = [(m, fx_map, CUTOFF_FILED) for m in active_targets]
        for rows_part in map_parallel_cpu(_extract_one_company, tasks, max_workers=n_w):
            all_rows.extend(rows_part)

    # P1-11 (2026-12-14): Parse TSM & ASML quarterly 6-K HTML exhibits to close 11-month 20-F lag
    foreign_6k_summary: Dict[str, Any] = {}
    try:
        _ops_dir = str(Path(__file__).resolve().parent)
        if _ops_dir not in sys.path:
            sys.path.insert(0, _ops_dir)
        import foreign_6k_parser as f6k  # noqa: E402
        by_tk = {c["ticker"]: c for c in candidates}
        cache_6k = CACHE_DIR / "foreign_6k_html"
        fx_fn = lambda cur_s, ord_i: lookup_fx_to_usd(fx_map, cur_s, ord_i)
        if "ASML" in by_tk:
            asml_rows, asml_st = f6k.extract_asml_6k_rows(
                cik=by_tk["ASML"]["cik"], meta=by_tk["ASML"], client=client,
                fx_lookup=fx_fn, cache_dir=cache_6k,
            )
            all_rows.extend(asml_rows)
            foreign_6k_summary["ASML"] = asml_st
        if "TSM" in by_tk:
            fy_anchors: Dict[int, Dict[str, float]] = {}
            tsm_sh = np.nan
            for r in all_rows:
                if r.get("ticker") == "TSM" and str(r.get("end", "")).endswith("-12-31"):
                    fx_r = float(r.get("fx_to_usd") or 0)
                    if fx_r > 0:
                        yr = int(str(r["end"])[:4])
                        fy_anchors[yr] = {
                            k: (float(r[col]) / fx_r if pd.notna(r.get(col)) else np.nan)
                            for k, col in (
                                ("rev", "rev_ttm"), ("gp", "gp_ttm"), ("opinc", "opinc_ttm"),
                                ("ni", "ni_ttm"), ("rd", "rd_ttm"), ("sga", "sga_ttm"),
                                ("sbc", "sbc_ttm"), ("ocf", "ocf_ttm"), ("capex", "capex_ttm"),
                                ("div", "div_ttm"), ("da", "da_ttm"), ("interest_exp", "interest_exp_ttm"),
                            )
                        }
                        if pd.notna(r.get("shares")):
                            tsm_sh = float(r["shares"])
            tsm_rows, tsm_st = f6k.extract_tsm_6k_rows(
                cik=by_tk["TSM"]["cik"], meta=by_tk["TSM"], fy_anchors_twd=fy_anchors,
                fy_shares=tsm_sh, client=client, fx_lookup=fx_fn, cache_dir=cache_6k,
            )
            all_rows.extend(tsm_rows)
            foreign_6k_summary["TSM"] = tsm_st
    except Exception as _e6k:
        foreign_6k_summary["error"] = f"{type(_e6k).__name__}: {_e6k}"

    if all_rows:
        df_out = pd.DataFrame(all_rows)
        df_out = df_out.sort_values(["ticker", "end", "form", "filed"]).drop_duplicates(
            subset=["ticker", "end", "form"], keep="last"
        ).reset_index(drop=True)
        m_keys_df = pd.read_parquet(MASTER_PARQUET, columns=["ticker", "end", "form", "filed"])
        m_keys = set(zip(
            m_keys_df["ticker"].astype(str),
            m_keys_df["end"].astype(str).str.slice(0, 10),
            m_keys_df["form"].astype(str),
            m_keys_df["filed"].astype(str).str.slice(0, 10),
        ))
        keep_mask = [
            (str(t), str(e)[:10], str(fm), str(fd)[:10]) not in m_keys
            for t, e, fm, fd in zip(df_out["ticker"], df_out["end"], df_out["form"], df_out["filed"])
        ]
        df_out = df_out.loc[keep_mask].reset_index(drop=True)
    else:
        df_out = pd.DataFrame(columns=["ticker", "cik", "form", "end", "filed"])

    _atomic_write_parquet(df_out, OUT_PARQUET)

    # Verification & 20-F coverage summary
    inc_rows = df_out[df_out["sync_mode"] == "incremental_post_20261109"] if len(df_out) else df_out
    f20_rows = df_out[df_out["sync_mode"] == "foreign_20f_backfill"] if len(df_out) else df_out

    key_primitives = [
        "rev", "gp", "opinc", "ni", "rd", "sbc", "ocf", "capex", "fcf_q",
        "assets", "total_debt", "cash", "equity", "deferred_rev", "inventory",
        "shares", "buyback_q", "div_q", "rev_ttm", "opinc_ttm", "ni_ttm",
        "ocf_ttm", "capex_ttm", "fcf_ttm", "da_ttm", "goodwill",
        "intangibles_net", "ppe_net", "interest_exp_ttm", "ar_xbrl", "ap",
    ]
    non_null_pct = {
        c: round(float(df_out[c].notna().mean() * 100.0), 1)
        for c in key_primitives if c in df_out.columns and len(df_out) > 0
    }

    foreign_9_audit = {}
    master_sub = pd.read_parquet(MASTER_PARQUET, columns=["ticker", "end", "filed", "form"])
    master_sub = master_sub[master_sub["ticker"].isin(FOREIGN_20F_CORE)].sort_values(["ticker", "filed"])
    for tk in FOREIGN_20F_CORE:
        sub_inc = df_out[df_out["ticker"] == tk].sort_values("end")
        if len(sub_inc):
            lat = sub_inc.iloc[-1]
            foreign_9_audit[tk] = {
                "source": "incremental_parquet",
                "rows": int(len(sub_inc)),
                "currency": str(lat["orig_currency"]),
                "max_end": str(lat["end"]),
                "max_filed": str(lat["filed"]),
                "form": str(lat["form"]),
                "rev_ttm_usd_b": round(float(lat["rev_ttm"]) / 1e9, 2) if pd.notna(lat["rev_ttm"]) else None,
                "da_ttm_usd_b": round(float(lat["da_ttm"]) / 1e9, 2) if pd.notna(lat["da_ttm"]) else None,
            }
        else:
            m_tk = master_sub[master_sub["ticker"] == tk]
            if len(m_tk):
                lat = m_tk.iloc[-1]
                foreign_9_audit[tk] = {
                    "source": "already_in_master_no_post_cutoff_filing",
                    "rows_in_master": int(len(m_tk)),
                    "max_end": str(lat["end"]),
                    "max_filed": str(lat["filed"]),
                    "form": str(lat["form"]),
                }
            else:
                foreign_9_audit[tk] = {"source": "MISSING", "rows": 0}

    max_filed_all = str(df_out["filed"].max()) if len(df_out) else CUTOFF_FILED
    max_filed_inc = str(inc_rows["filed"].max()) if len(inc_rows) else CUTOFF_FILED
    f_sub_cnt = int(sub_summary.get("failed_submissions_count", 0) or 0)
    f_cf_cnt = int(sub_summary.get("failed_companyfacts_count", 0) or 0)
    status = {
        "updated_at": datetime.now(TZ_BJ).isoformat(timespec="seconds"),
        "ok": (f_sub_cnt == 0 and f_cf_cnt == 0),
        "elapsed_s": round(time.time() - t0, 1),
        "scope": scope,
        "cutoff_filed": CUTOFF_FILED,
        "master_parquet_untouched": str(MASTER_PARQUET),
        "incremental_parquet": str(OUT_PARQUET),
        "total_rows": int(len(df_out)),
        "unique_tickers": int(df_out["ticker"].nunique()) if len(df_out) else 0,
        "incremental_post_20261109_rows": int(len(inc_rows)),
        "incremental_post_20261109_tickers": int(inc_rows["ticker"].nunique()) if len(inc_rows) else 0,
        "foreign_20f_backfill_rows": int(len(f20_rows)),
        "foreign_20f_backfill_tickers": int(f20_rows["ticker"].nunique()) if len(f20_rows) else 0,
        "max_filed": max_filed_all,
        "max_filed_incremental": max_filed_inc,
        "max_end": str(df_out["end"].max()) if len(df_out) else None,
        "failed_submissions_count": f_sub_cnt,
        "failed_submissions": sub_summary.get("failed_submissions", []),
        "failed_companyfacts_count": f_cf_cnt,
        "failed_companyfacts": sub_summary.get("failed_companyfacts", []),
        "submissions_sync_summary": sub_summary,
        "tsm_warning": sub_summary.get("tsm_status", {}),
        "foreign_6k_summary": foreign_6k_summary,
        "foreign_9_core_audit": foreign_9_audit,
        "primitive_non_null_pct": non_null_pct,
        "sample_incremental_tickers": sorted(inc_rows["ticker"].unique().tolist())[:40] if len(inc_rows) else [],
    }
    _atomic_write_json(status, STATUS_JSON)
    return status


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("priority", "core", "all"), default="priority")
    ap.add_argument("--min-mcap", type=float, default=9.0)
    ap.add_argument("--sub-ttl-hours", type=float, default=12.0)
    ap.add_argument("--force-submissions", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    res = run_incremental_sync(
        scope=args.scope,
        min_mcap_b=args.min_mcap,
        sub_ttl_hours=args.sub_ttl_hours,
        force_submissions=args.force_submissions,
        workers=args.workers,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    sub_s = res.get("submissions_sync_summary") or {}
    sub_calls = int(sub_s.get("submissions_api_calls", 0) or 0)
    f_sub = int(res.get("failed_submissions_count", 0) or 0)
    f_cf = int(res.get("failed_companyfacts_count", 0) or 0)
    if (sub_calls > 0 and f_sub >= sub_calls) or f_sub >= 20 or f_cf >= 20:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
