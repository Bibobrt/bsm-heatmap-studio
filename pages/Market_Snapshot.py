import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime
import os
import re
import requests
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Market Snapshot", layout="wide")
add_header_links()

st.title("🌍 Market Snapshot")
st.markdown("Vue d'ensemble en temps réel des marchés mondiaux, indices, taux, devises et matières premières.")
reload_col, info_col = st.columns([1, 4])
with reload_col:
    if st.button("Recharger les données", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
with info_col:
    st.caption("Utilisez ce bouton pour vider le cache Streamlit et relancer tous les appels API.")
st.markdown("---")

add_sidebar_links()

# =========================================================
# WATCHLIST DEFINITION
# =========================================================
WATCHLIST = {
    "Indices Majeurs": {
        "^GSPC": "S&P 500",
        "^IXIC": "NASDAQ",
        "^DJI": "Dow Jones",
        "^FCHI": "CAC 40",
        "^STOXX50E": "Euro Stoxx 50",
        "^VIX": "VIX"
    },
    "Indices Mondiaux": {
        "^RUT": "Russell 2000",
        "^GDAXI": "DAX",
        "^FTSE": "FTSE 100",
        "^IBEX": "IBEX 35",
        "^N225": "Nikkei 225",
        "^HSI": "Hang Seng"
    },
    "Forex & Crypto": {
        "EURUSD=X": "EUR/USD",
        "EURGBP=X": "EUR/GBP",
        "USDJPY=X": "USD/JPY",
        "GBPUSD=X": "GBP/USD",
        "USDCHF=X": "USD/CHF",
        "DX-Y.NYB": "Dollar Index",
        "BTC-USD": "Bitcoin",
        "ETH-USD": "Ethereum"
    },
    "Commodities": {
        "BZ=F": "Brent Crude",
        "CL=F": "WTI Crude",
        "GC=F": "Gold",
        "SI=F": "Silver",
        "HG=F": "Copper",
        "NG=F": "Natural Gas"
    },
    "Tech & Mega Caps": {
        "AAPL": "Apple",
        "MSFT": "Microsoft",
        "NVDA": "Nvidia",
        "AMZN": "Amazon",
        "GOOGL": "Google",
        "META": "Meta",
        "TSLA": "Tesla",
        "TSM": "TSMC"
    },
    "Financials (US)": {
        "JPM": "JPMorgan Chase",
        "GS": "Goldman Sachs",
        "MS": "Morgan Stanley",
        "BAC": "Bank of America",
        "V": "Visa"
    },
    "Pharma & Healthcare": {
        "LLY": "Eli Lilly",
        "JNJ": "Johnson & Johnson",
        "UNH": "UnitedHealth",
        "NOVO-B.CO": "Novo Nordisk"
    },
    "Energy & Industrials": {
        "XOM": "Exxon Mobil",
        "CVX": "Chevron",
        "CAT": "Caterpillar",
        "GE": "General Electric"
    },
    "Retail & Consumer": {
        "WMT": "Walmart",
        "COST": "Costco",
        "PG": "Procter & Gamble",
        "KO": "Coca-Cola"
    },
    "European Key Players": {
        "ASML.AS": "ASML (Tech)",
        "MC.PA": "LVMH (Luxury)",
        "OR.PA": "L'Oréal (Consumer)",
        "RMS.PA": "Hermès (Luxury)",
        "SAP.DE": "SAP (Tech)",
        "SIE.DE": "Siemens (Indus)",
        "AIR.PA": "Airbus (Aero)",
        "TTE.PA": "TotalEnergies (Energy)",
        "NESN.SW": "Nestlé (Food)",
        "ROG.SW": "Roche (Pharma)"
    }
}

EQUITY_DETAILS_CATEGORIES = {
    "Tech & Mega Caps",
    "Energy & Industrials",
    "Financials (US)",
    "Retail & Consumer",
    "Pharma & Healthcare",
    "European Key Players",
}

# =========================================================
# DATA FETCHING FUNCTIONS
# =========================================================

def get_api_key(possible_names):
    for name in possible_names:
        if name in st.secrets:
            value = st.secrets.get(name)
            if value:
                return value

    if "api_keys" in st.secrets:
        api_keys = st.secrets.get("api_keys", {})
        for name in possible_names:
            if name in api_keys and api_keys.get(name):
                return api_keys.get(name)

    for name in possible_names:
        value = os.getenv(name)
        if value:
            return value
    return None


FRED_API_KEY = get_api_key(["FRED_API_KEY", "fred_api_key"])
EODHD_API_KEY = get_api_key(["EODHD_API_KEY", "eodhd_api_key", "EOD_API_KEY"])
FMP_API_KEY = get_api_key([
    "FMP_API_KEY",
    "fmp_api_key",
    "FINANCIAL_MODELING_PREP_API_KEY",
    "FINANCIALMODELINGPREP_API_KEY",
])
API_NINJAS_API_KEY = get_api_key([
    "API_NINJAS_API_KEY",
    "NINJAS_API_KEY",
    "api_ninjas_api_key",
    "APININJAS_API_KEY",
])
ALPHA_VANTAGE_API_KEY = get_api_key([
    "ALPHA_VANTAGE_API_KEY",
    "alpha_vantage_api_key",
    "ALPHAVANTAGE_API_KEY",
])

def key_status(value):
    if not value:
        return "absente"
    if value == "A_REMPLIR":
        return "placeholder"
    return f"presente ({len(value)} chars)"

missing_api_sources = []
if not FRED_API_KEY:
    missing_api_sources.append("FRED")
if not EODHD_API_KEY:
    missing_api_sources.append("EODHD")
if not FMP_API_KEY:
    missing_api_sources.append("FMP")
if not API_NINJAS_API_KEY:
    missing_api_sources.append("API Ninjas")

if missing_api_sources:
    st.warning(
        "Clés API manquantes pour: "
        + ", ".join(missing_api_sources)
        + ". Les widgets correspondants peuvent rester vides tant que ces clés ne sont pas chargées via `st.secrets` ou des variables d'environnement."
    )

with st.expander("Diagnostic API", expanded=False):
    st.write({
        "FRED_API_KEY": key_status(FRED_API_KEY),
        "EODHD_API_KEY": key_status(EODHD_API_KEY),
        "FMP_API_KEY": key_status(FMP_API_KEY),
        "API_NINJAS_API_KEY": key_status(API_NINJAS_API_KEY),
        "ALPHA_VANTAGE_API_KEY": key_status(ALPHA_VANTAGE_API_KEY),
    })


def build_line_chart(df, x_col, y_col, title, color, yaxis_title):
    if df is None or df.empty:
        return None

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df[x_col], y=df[y_col], mode="lines", line=dict(color=color, width=2)))
    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="Date",
        yaxis_title=yaxis_title,
    )
    return fig

@st.cache_data(ttl=900)
def fetch_yahoo_data(tickers_dict):
    if not tickers_dict: return []
    tickers_list = list(tickers_dict.keys())
    try:
        data = yf.download(tickers_list, period="5d", progress=False, auto_adjust=True)
        results = []
        for ticker, name in tickers_dict.items():
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    ticker_data = data.xs(ticker, axis=1, level=1)
                else:
                    ticker_data = data if len(tickers_list) == 1 else pd.DataFrame()

                if not ticker_data.empty and 'Close' in ticker_data:
                    valid_data = ticker_data['Close'].dropna()
                    if len(valid_data) >= 1:
                        price = float(valid_data.iloc[-1])
                        prev_price = float(valid_data.iloc[-2]) if len(valid_data) >= 2 else price
                        change = price - prev_price
                        pct_change = (change / prev_price) * 100 if prev_price != 0 else 0
                        results.append({
                            "Ticker": ticker, "Name": name, "Price": price,
                            "Change": change, "Pct": pct_change
                        })
            except: continue
        return results
    except: return []


@st.cache_data(ttl=3600)
def fetch_yahoo_equity_details(ticker):
    try:
        stock = yf.Ticker(ticker)
    except Exception:
        return {}

    market_cap = None
    trailing_pe = None
    dividend_yield = None

    try:
        fast_info = getattr(stock, "fast_info", None)
        if fast_info:
            market_cap = fast_info.get("market_cap")
    except Exception:
        pass

    try:
        info = stock.info or {}
    except Exception:
        info = {}

    if market_cap in (None, 0):
        market_cap = info.get("marketCap")

    trailing_pe = info.get("trailingPE")
    dividend_yield = info.get("dividendYield")

    return {
        "MarketCap": market_cap,
        "TrailingPE": trailing_pe,
        "DividendYield": dividend_yield,
    }


@st.cache_data(ttl=1800)
def fetch_yahoo_equity_table(tickers_dict):
    base_rows = fetch_yahoo_data(tickers_dict)
    if not base_rows:
        return pd.DataFrame()

    enriched_rows = []
    for row in base_rows:
        details = fetch_yahoo_equity_details(row["Ticker"])
        market_cap = details.get("MarketCap")
        trailing_pe = details.get("TrailingPE")
        dividend_yield = details.get("DividendYield")
        enriched_rows.append({
            "Actif": row["Name"],
            "Ticker": row["Ticker"],
            "Prix": row["Price"],
            "Var %": row["Pct"],
            "Mkt Cap ($B)": (market_cap / 1e9) if market_cap else np.nan,
            "P/E": trailing_pe if trailing_pe not in (None, 0) else np.nan,
            "Div Yld (%)": (dividend_yield * 100) if dividend_yield not in (None, 0) else np.nan,
        })

    df = pd.DataFrame(enriched_rows)
    if df.empty:
        return df

    return df.sort_values(by="Mkt Cap ($B)", ascending=False, na_position="last")

@st.cache_data(ttl=3600)
def fetch_robust_chart(ticker, name, start_date="2025-01-01"):
    try:
        df = yf.download(ticker, start=start_date, progress=False, auto_adjust=True)
        if df.empty: return None
        
        # Robust column extraction
        if isinstance(df.columns, pd.MultiIndex):
            # Target 'Close' in the first level, ticker in the second
            if 'Close' in df.columns.get_level_values(0):
                y_vals = df['Close']
                if ticker in y_vals.columns:
                    y_vals = y_vals[ticker]
                else:
                    y_vals = y_vals.iloc[:, 0]
            else:
                y_vals = df.iloc[:, 0]
        else:
            y_vals = df['Close'] if 'Close' in df.columns else df.iloc[:, 0]
            
        y_vals = y_vals.dropna()
        if y_vals.empty: return None

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y_vals.index, y=y_vals.values, mode='lines', line=dict(color='#1f77b4', width=2)))
        fig.update_layout(
            title=f"Evolution {name} ({ticker})",
            template="plotly_dark",
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis_title="Date",
            yaxis_title="Prix / Taux"
        )
        return fig
    except: return None

@st.cache_data(ttl=1800)
def fetch_fred_series(series_id, observation_start="2025-01-01"):
    if not FRED_API_KEY:
        return None

    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "sort_order": "asc",
        "observation_start": observation_start,
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
        observations = payload.get("observations", [])
        cleaned = []
        for obs in observations:
            value = obs.get("value")
            if value in (None, ".", ""):
                continue
            try:
                cleaned.append({"date": obs.get("date"), "value": float(value)})
            except (TypeError, ValueError):
                continue

        if not cleaned:
            return None

        df = pd.DataFrame(cleaned)
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date")
    except Exception:
        return None

@st.cache_data(ttl=3600)
def fetch_fred_rate(series_id, name):
    df = fetch_fred_series(series_id, observation_start="2024-01-01")
    if df is None or df.empty:
        return None
    latest = df.iloc[-1]
    return {"Name": name, "Price": float(latest["value"]), "Date": latest["date"].strftime("%Y-%m-%d")}


@st.cache_data(ttl=3600)
def fetch_fred_history_fig(series_id, name, start_date="2025-01-01"):
    df = fetch_fred_series(series_id, observation_start=start_date)
    if df is None or df.empty:
        return None
    return build_line_chart(df, "date", "value", f"Evolution {name} ({series_id})", "#e74c3c", "%")


@st.cache_data(ttl=1800)
def fetch_eodhd_eod_series(ticker, start_date="2025-01-01"):
    if not EODHD_API_KEY:
        return None

    url = f"https://eodhd.com/api/eod/{ticker}"
    params = {
        "api_token": EODHD_API_KEY,
        "fmt": "json",
        "from": start_date,
        "to": datetime.now().strftime("%Y-%m-%d"),
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or not payload:
            return None

        df = pd.DataFrame(payload)
        if "date" not in df.columns:
            return None

        price_col = None
        for candidate in ["adjusted_close", "close"]:
            if candidate in df.columns:
                price_col = candidate
                break
        if price_col is None:
            return None

        df = df[["date", price_col]].copy()
        df["date"] = pd.to_datetime(df["date"])
        df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
        df = df.dropna().sort_values("date")
        if df.empty:
            return None

        df = df.rename(columns={price_col: "value"})
        return df
    except Exception:
        return None

@st.cache_data(ttl=3600)
def fetch_eodhd_latest_value(ticker, name, start_date="2024-01-01"):
    df = fetch_eodhd_eod_series(ticker, start_date=start_date)
    if df is None or df.empty:
        return None
    latest = df.iloc[-1]
    return {"Name": name, "Price": float(latest["value"]), "Date": latest["date"].strftime("%Y-%m-%d")}


@st.cache_data(ttl=3600)
def fetch_eodhd_history_fig(ticker, name, start_date="2025-01-01"):
    df = fetch_eodhd_eod_series(ticker, start_date=start_date)
    if df is None or df.empty:
        return None
    return build_line_chart(df, "date", "value", f"Evolution {name} ({ticker})", "#f39c12", "%")


@st.cache_data(ttl=1800)
def fetch_fmp_treasury_rates():
    if not FMP_API_KEY:
        return None

    url = "https://financialmodelingprep.com/stable/treasury-rates"
    params = {"apikey": FMP_API_KEY}
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or not payload:
            return None
        df = pd.DataFrame(payload)
        if "date" not in df.columns:
            return None
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date")
    except Exception:
        return None


@st.cache_data(ttl=1800)
def fetch_fmp_treasury_rate(field, name, start_date="2024-01-01"):
    df = fetch_fmp_treasury_rates()
    if df is None or df.empty or field not in df.columns:
        return None
    df = df[df["date"] >= pd.to_datetime(start_date)][["date", field]].copy()
    df[field] = pd.to_numeric(df[field], errors="coerce")
    df = df.dropna()
    if df.empty:
        return None
    latest = df.iloc[-1]
    return {"Name": name, "Price": float(latest[field]), "Date": latest["date"].strftime("%Y-%m-%d")}


@st.cache_data(ttl=3600)
def fetch_fmp_treasury_history_fig(field, name, start_date="2025-01-01"):
    df = fetch_fmp_treasury_rates()
    if df is None or df.empty or field not in df.columns:
        return None
    df = df[df["date"] >= pd.to_datetime(start_date)][["date", field]].copy()
    df[field] = pd.to_numeric(df[field], errors="coerce")
    df = df.dropna()
    if df.empty:
        return None
    df = df.rename(columns={field: "value"})
    return build_line_chart(df, "date", "value", f"Evolution {name} (FMP)", "#9b59b6", "%")


@st.cache_data(ttl=1800)
def fetch_ecb_euribor_series(start_date="2025-01-01"):
    series_key = "M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA"
    url = f"https://data-api.ecb.europa.eu/service/data/FM/{series_key}"
    headers = {"Accept": "application/json"}
    params = {
        "startPeriod": start_date,
        "format": "jsondata",
    }
    try:
        response = requests.get(url, headers=headers, params=params, timeout=15)
        response.raise_for_status()
        payload = response.json()

        data_sets = payload.get("dataSets", [])
        structure = payload.get("structure", {})
        series_map = data_sets[0].get("series", {}) if data_sets else {}
        first_series = next(iter(series_map.values()), {}) if series_map else {}
        observations = first_series.get("observations", {})
        time_values = structure.get("dimensions", {}).get("observation", [{}])[0].get("values", [])

        rows = []
        for obs_index, obs_value in observations.items():
            try:
                idx = int(obs_index)
                date_value = time_values[idx].get("id")
                value = obs_value[0]
                rows.append({"date": pd.to_datetime(date_value), "value": float(value)})
            except Exception:
                continue

        if not rows:
            return None

        return pd.DataFrame(rows).sort_values("date")
    except Exception:
        return None


@st.cache_data(ttl=1800)
def fetch_ecb_euribor_rate(name="Euribor 3M"):
    df = fetch_ecb_euribor_series(start_date="2024-01-01")
    if df is None or df.empty:
        return None
    latest = df.iloc[-1]
    return {"Name": name, "Price": float(latest["value"]), "Date": latest["date"].strftime("%Y-%m-%d")}


@st.cache_data(ttl=3600)
def fetch_ecb_euribor_history_fig(name="Euribor 3M", start_date="2025-01-01"):
    df = fetch_ecb_euribor_series(start_date=start_date)
    if df is None or df.empty:
        return None
    return build_line_chart(df, "date", "value", f"Evolution {name} (ECB)", "#16a085", "%")


@st.cache_data(ttl=1800)
def fetch_ecb_series(dataflow, series_key, start_date="2025-01-01"):
    url = f"https://data-api.ecb.europa.eu/service/data/{dataflow}/{series_key}"
    headers = {"Accept": "application/json"}
    params = {
        "startPeriod": start_date,
        "format": "jsondata",
    }
    try:
        response = requests.get(url, headers=headers, params=params, timeout=15)
        response.raise_for_status()
        payload = response.json()

        data_sets = payload.get("dataSets", [])
        structure = payload.get("structure", {})
        series_map = data_sets[0].get("series", {}) if data_sets else {}
        first_series = next(iter(series_map.values()), {}) if series_map else {}
        observations = first_series.get("observations", {})
        time_values = structure.get("dimensions", {}).get("observation", [{}])[0].get("values", [])

        rows = []
        for obs_index, obs_value in observations.items():
            try:
                idx = int(obs_index)
                date_value = time_values[idx].get("id")
                value = obs_value[0]
                rows.append({"date": pd.to_datetime(date_value), "value": float(value)})
            except Exception:
                continue

        if not rows:
            return None

        return pd.DataFrame(rows).sort_values("date")
    except Exception:
        return None


@st.cache_data(ttl=1800)
def fetch_ecb_ois_rate(series_key, name):
    df = fetch_ecb_series("MMSR", series_key, start_date="2024-01-01")
    if df is None or df.empty:
        return None
    latest = df.iloc[-1]
    return {"Name": name, "Price": float(latest["value"]), "Date": latest["date"].strftime("%Y-%m-%d")}


def parse_euro_rate(value):
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    cleaned = str(value).strip().replace("\xa0", "").replace(" ", "")
    cleaned = cleaned.replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except (TypeError, ValueError):
        return None


@st.cache_data(ttl=1800)
def fetch_investing_irs_rate(url, name):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/123.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
    }
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        html = response.text

        # Prefer the headline quote shown on the page.
        headline_match = re.search(
            rf"{re.escape(name.split(' (')[0])}.*?<span[^>]*>(\d{{1,2}},\d{{3}})</span>",
            html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if headline_match:
            value = parse_euro_rate(headline_match.group(1))
            if value is not None:
                return {"Name": name, "Price": value, "Date": "Investing"}

        # Fallback to the latest close from the historical data table.
        tables = pd.read_html(html, decimal=",", thousands=".")
        for table in tables:
            normalized_columns = [str(col).strip() for col in table.columns]
            if "Date" in normalized_columns and "Dernier" in normalized_columns:
                latest_row = table.iloc[0]
                value = parse_euro_rate(latest_row.get("Dernier"))
                if value is not None:
                    date_value = latest_row.get("Date")
                    return {"Name": name, "Price": value, "Date": str(date_value)}
    except Exception:
        return None

    return None

# =========================================================
# MAIN DASHBOARD UI
# =========================================================

tab_chiffres, tab_graphs = st.tabs(["📊 Chiffres Clés", "📈 Analyses Graphiques"])

# ---------------------------------------------------------
# TAB 1: CHIFFRES CLÉS
# ---------------------------------------------------------
with tab_chiffres:
    # 1. Top Metrics
    top_results = fetch_yahoo_data(WATCHLIST["Indices Majeurs"])
    if top_results:
        cols = st.columns(len(top_results))
        for i, res in enumerate(top_results):
            cols[i].metric(res['Name'], f"{res['Price']:,.2f}", f"{res['Pct']:+.2f}%",
                           delta_color="normal" if "VIX" not in res['Ticker'] else "inverse")
    
    st.markdown("---")
    
    # 2. Re-organized Rates Tables
    st.subheader("🏦 Taux & Obligations")
    r_col1, r_col2 = st.columns(2)
    
    def get_rate_entry(sid, name, source):
        if source == "FRED":
            data = fetch_fred_rate(sid, name)
        elif source == "YAHOO":
            y_data = fetch_yahoo_data({sid: name})
            data = {"Name": name, "Price": y_data[0]['Price'], "Date": "Yahoo"} if y_data else None
        elif source == "EODHD":
            data = fetch_eodhd_latest_value(sid, name)
        elif source == "FMP":
            data = fetch_fmp_treasury_rate(sid, name)
        elif source == "ECB_EURIBOR":
            data = fetch_ecb_euribor_rate(name)
        else:
            data = None
        return [data['Name'], f"{data['Price']:.3f}%"] if data else None

    with r_col1:
        st.markdown("### **USA 🇺🇸**")
        us_specs = [
            ("SOFR", "SOFR (Overnight)", "FRED"),
            ("month3", "3M Treasury Bill", "FMP"),
            ("year5", "5Y Treasury", "FMP"),
            ("year10", "10Y Treasury", "FMP"),
            ("year30", "30Y Treasury", "FMP"),
        ]
        us_data = [d for d in [get_rate_entry(*s) for s in us_specs] if d]
        if us_data:
            st.table(pd.DataFrame(us_data, columns=["Libellé", "Taux"]))
        
    with r_col2:
        st.markdown("### **Europe & Monde 🌍**")
        world_specs = [
            ("ECBESTRVOLWGTTRMDMNRT", "€STR (Eurozone)", "FRED"), 
            ("EURIBOR3M", "Euribor 3M", "ECB_EURIBOR"),
            ("IRLTLT01FRM156N", "OAT 10Y (France)", "FRED"),
            ("IRLTLT01DEM156N", "Bund 10Y (Allemagne)", "FRED"), 
            ("IRLTLT01GBM156N", "Gilt 10Y (Royaume-Uni)", "FRED")
        ]
        world_data = [d for d in [get_rate_entry(*s) for s in world_specs] if d]
        if world_data:
            st.table(pd.DataFrame(world_data, columns=["Libellé", "Taux"]))

    st.markdown("---")
    
    # 2b. Inflation
    st.subheader("📉 Inflation (YoY)")
    inf_cols = st.columns(4)
    inf_specs = [
        ("CPALTT01USM659N", "🇺🇸 US", inf_cols[0]),
        ("CPALTT01FRM659N", "🇫🇷 France", inf_cols[1]),
        ("CPALTT01DEM659N", "🇩🇪 Germany", inf_cols[2]),
        ("CPALTT01GBM659N", "🇬🇧 UK", inf_cols[3])
    ]
    for sid, name, col in inf_specs:
        data = fetch_fred_rate(sid, name)
        if data:
            col.metric(data['Name'], f"{data['Price']:.1f}%")

    st.markdown("---")
    
    # 2c. Taux Directeurs et Swaps
    st.subheader("🏛️ Taux Directeurs & Swaps")
    cb_col1, cb_col2, cb_col3 = st.columns(3)
    
    with cb_col1:
        st.markdown("### **🇪🇺 BCE**")
        bce_specs = [
            ("ECBDFR", "Taux de Dépôt"),
            ("ECBMRRFR", "Taux de Refinancement"),
            ("ECBMLFR", "Prêt Marginal")
        ]
        bce_data = []
        for sid, name in bce_specs:
            res = fetch_fred_rate(sid, name)
            bce_data.append([name, f"{res['Price']:.2f}%" if res else "N/A"])
        st.table(pd.DataFrame(bce_data, columns=["Libellé", "Taux"]))
        
    with cb_col2:
        st.markdown("### **🇺🇸 Fed**")
        # 1. IORB
        iorb = fetch_fred_rate("IORB", "IORB (Éq. Dépôt)")
        iorb_val = f"{iorb['Price']:.2f}%" if iorb else "N/A"
        
        # 2. Fed Funds Target Range
        ff_lower = fetch_fred_rate("DFEDTARL", "Fed Funds Lower")
        ff_upper = fetch_fred_rate("DFEDTARU", "Fed Funds Upper")
        if ff_lower and ff_upper:
            ff_val = f"{ff_lower['Price']:.2f}% - {ff_upper['Price']:.2f}%"
        else:
            ff_val = "N/A"
            
        # 3. Discount Rate
        discount = fetch_fred_rate("DPCREDIT", "Discount Rate")
        discount_val = f"{discount['Price']:.2f}%" if discount else "N/A"

        fed_data = [
            ["IORB (Éq. Dépôt BCE)", iorb_val],
            ["Fed Funds Target (Éq. Refi)", ff_val],
            ["Discount Rate (Éq. Prêt Marginal)", discount_val]
        ]
        st.table(pd.DataFrame(fed_data, columns=["Libellé", "Taux"]))
        
    with cb_col3:
        st.markdown("### **💶 Swap Rates (EUR)**")
        ois_5y = fetch_ecb_ois_rate("B.U2._X._Z.S1ZV._Z.O._X.WR._X.FK._Z._Z.EUR._Z", "EUR OIS 5Y")
        ois_10y = fetch_ecb_ois_rate("B.U2._X._Z.S1ZV._Z.O._X.WR._X.FL._Z._Z.EUR._Z", "EUR OIS 10Y")
        irs_5y = fetch_investing_irs_rate(
            "https://fr.investing.com/rates-bonds/eur-5-years-irs-interest-rate-swap-historical-data",
            "EUR IRS 5Y",
        )
        irs_10y = fetch_investing_irs_rate(
            "https://fr.investing.com/rates-bonds/eur-10-years-irs-interest-rate-swap-historical-data",
            "EUR IRS 10Y",
        )
        swap_data = [
            ["EUR OIS 5Y", f"{ois_5y['Price']:.3f}%" if ois_5y else "N/A"],
            ["EUR OIS 10Y", f"{ois_10y['Price']:.3f}%" if ois_10y else "N/A"],
            ["Swap 5Y (EUR IRS)", f"{irs_5y['Price']:.3f}%" if irs_5y else "N/A"],
            ["Swap 10Y (EUR IRS)", f"{irs_10y['Price']:.3f}%" if irs_10y else "N/A"],
        ]
        st.table(pd.DataFrame(swap_data, columns=["Libellé", "Taux"]))

    st.markdown("---")

    # 3. Categorized Details
    st.subheader("🛰️ Détails par Marché")
    if "market_details_expanded" not in st.session_state:
        st.session_state.market_details_expanded = False

    expand_col, collapse_col, _ = st.columns([1, 1, 4])
    with expand_col:
        if st.button("Expand all", use_container_width=True, key="expand_all_market_details"):
            st.session_state.market_details_expanded = True
    with collapse_col:
        if st.button("Collapse all", use_container_width=True, key="collapse_all_market_details"):
            st.session_state.market_details_expanded = False

    c_col1, c_col2, c_col3 = st.columns(3)
    
    # Dynamically extract all remaining categories except the very first one
    other_cats = list(WATCHLIST.keys())[1:] 
    
    for i, cat in enumerate(other_cats):
        target = [c_col1, c_col2, c_col3][i % 3]
        with target.expander(f"📁 {cat}", expanded=st.session_state.market_details_expanded):
            if cat in EQUITY_DETAILS_CATEGORIES:
                df = fetch_yahoo_equity_table(WATCHLIST[cat])
                if not df.empty:
                    st.caption("Tri initial par capitalisation boursière décroissante. Tu peux aussi re-trier les colonnes directement dans le tableau.")
                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Actif": st.column_config.TextColumn("Actif"),
                            "Ticker": st.column_config.TextColumn("Ticker"),
                            "Prix": st.column_config.NumberColumn("Prix", format="%.2f"),
                            "Var %": st.column_config.NumberColumn("Var %", format="%+.2f%%"),
                            "Mkt Cap ($B)": st.column_config.NumberColumn("Mkt Cap ($B)", format="%.0f"),
                            "P/E": st.column_config.NumberColumn("P/E", format="%.2f"),
                            "Div Yld (%)": st.column_config.NumberColumn("Div Yld (%)", format="%.2f%%"),
                        },
                    )
            else:
                data = fetch_yahoo_data(WATCHLIST[cat])
                if data:
                    df = pd.DataFrame(data)[['Name', 'Price', 'Pct']]
                    df.columns = ['Actif', 'Prix', 'Var %']
                    st.dataframe(df.style.format({'Prix': '{:,.2f}', 'Var %': '{:+.2f}%'}), use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 2: ANALYSES GRAPHIQUES
# ---------------------------------------------------------
with tab_graphs:
    st.subheader("📈 Tendances Historiques (Depuis le 01/01/2025)")
    st.markdown("---")
    
    def draw_chart_group(title, config):
        st.markdown(f"### {title}")
        cols = st.columns(2)
        for i, (ticker, name, source) in enumerate(config):
            with cols[i % 2]:
                if source == "YAHOO":
                    fig = fetch_robust_chart(ticker, name, start_date="2025-01-01")
                elif source == "FRED":
                    fig = fetch_fred_history_fig(ticker, name, start_date="2025-01-01")
                elif source == "EODHD":
                    fig = fetch_eodhd_history_fig(ticker, name, start_date="2025-01-01")
                elif source == "FMP":
                    fig = fetch_fmp_treasury_history_fig(ticker, name, start_date="2025-01-01")
                elif source == "ECB_EURIBOR":
                    fig = fetch_ecb_euribor_history_fig(name, start_date="2025-01-01")
                else:
                    fig = None
                
                if fig: st.plotly_chart(fig, use_container_width=True)
                else: st.warning(f"Données non disponibles pour {name}")
        st.markdown("<br>", unsafe_allow_html=True)
        
    charts_indices = [
        ("^GSPC", "S&P 500", "YAHOO"),
        ("^IXIC", "NASDAQ", "YAHOO"),
        ("^FCHI", "CAC 40", "YAHOO"),
        ("^STOXX50E", "Euro Stoxx 50", "YAHOO")
    ]
    
    charts_forex = [
        ("EURUSD=X", "EUR/USD", "YAHOO"),
        ("GBPUSD=X", "GBP/USD", "YAHOO"),
        ("USDJPY=X", "USD/JPY", "YAHOO"),
        ("USDCHF=X", "USD/CHF", "YAHOO")
    ]
        
    charts_commodities = [
        ("GC=F", "Or (Gold)", "YAHOO"),
        ("BZ=F", "Pétrole (Brent)", "YAHOO"),
        ("HG=F", "Cuivre (Copper)", "YAHOO"),
        ("BTC-USD", "Bitcoin", "YAHOO")
    ]
    
    charts_rates_bonds = [
        ("EURIBOR3M", "Euribor 3M", "ECB_EURIBOR"),
        ("year10", "US 10Y Treasury", "FMP"),
        ("IRLTLT01FRM156N", "OAT 10Y (France)", "FRED"),
        ("IRLTLT01DEM156N", "Bund 10Y (Allemagne)", "FRED"),
        ("IRLTLT01GBM156N", "Gilt 10Y (UK)", "FRED")
    ]
    
    charts_cb = [
        ("FEDFUNDS", "Fed Funds (Effectif)", "FRED"),
        ("ECBDFR", "BCE Taux de Dépôt", "FRED")
    ]
    
    draw_chart_group("📊 Indices Majeurs", charts_indices)
    st.markdown("---")
    draw_chart_group("💱 Devises Principales (Forex)", charts_forex)
    st.markdown("---")
    draw_chart_group("🏦 Taux Souverains & Directeurs", charts_rates_bonds + charts_cb)
    st.markdown("---")
    draw_chart_group("🛢 Matières Premières & Crypto", charts_commodities)

st.info("💡 Les actions, indices, devises et commodities continuent de venir de Yahoo Finance. Les séries macro et de taux utilisent désormais les API officielles FRED, EODHD et FMP quand elles sont disponibles.")
