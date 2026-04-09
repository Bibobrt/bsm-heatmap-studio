import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Data Fetcher", layout="wide")
add_header_links()

st.title("📥 Data Fetcher")
st.markdown("Téléchargez les données de prix et de rendements d'un actif via Yahoo Finance.")
st.markdown("---")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?

Cet outil vous permet de **récupérer et exporter** les données historiques de n'importe quel actif disponible sur Yahoo Finance :
- **Actions** : AAPL, MSFT, MC.PA (LVMH), AIR.PA (Airbus)...
- **Indices** : ^GSPC (S&P 500), ^FCHI (CAC 40), ^STOXX50E...
- **Commodities** : GC=F (Or), CL=F (Pétrole WTI), SI=F (Argent)...
- **Crypto** : BTC-USD, ETH-USD...
- **Devises** : EURUSD=X, GBPUSD=X...
- **Taux** : ^TNX (US 10Y), ^IRX (US T-Bill 13W)...

#### Ce que vous obtenez
1. **Prix historiques** (Close ajusté) avec graphique interactif — téléchargeable en CSV.
2. **Log-rendements quotidiens** calculés automatiquement — téléchargeable en CSV.

#### Comment l'utiliser
1. Entrez un **ticker Yahoo Finance** dans la sidebar.
2. Optionnel : renseignez une date de début et de fin. Si laissées vides, tout l'historique disponible est récupéré.
3. Cliquez sur **Récupérer les Données**.
4. Explorez les données et cliquez sur **📥 Télécharger** pour exporter en CSV.
""")
st.markdown("---")

add_sidebar_links()

# =========================================================
# SIDEBAR PARAMETERS
# =========================================================
st.sidebar.header("Paramètres")

tickers_input = st.sidebar.text_input(
    "Ticker(s) Yahoo Finance",
    value="AAPL",
    help="Séparez par des virgules pour plusieurs actifs (ex: AAPL, MSFT, BTC-USD)"
).strip().upper()

st.sidebar.warning("⚠️ **Attention** : Yahoo Finance est sensible aux requêtes groupées. Il est recommandé de ne pas dépasser **3 tickers** à la fois.")

st.sidebar.markdown("---")
st.sidebar.header("Période (optionnel)")
st.sidebar.caption("Laissez vide pour tout l'historique disponible.")

use_dates = st.sidebar.checkbox("Définir une période personnalisée", value=False)

start_date = None
end_date = None
if use_dates:
    col_d1, col_d2 = st.sidebar.columns(2)
    start_date = col_d1.date_input("Début", value=pd.to_datetime("2020-01-01"))
    end_date = col_d2.date_input("Fin", value=pd.to_datetime("today"))

generate = st.sidebar.button("🚀 Récupérer les Données", type="primary")

# =========================================================
# MAIN LOGIC
# =========================================================
if generate:
    # Parse tickers
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    
    if not tickers:
        st.error("Veuillez entrer au moins un ticker.")
    else:
        for ticker in tickers:
            with st.spinner(f"Récupération des données pour **{ticker}**..."):
                try:
                    stock = yf.Ticker(ticker)
                    
                    if start_date and end_date:
                        data = stock.history(start=start_date, end=end_date)
                    elif start_date:
                        data = stock.history(start=start_date)
                    else:
                        data = stock.history(period="max")
                    
                    if data.empty:
                        st.error(f"Aucune donnée trouvée pour **{ticker}**. Vérifiez le ticker.")
                        continue
                    
                    # Clean timezone
                    if isinstance(data.index, pd.DatetimeIndex):
                        data.index = data.index.tz_localize(None)
                    
                    # Extract Close price
                    if 'Adj Close' in data.columns:
                        prices = data[['Adj Close']].rename(columns={'Adj Close': 'Close'})
                    elif 'Close' in data.columns:
                        prices = data[['Close']]
                    else:
                        prices = data.iloc[:, :1]
                        prices.columns = ['Close']
                    
                    prices.dropna(inplace=True)
                    prices.index.name = 'Date'
                    
                    # Compute log returns
                    log_returns = np.log(prices['Close'] / prices['Close'].shift(1)).dropna()
                    returns_df = pd.DataFrame({'Log_Return': log_returns})
                    returns_df.index.name = 'Date'
                    
                    # =========================================================
                    # SUMMARY
                    # =========================================================
                    st.subheader(f"📊 {ticker}")
                    
                    period_start = prices.index[0].strftime('%Y-%m-%d')
                    period_end = prices.index[-1].strftime('%Y-%m-%d')
                    total_days = len(prices)
                    last_price = prices['Close'].iloc[-1]
                    total_return = (prices['Close'].iloc[-1] / prices['Close'].iloc[0]) - 1
                    
                    col1, col2, col3, col4, col5 = st.columns(5)
                    col1.metric("Dernier Prix", f"{last_price:.2f}")
                    col2.metric("Début", period_start)
                    col3.metric("Fin", period_end)
                    col4.metric("Jours de Trading", f"{total_days:,}")
                    col5.metric("Rendement Total", f"{total_return:+.2%}")
                    
                    # =========================================================
                    # PRICE CHART
                    # =========================================================
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=prices.index, y=prices['Close'],
                        mode='lines',
                        line=dict(width=2),
                        name=ticker,
                        hovertemplate='%{x|%Y-%m-%d}<br>Prix: %{y:.2f}<extra></extra>'
                    ))
                    fig.update_layout(
                        xaxis_title='Date',
                        yaxis_title='Prix (Close)',
                        height=400,
                        template='streamlit',
                        hovermode='x unified',
                        margin=dict(t=10, b=10, l=10, r=10)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(f"**{ticker}** — Prix de clôture historique")
                    
                    # =========================================================
                    # DATA EXPANDERS
                    # =========================================================
                    e_col1, e_col2 = st.columns(2)
                    
                    with e_col1:
                        with st.expander(f"📂 Prix — {ticker}", expanded=False):
                            display_prices = prices.copy()
                            display_prices.index = display_prices.index.strftime('%Y-%m-%d')
                            display_prices['Close'] = display_prices['Close'].round(4)
                            st.dataframe(display_prices, use_container_width=True, height=300)
                            
                            csv_prices = prices.copy()
                            csv_prices.index = csv_prices.index.strftime('%Y-%m-%d')
                            csv_p_str = csv_prices.to_csv()
                            st.download_button(
                                label=f"📥 CSV Prix ({ticker})",
                                data=csv_p_str,
                                file_name=f"{ticker}_prices.csv",
                                mime="text/csv",
                                key=f"dl_p_{ticker}_{np.random.randint(0,10000)}"
                            )
                    
                    with e_col2:
                        with st.expander(f"📂 Rendements — {ticker}", expanded=False):
                            display_rets = returns_df.copy()
                            display_rets.index = display_rets.index.strftime('%Y-%m-%d')
                            display_rets['Log_Return'] = display_rets['Log_Return'].round(6)
                            st.dataframe(display_rets, use_container_width=True, height=300)
                            
                            csv_rets = returns_df.copy()
                            csv_rets.index = csv_rets.index.strftime('%Y-%m-%d')
                            csv_r_str = csv_rets.to_csv()
                            st.download_button(
                                label=f"📥 CSV Rendements ({ticker})",
                                data=csv_r_str,
                                file_name=f"{ticker}_returns.csv",
                                mime="text/csv",
                                key=f"dl_r_{ticker}_{np.random.randint(0,10000)}"
                            )
                    
                    st.markdown("---")
                        
                except Exception as e:
                    st.error(f"Erreur pour {ticker}: {e}")
else:
    st.info("👈 Entrez un ou plusieurs tickers (séparés par des virgules) puis cliquez sur **Récupérer les Données**.")

