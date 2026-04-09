import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import scipy.optimize as sco
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Portfolio Optimizer", layout="wide")
add_header_links()

st.title("📈 Portfolio Optimizer (Mean-Variance & Monte Carlo)")
st.markdown("Optimisation de portefeuille basée sur la théorie moderne du portefeuille (Markowitz) et simulations stochastiques.")
st.markdown("---")

add_sidebar_links()

# =========================================================
# CORE OPTIMIZATION ENGINE
# =========================================================

class PortfolioEngine:
    def __init__(self, tickers, start_date, end_date):
        self.tickers = sorted([t.strip().upper() for t in tickers])
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        self.returns = None
        self.mean_returns = None
        self.cov_matrix = None
        self.num_assets = 0

    def fetch_data(self):
        try:
            raw_data = yf.download(self.tickers, start=self.start_date, end=self.end_date, auto_adjust=True)
            if raw_data.empty: return False
            
            # Handle MultiIndex and Tickers
            if isinstance(raw_data.columns, pd.MultiIndex):
                self.data = raw_data['Close']
            else:
                self.data = raw_data['Close'] if len(self.tickers) == 1 else raw_data
            
            if isinstance(self.data, pd.Series):
                self.data = self.data.to_frame()
                
            self.data = self.data.dropna()
            if self.data.empty: return False
            
            self.tickers = self.data.columns.tolist()
            self.returns = self.data.pct_change().dropna()
            self.mean_returns = self.returns.mean() * 252
            self.cov_matrix = self.returns.cov() * 252
            self.num_assets = len(self.tickers)
            return True
        except: return False

    def portfolio_performance(self, weights):
        weights = np.array(weights)
        p_ret = np.sum(self.mean_returns * weights)
        p_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        return p_ret, p_vol

    def minimize_volatility(self):
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0.0, 1.0) for _ in range(self.num_assets))
        init_guess = self.num_assets * [1. / self.num_assets,]
        return sco.minimize(lambda w: self.portfolio_performance(w)[1], init_guess, method='SLSQP', bounds=bounds, constraints=constraints)

    def maximize_sharpe(self, risk_free_rate=0.0):
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0.0, 1.0) for _ in range(self.num_assets))
        init_guess = self.num_assets * [1. / self.num_assets,]
        def neg_sharpe(weights, rf):
            p_ret, p_vol = self.portfolio_performance(weights)
            return -(p_ret - rf) / p_vol
        return sco.minimize(neg_sharpe, init_guess, args=(risk_free_rate,), method='SLSQP', bounds=bounds, constraints=constraints)

    def get_efficient_frontier(self, points=50):
        min_vol_res = self.minimize_volatility()
        max_ret = self.mean_returns.max()
        min_ret = self.portfolio_performance(min_vol_res.x)[0]
        
        target_returns = np.linspace(min_ret, max_ret, points)
        vols = []
        for target in target_returns:
            cons = (
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                {'type': 'eq', 'fun': lambda x: self.portfolio_performance(x)[0] - target}
            )
            res = sco.minimize(lambda w: self.portfolio_performance(w)[1], self.num_assets * [1./self.num_assets,], method='SLSQP', bounds=tuple((0,1) for _ in range(self.num_assets)), constraints=cons)
            vols.append(res['fun'])
        return target_returns, vols

    def simulate_portfolios(self, n=25000, rf=0.0):
        # Using vectorized approaches for speed in Streamlit
        weights = np.random.dirichlet(np.ones(self.num_assets), n)
        rets = np.dot(weights, self.mean_returns)
        # Vectorized volatility calculation: sqrt(w @ Cov @ w.T)
        vols = np.sqrt(np.einsum('ij,jk,ik->i', weights, self.cov_matrix.values, weights))
        sharpes = (rets - rf) / vols
        return rets, vols, sharpes, weights

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("⚙️ Configuration")
ticker_input = st.sidebar.text_input("Tickers (séparés par virgules)", "SPY, QQQ, AGG, GLD")

col_d1, col_d2 = st.sidebar.columns(2)
start_date = col_d1.date_input("Début", datetime.now() - timedelta(days=3*365))
end_date = col_d2.date_input("Fin", datetime.now())

risk_free_option = st.sidebar.radio("Taux Sans Risque (Risk-Free)", ["Yahoo ^IRX (Auto)", "Manuel"])
if risk_free_option == "Manuel":
    rf_rate = st.sidebar.number_input("Taux (%)", value=4.0, step=0.1) / 100.0
else:
    # Small cache for RF Rate
    @st.cache_data(ttl=3600)
    def get_auto_rf():
        try: return yf.Ticker("^IRX").history(period="1d")['Close'].iloc[-1] / 100.0
        except: return 0.04
    rf_rate = get_auto_rf()
    st.sidebar.info(f"Taux ^IRX actuel : {rf_rate:.2%}")

n_simulations = st.sidebar.slider("Nombre de simulations Monte Carlo", 5000, 50000, 25000, step=5000)

run_button = st.sidebar.button("🚀 Lancer l'Optimisation", type="primary")

# =========================================================
# MAIN CONTENT
# =========================================================

if run_button or 'optimizer_results' in st.session_state:
    tickers = [t.strip() for t in ticker_input.split(",") if t.strip()]
    
    if len(tickers) < 2:
        st.error("Veuillez entrer au moins 2 tickers pour optimiser un portefeuille.")
    else:
        with st.spinner("Récupération des données et calculs en cours..."):
            engine = PortfolioEngine(tickers, start_date, end_date)
            if engine.fetch_data():
                # Perform optimizations
                min_vol_res = engine.minimize_volatility()
                max_sharpe_res = engine.maximize_sharpe(rf_rate)
                
                # Portfolio Stats
                mv_ret, mv_vol = engine.portfolio_performance(min_vol_res.x)
                ms_ret, ms_vol = engine.portfolio_performance(max_sharpe_res.x)
                ew_weights = np.ones(engine.num_assets) / engine.num_assets
                ew_ret, ew_vol = engine.portfolio_performance(ew_weights)
                
                # Frontier & Monte Carlo
                f_rets, f_vols = engine.get_efficient_frontier()
                sim_rets, sim_vols, sim_sharpes, sim_weights = engine.simulate_portfolios(n=n_simulations, rf=rf_rate)
                
                # Results Tab
                tab1, tab2 = st.tabs(["📊 Résultats & Poids", "📈 Analyses Graphiques"])
                
                with tab1:
                    # Metrics
                    m_col1, m_col2, m_col3 = st.columns(3)
                    m_col1.metric("Max Sharpe Return", f"{ms_ret:.2%}")
                    m_col2.metric("Max Sharpe Volatility", f"{ms_vol:.2%}")
                    m_col3.metric("Max Sharpe Ratio", f"{(ms_ret - rf_rate)/ms_vol:.2f}")
                    
                    st.markdown("---")
                    
                    # Portfolio Comparison Table
                    st.subheader("📋 Comparaison des Stratégies")
                    comparison_data = {
                        "Stratégie": ["Min Volatility", "Max Sharpe (Tangency)", "Equal Weight"],
                        "Rendement Ann.": [mv_ret, ms_ret, ew_ret],
                        "Volatilité Ann.": [mv_vol, ms_vol, ew_vol],
                        "Ratio Sharpe": [(mv_ret-rf_rate)/mv_vol, (ms_ret-rf_rate)/ms_vol, (ew_ret-rf_rate)/ew_vol]
                    }
                    df_comp = pd.DataFrame(comparison_data).set_index("Stratégie")
                    st.dataframe(df_comp.style.format({
                        "Rendement Ann.": "{:.2%}",
                        "Volatilité Ann.": "{:.2%}",
                        "Ratio Sharpe": "{:.2f}"
                    }), use_container_width=True)
                    
                    # Detailed Weights
                    st.subheader("⚖️ Allocation des Poids")
                    weights_df = pd.DataFrame({
                        "Actif": engine.tickers,
                        "Min Volatility": min_vol_res.x,
                        "Max Sharpe": max_sharpe_res.x,
                        "Equal Weight": ew_weights
                    }).set_index("Actif")
                    st.dataframe(weights_df.style.format("{:.2%}"), use_container_width=True)
                    
                    # Individual Asset Stats
                    st.subheader("🏢 Statistiques Individuelles")
                    asset_stats = pd.DataFrame({
                        "Actif": engine.tickers,
                        "Rendement Ann.": engine.mean_returns.values,
                        "Volatilité Ann.": [np.sqrt(engine.cov_matrix.iloc[i, i]) for i in range(engine.num_assets)]
                    }).set_index("Actif")
                    st.dataframe(asset_stats.style.format("{:.2%}"), use_container_width=True)

                with tab2:
                    # GRAPH 1: Efficient Frontier & CML
                    st.subheader("🎯 Frontière Efficiente & Capital Market Line")
                    
                    fig1 = go.Figure()
                    
                    # 1. Frontier
                    fig1.add_trace(go.Scatter(x=f_vols, y=f_rets, mode='lines', name='Frontière Efficiente', line=dict(color='#888888', dash='dash')))
                    
                    # 2. CML
                    cml_x = [0, ms_vol * 1.5]
                    ms_sharpe = (ms_ret - rf_rate) / ms_vol
                    cml_y = [rf_rate, rf_rate + ms_sharpe * (ms_vol * 1.5)]
                    fig1.add_trace(go.Scatter(x=cml_x, y=cml_y, mode='lines', name='Capital Market Line (CML)', line=dict(color='purple', dash='dot')))
                    
                    # 3. Key Points
                    fig1.add_trace(go.Scatter(x=[mv_vol], y=[mv_ret], mode='markers', name='Min Volatility', marker=dict(color='blue', size=15, symbol='star')))
                    fig1.add_trace(go.Scatter(x=[ms_vol], y=[ms_ret], mode='markers', name='MSR / Tangency', marker=dict(color='red', size=15, symbol='star')))
                    fig1.add_trace(go.Scatter(x=[ew_vol], y=[ew_ret], mode='markers', name='Equal Weight', marker=dict(color='green', size=12, symbol='circle')))
                    
                    # 4. Individual Assets
                    for i, ticker in enumerate(engine.tickers):
                        a_ret = engine.mean_returns[ticker]
                        a_vol = np.sqrt(engine.cov_matrix.iloc[i, i])
                        fig1.add_trace(go.Scatter(x=[a_vol], y=[a_ret], mode='markers+text', name=ticker, text=[ticker], textposition="top right", marker=dict(size=10)))
                    
                    fig1.update_layout(
                        height=600,
                        xaxis_title="Volatilité Annualisée (σ)",
                        yaxis_title="Rendement Annualisé (E[R])",
                        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
                    )
                    st.plotly_chart(fig1, use_container_width=True)
                    
                    st.markdown("---")
                    
                    # GRAPH 2: Monte Carlo Simulation
                    st.subheader("🎲 Simulation Monte Carlo (25 000 Portefeuilles)")
                    
                    fig2 = go.Figure()
                    # Scatter for simulations
                    fig2.add_trace(go.Scatter(
                        x=sim_vols, y=sim_rets, mode='markers',
                        marker=dict(size=4, color=sim_sharpes, colorscale='Viridis', showscale=True, colorbar=dict(title="Ratio Sharpe")),
                        name="Portefeuilles Simulés",
                        opacity=0.4
                    ))
                    
                    # Overlap Frontier
                    fig2.add_trace(go.Scatter(x=f_vols, y=f_rets, mode='lines', name='Efficient Frontier', line=dict(color='#888888', width=3)))
                    
                    # Highlight Optima
                    fig2.add_trace(go.Scatter(x=[ms_vol], y=[ms_ret], mode='markers', name='MSR', marker=dict(color='red', size=12, symbol='star')))
                    fig2.add_trace(go.Scatter(x=[mv_vol], y=[mv_ret], mode='markers', name='Min Vol', marker=dict(color='blue', size=12, symbol='star')))

                    fig2.update_layout(
                        height=600,
                        xaxis_title="Volatilité Annualisée (σ)",
                        yaxis_title="Rendement Annualisé (E[R])",
                        coloraxis_colorbar=dict(title="Sharpe")
                    )
                    st.plotly_chart(fig2, use_container_width=True)

            else:
                st.error("Impossible de récupérer les données pour ces tickers. Vérifiez l'orthographe ou la période.")
else:
    st.info("👈 Entrez vos tickers dans la barre latérale et cliquez sur 'Lancer l'Optimisation' pour voir les résultats.")
