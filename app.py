import streamlit as st

# --- Page Definition ---
# Main
home = st.Page("Home.py", title="Accueil", icon="🏠", default=True)

# 📈 Marché & Portefeuille
market_snapshot = st.Page("pages/Market_Snapshot.py", title="Market Snapshot", icon="🌍")
stock_dashboard = st.Page("pages/Stock_Dashboard.py", title="Stock Dashboard", icon="📊")
portfolio_optimizer = st.Page("pages/Portfolio_Optimizer.py", title="Portfolio Optimizer", icon="📈")

# 🧩 Pricing & Stratégies d'Options
strategy_builder = st.Page("pages/Strategy_Builder.py", title="Strategy Builder", icon="🧩")
bsm = st.Page("pages/Black_Scholes_Vol.py", title="Black Scholes & Vol Impli", icon="💹")
binomial = st.Page("pages/Binomial_Tree.py", title="Binomial Tree Pricer", icon="🌲")
exotic_pricer = st.Page("pages/Exotic_Options_Pricer.py", title="Exotic Options Pricer", icon="🧪")

# 📉 Analyse des Grecques
opt_sensitivities = st.Page("pages/Options_Sensitivities.py", title="Options Sensitivities", icon="📉")
opt_surfaces = st.Page("pages/Options_3D_Surfaces.py", title="Options 3D Surfaces", icon="🌐")
hedging_gamma = st.Page("pages/Hedging_Gamma.py", title="Hedging & Gamma Scalping", icon="⚖️")
heatmap = st.Page("pages/Heatmap_Studio.py", title="Heatmap Studio", icon="💥") 

# 🧮 Données & Simulations
monte_carlo = st.Page("pages/Monte_Carlo_Studio.py", title="Monte Carlo Studio", icon="🎲")
correlation = st.Page("pages/Correlation_Matrix.py", title="Correlation Matrix", icon="🔗")
data_fetcher = st.Page("pages/Data_Fetcher.py", title="Data Fetcher", icon="📥")

# --- Routing Dictionary ---
pages_dict = {
    "Général": [home],
    "Marché & Portefeuille": [market_snapshot, stock_dashboard, portfolio_optimizer],
    "Pricing & Stratégies": [strategy_builder, bsm, binomial, exotic_pricer],
    "Analyse & Grecques": [opt_sensitivities, opt_surfaces, hedging_gamma, heatmap],
    "Données & Simulations": [monte_carlo, correlation, data_fetcher]
}

pg = st.navigation(pages_dict)
pg.run()
