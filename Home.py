import streamlit as st
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Master Finance Studio", layout="wide", page_icon="🏦")

add_header_links()
add_sidebar_links()

# --- Custom Styling ---
st.markdown("""
<style>
    .main-title {
        font-size: 48px;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 20px;
        text-align: center;
    }
    .sub-title {
        font-size: 20px;
        color: #64748B;
        text-align: center;
        margin-bottom: 50px;
    }
    .card-title {
        font-size: 22px;
        font-weight: 700;
        color: #1E293B;
    }
    .card-text {
        font-size: 14px;
        color: #475569;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# --- Hero Section ---
st.markdown('<p class="main-title">🏰 Master Finance Studio</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Une suite analytique interactive pour l\'ingénierie financière et l\'analyse quantitative.</p>', unsafe_allow_html=True)

st.divider()

# --- Columns for Categorized Features ---
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🌍 Marché & Portefeuilles")
    with st.expander("Accéder aux outils Marché", expanded=True):
        st.page_link("pages/Market_Snapshot.py", label="Market Snapshot", icon="🌍")
        st.caption("Tableaux de bord financiers (Indices, Forex, Taux souverains, Inflation, Swaps)")
        
        st.page_link("pages/Stock_Dashboard.py", label="Stock Dashboard", icon="📊")
        st.caption("Analyse technique, fondamentaux et graphiques historiques par ticker")
        
        st.page_link("pages/Portfolio_Optimizer.py", label="Portfolio Optimizer", icon="📈")
        st.caption("Optimisation de Markowitz, frontière efficiente et ratio de Sharpe")

    st.markdown("### 🧩 Pricing & Stratégies d'Options")
    with st.expander("Accéder aux outils Pricing", expanded=True):
        st.page_link("pages/Strategy_Builder.py", label="Strategy Builder", icon="🧩")
        st.caption("Simulateur multi-legs avec P&L instantané vs maturité")
        
        st.page_link("pages/Exotic_Options_Pricer.py", label="Exotic Options Pricer", icon="🧪")
        st.caption("Moteur Monte Carlo (GBM) avec éditeur de payoff Python (Asiatiques, Barrières, Lookbacks)")
        
        st.page_link("pages/Black_Scholes_Vol.py", label="Black Scholes & Vol Impli", icon="💹")
        st.caption("Modèle analytique BSM et calcul de volatilité implicite")
        
        st.page_link("pages/Binomial_Tree.py", label="Binomial Tree Pricer", icon="🌲")
        st.caption("Modèle de Cox-Ross-Rubinstein pour options américaines et européennes")

with col2:
    st.markdown("### ⚖️ Analyse de Risque & Grecques")
    with st.expander("Accéder aux outils d'Analyse", expanded=True):
        st.page_link("pages/Hedging_Gamma.py", label="Hedging & Gamma Scalping", icon="⚖️")
        st.caption("Simulation de re-hedging dynamique pour comprendre la décomposition du P&L")
        
        st.page_link("pages/Options_Sensitivities.py", label="Options Sensitivities (Greeks)", icon="📉")
        st.caption("Analyse détaillée de Δ (Delta), Γ (Gamma), Θ (Theta), ν (Vega) et ρ (Rho)")
        
        st.page_link("pages/Options_3D_Surfaces.py", label="Options 3D Surfaces", icon="🌐")
        st.caption("Visualisation multidimensionnelle des prix et des sensibilités en 3D")
        
        st.page_link("pages/Heatmap_Studio.py", label="Heatmap Studio", icon="💥")
        st.caption("Matrices de prix et de grecques en fonction de deux variables d'entrée")

    st.markdown("### 🎲 Données & Simulations")
    with st.expander("Accéder aux outils de Simulation", expanded=True):
        st.page_link("pages/Monte_Carlo_Studio.py", label="Monte Carlo Studio", icon="🎲")
        st.caption("Projection de trajectoires de prix et analyse du risque (VaR, Expected Shortfall)")
        
        st.page_link("pages/Correlation_Matrix.py", label="Correlation Matrix", icon="🔗")
        st.caption("Analyse des corrélations croisées entre actifs financiers")
        
        st.page_link("pages/Data_Fetcher.py", label="Data Fetcher", icon="📥")
        st.caption("Outil d'extraction et d'exportation de données historiques brutes")

st.divider()

# --- Quick Action & Feedback ---
st.info("💡 **Conseil :** Utilisez la barre latérale à gauche pour naviguer entre les différents studios. Commencez par le **Market Snapshot** pour prendre le pouls des marchés mondiaux.")

st.markdown("""
---
<p style='text-align: center;'>Réalisé par <b>Thibault Berton</b> - ESCP Master Finance</p>
""", unsafe_allow_html=True)
