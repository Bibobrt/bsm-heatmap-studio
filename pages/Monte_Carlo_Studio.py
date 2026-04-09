import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd
from scipy.stats import norm
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Monte Carlo Studio", layout="wide")

add_header_links()

st.title("🎲 Monte Carlo Studio")
st.markdown("Paramétrez une simulation Monte Carlo pour projeter des trajectoires de prix, analyser le risque et estimer des prix d’options.")
st.markdown("---")
st.info("👈 **Modifiez les paramètres dans la barre latérale** (faites défiler vers le bas si besoin) pour actualiser les résultats de la simulation.")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?

Cette page permet de simuler l’évolution future d’un actif avec un Mouvement Brownien Géométrique (GBM).
Au lieu d’un seul scénario, l’outil génère un grand nombre de trajectoires aléatoires pour visualiser la dispersion des prix possibles.

L’objectif est de :
- projeter des trajectoires futures ;
- analyser la distribution des prix à l’horizon choisi ;
- mesurer le risque avec des indicateurs comme la VaR ;
- estimer le prix d’options européennes par Monte Carlo ;
- comparer cette estimation au modèle de Black-Scholes.

---
### Comment utiliser l’outil

Dans la sidebar, vous pouvez ajuster les principaux paramètres de simulation :
- **Prix initial (S0)** : point de départ des trajectoires.
- **Dérive (mu)** : tendance moyenne des trajectoires.
- **Volatilité (sigma)** : intensité des fluctuations.
- **Horizon** : durée de la projection.
- **Nombre de simulations (N)** : nombre de scénarios générés.
- **Pas de temps (steps)** : finesse de discrétisation des trajectoires.
- **Strike (K)** : prix d’exercice utilisé pour le pricing des options.
- **Taux sans risque (r)** : taux utilisé pour actualiser les payoffs.

---
### Ce que fait l’outil

L’outil simule un grand nombre de chemins de prix selon un GBM, puis exploite les prix finaux pour produire une analyse probabiliste.
Il permet notamment de visualiser :
- **Trajectoires simulées** : scénarios possibles d’évolution du prix.
- **Distribution terminale** : répartition des prix en fin d’horizon.
- **VaR** : seuil de perte statistique à un niveau de confiance donné.
- **Pricing Monte Carlo** : valorisation du Call et du Put par moyenne actualisée des payoffs.
- **Comparaison Black-Scholes** : référence théorique pour vérifier la convergence.

---
### Logique du modèle

Le sous-jacent est simulé avec une dynamique GBM, c’est-à-dire une évolution continue combinant :
- une composante de tendance ;
- une composante aléatoire liée à la volatilité.

Pour les options européennes, l’outil calcule ensuite les payoffs à maturité :
- **Call** : max(ST - K, 0)
- **Put** : max(K - ST, 0)

puis les actualise avec le taux sans risque.

---
### Ce qu’il faut retenir

Plus la volatilité est élevée, plus les trajectoires sont dispersées.
Plus le nombre de simulations est grand, plus l’estimation devient stable.
Cet outil est surtout utile pour comprendre l’incertitude des prix futurs et la logique du pricing par simulation.
    """)
st.markdown("---")

# --- BSM Formulas (for Comparison) ---
def bsm_call(S, K, T, r, sigma):
    if T <= 0: return max(S - K, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def bsm_put(S, K, T, r, sigma):
    if T <= 0: return max(K - S, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

# Import from local core folder
from core.stock_dashb_montecarl import fetch_data_simple

# =========================================================
# SIDEBAR - CONFIGURATION
# =========================================================
st.sidebar.header("Configuration de Simulation")
add_sidebar_links()

# Mode Selection
mc_mode = st.sidebar.radio("Mode d'entrée", ["Manuel", "Dynamique (Yahoo Finance)"])

if mc_mode == "Manuel":
    S0 = st.sidebar.number_input("Prix Initial (S0)", value=100.0, step=1.0)
    mu = st.sidebar.slider("Derive (mu) - Rendement Annuel Attendu", -0.20, 0.20, 0.05, step=0.01)
    sigma = st.sidebar.slider("Volatilite (sigma)", 0.01, 1.0, 0.20, step=0.01)
else:
    st.sidebar.markdown("---")
    ticker = st.sidebar.text_input("Ticker Yahoo Finance", value="AAPL").upper()
    
    # Fetch data and compute params
    with st.spinner(f"Récupération de {ticker}..."):
        df_hist = fetch_data_simple(ticker, period="5y")
        
    if not df_hist.empty:
        # Estimation des paramètres
        S0 = df_hist['Price'].iloc[-1]
        
        # Rendements logarithmiques pour mu et sigma
        log_rets = np.log(df_hist['Price'] / df_hist['Price'].shift(1)).dropna()
        sigma_est = log_rets.std() * np.sqrt(252)
        mu_est = log_rets.mean() * 252 + 0.5 * sigma_est**2
        
        # Display estimated params (read-only for clarity)
        st.sidebar.info(f"""
        **Paramètres estimés ({ticker}) :**
        - Spot ($S_0$) : {S0:.2f}
        - Drift ($\mu$) : {mu_est:.2%}
        - Vol ($\sigma$) : {sigma_est:.2%}
        """)
        
        # Assign estimated values to variables used in simulation
        mu = mu_est
        sigma = sigma_est
    else:
        st.sidebar.error("Erreur de récupération des données.")
        S0, mu, sigma = 100.0, 0.05, 0.20

T_days = st.sidebar.number_input("Horizon de Temps (jours)", value=30, min_value=1)
n_sims = st.sidebar.selectbox("Nombre de Simulations (N)", [100, 500, 1000, 5000, 10000, 20000], index=3)
n_steps = st.sidebar.slider("Pas de temps (steps)", 10, 252, 30)

st.sidebar.markdown("---")
st.sidebar.subheader("Pricing Options")
K = st.sidebar.number_input("Prix d'Exercice (Strike)", value=float(S0), step=1.0)
r = st.sidebar.slider("Taux sans risque (r)", 0.0, 0.15, 0.05, step=0.01)

# =========================================================
# MONTE CARLO ENGINE
# =========================================================
@st.cache_data
def run_simulation(s0, mu, sigma, t_days, n_sims, n_steps):
    dt = (t_days / 365.0) / n_steps
    T = t_days / 365.0
    
    # Generate random shocks
    Z = np.random.standard_normal((n_sims, n_steps))
    
    # Vectorized GBM: S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    paths = np.zeros((n_sims, n_steps + 1))
    paths[:, 0] = s0
    
    for t in range(1, n_steps + 1):
        paths[:, t] = paths[:, t-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[:, t-1])
    
    return paths

# Execution
with st.spinner("Simulation en cours..."):
    paths = run_simulation(S0, mu, sigma, T_days, n_sims, n_steps)
    final_prices = paths[:, -1]

# =========================================================
# VISUALIZATION
# =========================================================
col_viz, col_metrics = st.columns([7, 3])

with col_viz:
    # --- Trajectories Plot ---
    st.subheader("Trajectoires Simulees ( GBM )")
    fig_paths = go.Figure()
    
    # Show only a subset of paths to keep it fast
    n_display = min(n_sims, 100)
    time_axis = np.linspace(0, T_days, n_steps + 1)
    
    for i in range(n_display):
        fig_paths.add_trace(go.Scatter(
            x=time_axis, y=paths[i, :], 
            mode='lines', line=dict(width=1), 
            opacity=0.3, showlegend=False
        ))
    
    # Add Mean Path
    fig_paths.add_trace(go.Scatter(
        x=time_axis, y=np.mean(paths, axis=0),
        mode='lines', line=dict(color='yellow', width=3),
        name='Moyenne'
    ))

    fig_paths.update_layout(
        xaxis_title="Temps (jours)", yaxis_title="Prix",
        height=450, template="plotly_dark",
        margin=dict(t=20, b=20, l=20, r=20),
        plot_bgcolor='#262730', paper_bgcolor='rgba(0,0,0,0)'
    )
    st.plotly_chart(fig_paths, use_container_width=True)

with col_metrics:
    # --- Distribution & VaR ---
    st.subheader("Analyse du Risque")
    
    # Calculate VaR (at T_days horizon)
    # VaR 95% = S0 - 5th percentile of distribution
    var_95 = np.percentile(final_prices, 5)
    var_99 = np.percentile(final_prices, 1)
    
    st.metric("Prix Final Moyen", f"{np.mean(final_prices):.2f}")
    st.metric("Value at Risk (VaR 95%)", f"{S0 - var_95:.2f}", help="Perte maximale attendue avec 95% de confiance")
    st.metric("Value at Risk (VaR 99%)", f"{S0 - var_99:.2f}")

    # Histogram
    fig_hist = go.Figure(data=[go.Histogram(x=final_prices, nbinsx=50, marker_color='#FFA500', opacity=0.7)])
    fig_hist.add_vline(x=S0, line_dash="dash", line_color="white", annotation_text="S0")
    fig_hist.add_vline(x=var_95, line_dash="dot", line_color="red", annotation_text="VaR 95%")
    
    fig_hist.update_layout(
        xaxis_title="Prix Final", yaxis_title="Frequence",
        height=300, template="plotly_dark",
        margin=dict(t=20, b=20, l=20, r=20),
        plot_bgcolor='#262730', paper_bgcolor='rgba(0,0,0,0)'
    )
    st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("---")

# =========================================================
# PROBABILITE D'EXERCICE (CONDITIONAL PATHS)
# =========================================================
st.subheader("Probabilité d'Exercice (Moneyness à Maturité)")

c_cond1, c_cond2 = st.columns([7, 3])

paths_call = final_prices > K
paths_put = final_prices < K

prob_call = np.mean(paths_call)
prob_put = np.mean(paths_put)

with c_cond1:
    fig_cond = go.Figure()
    
    # Plot display limit for performance
    for i in range(n_display):
        # Green if finishes > K, Red if finishes < K (Grey if exact match)
        color = "#2ecc71" if final_prices[i] > K else ("#e74c3c" if final_prices[i] < K else "gray")
        fig_cond.add_trace(go.Scatter(
            x=time_axis, y=paths[i, :], 
            mode='lines', line=dict(color=color, width=1), 
            opacity=0.4, showlegend=False
        ))
    
    # Add strike line
    fig_cond.add_hline(y=K, line_dash="dash", line_color="white", annotation_text=f"Strike (K) = {K}")
    fig_cond.update_layout(
        xaxis_title="Temps (jours)", yaxis_title="Prix",
        height=450, template="plotly_dark",
        margin=dict(t=20, b=20, l=20, r=20),
        plot_bgcolor='#262730', paper_bgcolor='rgba(0,0,0,0)'
    )
    st.plotly_chart(fig_cond, use_container_width=True)

with c_cond2:
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.success(f"**Option CALL : Probabilité S > K**\n\n### 🟢 {prob_call:.2%}")
    st.markdown(f"Trajectoires In-The-Money (Exercisées) : **{np.sum(paths_call)} / {n_sims}**")
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.error(f"**Option PUT : Probabilité S < K**\n\n### 🔴 {prob_put:.2%}")
    st.markdown(f"Trajectoires In-The-Money (Exercisées) : **{np.sum(paths_put)} / {n_sims}**")

st.markdown("---")

# =========================================================
# OPTION PRICING (MC vs BSM)
# =========================================================
st.subheader("Pricing d'Options : Monte Carlo vs Black-Scholes")

# MC Pricing: average discounted payoff
# Payoff = max(S_T - K, 0) for Call, discounted at e^(-rT)
T_annual = T_days / 365.0
payoffs_call = np.maximum(final_prices - K, 0)
mc_call_price = np.mean(payoffs_call) * np.exp(-r * T_annual)

payoffs_put = np.maximum(K - final_prices, 0)
mc_put_price = np.mean(payoffs_put) * np.exp(-r * T_annual)

# BSM Pricing
bsm_call_price = bsm_call(S0, K, T_annual, r, sigma)
bsm_put_price = bsm_put(S0, K, T_annual, r, sigma)

p_col1, p_col2 = st.columns(2)

with p_col1:
    st.info(f"**Option CALL** (Strike = {K})")
    c1, c2, c3 = st.columns(3)
    c1.metric("Monte Carlo", f"{mc_call_price:.2f}")
    c2.metric("Black-Scholes", f"{bsm_call_price:.2f}")
    diff_c = abs(mc_call_price - bsm_call_price)
    c3.metric("Difference", f"{diff_c:.4f}", delta=f"{(diff_c/bsm_call_price if bsm_call_price > 0 else 0):.2%}", delta_color="inverse")

with p_col2:
    st.success(f"**Option PUT** (Strike = {K})")
    k1, k2, k3 = st.columns(3)
    k1.metric("Monte Carlo", f"{mc_put_price:.2f}")
    k2.metric("Black-Scholes", f"{bsm_put_price:.2f}")
    diff_p = abs(mc_put_price - bsm_put_price)
    k3.metric("Difference", f"{diff_p:.4f}", delta=f"{(diff_p/bsm_put_price if bsm_put_price > 0 else 0):.2%}", delta_color="inverse")

st.markdown("""
> **Note :** Le prix Monte Carlo converge vers le prix Black-Scholes à mesure que le nombre de simulations ($N$) augmente. 
> Pour obtenir une precision a 2 decimales, il est souvent necessaire de depasser les 10 000 simulations.
""")
