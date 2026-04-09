import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Options Sensitivities", layout="wide")

add_header_links()

st.title("📉 Sensibilités & Grecques des Options")
st.markdown("Visualisez interactivement les profils de gains (Payoffs) et les dynamiques des Grecques de Black-Scholes.")
st.markdown("---")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?

Cette page est un Master-Dashboard interactif regroupant toute la théorie des **Options Européennes** sous l'angle du modèle de Black-Scholes-Merton.
Elle permet de visualiser l'impact de chaque paramètre (Prix, Strike, Temps, Volatilité) sur le prix de l'option et sur ses mesures de risque (les Grecques).

L'outil est divisé en **3 onglets analytiques** :

---
#### 1️⃣ Structure des Payoffs (4 Cadrans)
Affiche le P&L théorique d'une position longue ou courte, sur un Call ou un Put.
- Observez la **Valeur Intrinsèque** (le payoff brut à maturité $T=0$, en rouge pointillé).
- Comparez-la à la prime (la valeur temps + valeur intrinsèque) pour différentes échéances (ex: 3 mois, 1 an).

#### 2️⃣ Dashboard Dynamique des Grecques
Examine simultanément les 5 Grecques fondamentales et la prime de l'option en fonction du niveau du sous-jacent.
- **Mode Comparaison :** Trace les courbes pour 5 maturités différentes pour voir l'effet de l'écrasement du temps.
- **Mode Interactive (1 courbe) :** Utilisez un curseur de *Temps* et de *Volatilité* pour animer la déformation des courbes en direct.

#### 3️⃣ Effet du Temps (Gamma vs Theta)
Simule le dilemme classique d'un *Straddle At-The-Money* sur 1 journée.
- **Principe :** Maintenir des options coûte un loyer journalier (le **Theta**, qui fait baisser le P&L chaque jour).
- **Rattrapage :** En contrepartie, si le marché bouge violemment d'un jour à l'autre, la convexité (le **Gamma**) génère du profit exponentiel.
- **Observation :** Plus on s'approche de la maturité, plus la parabole se referme (Gamma explose) et plus son point bas s'enfonce (Theta coûte très cher).
""")

st.markdown("---")

# =========================================================
# BLACK-SCHOLES FORMULAS VECTORIZED
# =========================================================
def d1_d2(S, K, T, r, sigma):
    T_safe = np.maximum(T, 1e-8)
    sigma_safe = np.maximum(sigma, 1e-8)
    d1 = (np.log(S / K) + (r + 0.5 * sigma_safe**2) * T_safe) / (sigma_safe * np.sqrt(T_safe))
    d2 = d1 - sigma_safe * np.sqrt(T_safe)
    return d1, d2, T_safe, sigma_safe

def bsm_price(S, K, T, r, sigma, option_type='call'):
    d1, d2, T_safe, _ = d1_d2(S, K, T, r, sigma)
    if option_type == 'call':
        intrinsic = np.where(S > K, S - K, 0.0)
        price = S * norm.cdf(d1) - K * np.exp(-r * T_safe) * norm.cdf(d2)
    else:
        intrinsic = np.where(K > S, K - S, 0.0)
        price = K * np.exp(-r * T_safe) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return np.where(T <= 1e-8, intrinsic, price)

def bsm_delta(S, K, T, r, sigma, option_type='call'):
    d1, _, T_safe, _ = d1_d2(S, K, T, r, sigma)
    if option_type == 'call':
        delta_expi = np.where(S > K, 1.0, np.where(S < K, 0.0, 0.5))
        return np.where(T <= 1e-8, delta_expi, norm.cdf(d1))
    else:
        delta_expi = np.where(S < K, -1.0, np.where(S > K, 0.0, -0.5))
        return np.where(T <= 1e-8, delta_expi, norm.cdf(d1) - 1.0)

def bsm_gamma(S, K, T, r, sigma):
    d1, _, T_safe, sigma_safe = d1_d2(S, K, T, r, sigma)
    nd1 = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * d1**2)
    return np.where(T <= 1e-8, 0.0, nd1 / (S * sigma_safe * np.sqrt(T_safe)))

def bsm_theta(S, K, T, r, sigma, option_type='call'):
    d1, d2, T_safe, sigma_safe = d1_d2(S, K, T, r, sigma)
    nd1 = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * d1**2)
    term1 = - (S * nd1 * sigma_safe) / (2 * np.sqrt(T_safe))
    if option_type == 'call':
        term2 = r * K * np.exp(-r * T_safe) * norm.cdf(d2)
        ans = (term1 - term2) / 365.0
    else:
        term2 = r * K * np.exp(-r * T_safe) * norm.cdf(-d2)
        ans = (term1 + term2) / 365.0
    return np.where(T <= 1e-8, 0.0, ans)

def bsm_vega(S, K, T, r, sigma):
    d1, _, T_safe, _ = d1_d2(S, K, T, r, sigma)
    nd1 = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * d1**2)
    return np.where(T <= 1e-8, 0.0, S * nd1 * np.sqrt(T_safe) / 100.0)

def bsm_rho(S, K, T, r, sigma, option_type='call'):
    _, d2, T_safe, _ = d1_d2(S, K, T, r, sigma)
    if option_type == 'call':
        ans = K * T_safe * np.exp(-r * T_safe) * norm.cdf(d2) / 100.0
    else:
        ans = -K * T_safe * np.exp(-r * T_safe) * norm.cdf(-d2) / 100.0
    return np.where(T <= 1e-8, 0.0, ans)


# =========================================================
# TABS LOGIC
# =========================================================
st.sidebar.header("Navigation Rapide")
add_sidebar_links()

tab1, tab2 = st.tabs(["1️⃣ Structure des Payoffs", "2️⃣ Dashboard Grecques"])

# ---------------------------------------------------------
# TAB 1: PAYOFFS 4 QUADRANTS
# ---------------------------------------------------------
with tab1:
    st.subheader("Profils de Payoff (4 Cadrans)")
    col1_1, col1_2 = st.columns([1, 4])
    
    with col1_1:
        st.markdown("**Paramètres Fixes**")
        K_t1 = st.number_input("Strike (K)", value=100.0, step=1.0, key="k1")
        r_t1 = st.slider("Taux sans risque (r)", 0.0, 0.15, 0.05, step=0.01, key="r1")
        vol_t1 = st.slider("Volatilité (σ)", 0.01, 1.0, 0.20, step=0.01, key="vol1")
    
    with col1_2:
        S_range_t1 = np.linspace(K_t1 * 0.5, K_t1 * 1.5, 200)
        tenors = [
            (1.0, '1 An', '#1f77b4'), 
            (0.25, '3 Mois', '#ff7f0e'), 
            (0.0, 'Payoff à Expi', '#d62728')
        ]
        
        configs = [
            (1, 1, 'call', 1,  'Long Call (Achat)'),
            (1, 2, 'put',  1,  'Long Put (Achat)'),
            (2, 1, 'call', -1, 'Short Call (Vente)'),
            (2, 2, 'put',  -1, 'Short Put (Vente)')
        ]
        
        fig1 = make_subplots(rows=2, cols=2, subplot_titles=[c[4] for c in configs], shared_xaxes=True)
        
        for row, col, otype, side, title in configs:
            for T, label, color in tenors:
                prices = bsm_price(S_range_t1, K_t1, T, r_t1, vol_t1, otype)
                values = side * prices
                
                ls = 'dash' if T == 0 else 'solid'
                lw = 3 if T == 0 else 2
                show_lgnd = True if (row==1 and col==1) else False
                
                fig1.add_trace(
                    go.Scatter(x=S_range_t1, y=values, mode='lines', line=dict(color=color, dash=ls, width=lw), name=label, showlegend=show_lgnd),
                    row=row, col=col
                )
            
            # Guidelines
            fig1.add_vline(x=K_t1, line_dash="dot", line_color="gray", line_width=1, row=row, col=col)
            fig1.add_hline(y=0, line_color="white", opacity=0.3, line_width=1, row=row, col=col)

        fig1.update_layout(
            height=600, 
            template="streamlit",
            margin=dict(t=40, b=20, l=20, r=20),
            hovermode="x unified"
        )
        st.plotly_chart(fig1, use_container_width=True)


# ---------------------------------------------------------
# TAB 2: INTERACTIVE GREEKS
# ---------------------------------------------------------
with tab2:
    st.subheader("Dashboard Interactif des Grecques")
    col2_1, col2_2 = st.columns([1, 4])
    
    with col2_1:
        st.markdown("**Paramètres du Contrat**")
        K_t2 = st.number_input("Strike (K)", value=100.0, step=1.0, key="k2")
        r_t2 = st.slider("Taux sans risque", 0.0, 0.15, 0.05, step=0.01, key="r2")
        otype_t2 = st.radio("Type d'Option", ["Call", "Put"])
        
        st.markdown("---")
        mode_t2 = st.radio("Simulation Temporelle", ["Comparaison Maturités", "Temps Glissant Dynamique"])
        
        if mode_t2 == "Temps Glissant Dynamique":
            T_days_t2 = st.slider("Temps restant (Jours)", 0.0, 365.0, 90.0, step=1.0, help="Faites glisser pour voir l'évolution sur 1 an.")
            maturities = [T_days_t2]
        else:
            maturities = [365, 180, 90, 30, 7, 1]
            
        vol_t2 = st.slider("Volatilité Implicite (σ)", 0.01, 1.50, 0.20, step=0.01, key="vol2", help="Crush de volatilité interactif.")
        
    with col2_2:
        S_range_t2 = np.linspace(K_t2 * 0.6, K_t2 * 1.4, 300)
        
        greeks_conf = [
            ("Prix", bsm_price),
            ("Delta (Δ)", bsm_delta),
            ("Gamma (Γ)", bsm_gamma),
            ("Theta 1D (Θ)", bsm_theta),
            ("Vega (ν)", bsm_vega),
            ("Rho (ρ)", bsm_rho)
        ]
        
        fig2 = make_subplots(rows=2, cols=3, subplot_titles=[c[0] for c in greeks_conf])
        
        # Color palette for 6 maturities
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
        for idx, (title, func) in enumerate(greeks_conf):
            r_idx = (idx // 3) + 1
            c_idx = (idx % 3) + 1
            ot = otype_t2.lower()
            
            for i, days in enumerate(maturities):
                T = max(days, 0.001) / 365.0
                label = f"{days:.0f} jours" if days < 365 else "1 An"
                color = colors[i % len(colors)] if mode_t2 == "Comparaison Maturités" else '#1f77b4'
                show_lgnd = True if idx == 0 else False
                
                # Some funcs don't take option_type
                if func in [bsm_gamma, bsm_vega]: 
                    y_vals = func(S_range_t2, K_t2, T, r_t2, vol_t2)
                else:
                    y_vals = func(S_range_t2, K_t2, T, r_t2, vol_t2, ot)
                    
                fig2.add_trace(
                    go.Scatter(x=S_range_t2, y=y_vals, mode='lines', line=dict(color=color, width=2.5), name=label, showlegend=show_lgnd),
                    row=r_idx, col=c_idx
                )
            
            fig2.add_vline(x=K_t2, line_dash="dot", line_color="gray", line_width=1, row=r_idx, col=c_idx)
            
            if "Theta" in title or "Rho" in title:
                fig2.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1, opacity=0.5, row=r_idx, col=c_idx)
        
        fig2.update_layout(
            height=650, 
            template="streamlit",
            margin=dict(t=40, b=20, l=20, r=20),
            hovermode="x unified"
        )
        st.plotly_chart(fig2, use_container_width=True)
