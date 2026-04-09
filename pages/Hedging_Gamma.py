import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Hedging & Gamma Scalping", layout="wide")

add_header_links()

st.title("⚖️ Hedging & Gamma Scalping")
st.markdown("Simulateurs interactifs de couverture dynamique (Delta-Neutral) et monétisation du Gamma.")
st.markdown("---")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?
Cette page se concentre sur **l'application pratique** des Grecques : la couverture de portefeuille (Hedging) et le trading de volatilité (Gamma Scalping).

#### 1️⃣ Portefeuilles Delta-Neutres (4 Cadrans)
Affiche le Profit/Loss total de portefeuilles immunisés contre les petits mouvements du marché. L'option est couverte par la quantité exacte d'actions inverses (le Delta). On y voit l'effet purement convexe du Gamma.

#### 2️⃣ Simulateur de Gamma Scalping
Monétisez concrètement les grands mouvements de marché. 
- **Principe :** Un *Long Straddle* coûte tous les jours à cause du temps (Theta). Mais à chaque fois que le marché bouge, vous gagnez de l'argent grâce au Gamma en revendant l'excédent de couverture. 
- **Interactif :** Vous pouvez simuler les mouvements quotidiens du Spot (dS) et observer le P&L exact jour par jour !

#### 3️⃣ Convexité et Risque de Gap
Visualise mathématiquement "l'erreur de couverture". La couverture (Delta) n'est qu'une ligne tangente statique, tandis que l'option est une courbe complexe (Gamma). Cet onglet met en lumière la zone d'écart qui profite à l'acheteur d'options.
""")
st.markdown("---")

st.sidebar.header("Navigation Rapide")
add_sidebar_links()

# =========================================================
# BSM MATH & FORMULAS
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
        ans = (term1 - term2)
    else:
        term2 = r * K * np.exp(-r * T_safe) * norm.cdf(-d2)
        ans = (term1 + term2)
    return np.where(T <= 1e-8, 0.0, ans)


# =========================================================
# TABS LOGIC
# =========================================================
tab1, tab2, tab3 = st.tabs(["1️⃣ Portefeuilles Delta-Neutres", "2️⃣ Simulateur Gamma Scalping", "3️⃣ Risque de Gap & Convexité"])

# ---------------------------------------------------------
# TAB 1: DELTA NEUTRAL PORTFOLIOS
# ---------------------------------------------------------
with tab1:
    st.subheader("Delta-Neutral Portfolios (4 Cadrans)")
    col1_1, col1_2 = st.columns([1, 4])
    
    with col1_1:
        st.markdown("**Couverture Initiale**")
        S0_t1 = st.number_input("Point de Couverture (S0)", value=100.0, step=1.0)
        K_t1 = st.number_input("Strike (K)", value=100.0, step=1.0, key="k1")
        T_t1 = st.slider("Maturité (Années)", 0.01, 2.0, 0.50, step=0.01, key="t1")
        r_t1 = st.slider("Taux (r)", 0.0, 0.15, 0.02, step=0.01, key="r1")
        vol_t1 = st.slider("Volatilité (σ)", 0.01, 1.0, 0.20, step=0.01, key="vol1")
        
    with col1_2:
        S_range_t1 = np.linspace(S0_t1 * 0.7, S0_t1 * 1.3, 200)
        configs = [
            (1, 1, 'call', 1,  'Long Call (Hedged)'),
            (1, 2, 'put',  1,  'Long Put (Hedged)'),
            (2, 1, 'call', -1, 'Short Call (Hedged)'),
            (2, 2, 'put',  -1, 'Short Put (Hedged)')
        ]
        
        fig1 = make_subplots(rows=2, cols=2, subplot_titles=[c[4] for c in configs], shared_xaxes=True)
        
        for row, col, otype, side, title in configs:
            p0 = bsm_price(S0_t1, K_t1, T_t1, r_t1, vol_t1, otype)
            d0 = bsm_delta(S0_t1, K_t1, T_t1, r_t1, vol_t1, otype)
            
            option_prices = np.array([bsm_price(s, K_t1, T_t1, r_t1, vol_t1, otype) for s in S_range_t1])
            option_pnl = side * (option_prices - p0)
            hedge_pnl = side * (-d0 * (S_range_t1 - S0_t1))
            total_pnl = option_pnl + hedge_pnl
            
            show_lgnd = True if (row==1 and col==1) else False
            fig1.add_trace(go.Scatter(x=S_range_t1, y=total_pnl, mode='lines', line=dict(color='#9467bd', width=3), name='Portefeuille Global', showlegend=show_lgnd), row=row, col=col)
            fig1.add_trace(go.Scatter(x=S_range_t1, y=option_pnl, mode='lines', line=dict(color='#1f77b4', dash='dash', width=2), opacity=0.6, name="P&L Option", showlegend=show_lgnd), row=row, col=col)
            fig1.add_trace(go.Scatter(x=S_range_t1, y=hedge_pnl, mode='lines', line=dict(color='#d62728', dash='dash', width=2), opacity=0.6, name="P&L Hedge", showlegend=show_lgnd), row=row, col=col)
            
            fig1.add_vline(x=S0_t1, line_dash="dot", line_color="gray", row=row, col=col)
            fig1.add_hline(y=0, line_color="white", opacity=0.3, row=row, col=col)
            
        fig1.update_layout(height=600, template="streamlit", hovermode="x unified", margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig1, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: GAMMA SCALPING TABLE
# ---------------------------------------------------------
with tab2:
    st.subheader("Simulateur de Gamma Scalping (Long Straddle ATM)")
    st.markdown("Entrez vos scénarios de mouvements quotidiens de marché dans le tableau. Observez comment la force du Gamma bat l'érosion du Theta !")
    
    col2_1, col2_2 = st.columns([1, 2])
    
    with col2_1:
        st.markdown("**Paramètres du Straddle**")
        S0_t2 = st.number_input("Spot Initial (S0 & K)", value=100.0, step=1.0, key="s0_t2")
        T0_t2 = st.slider("Jours avant Maturité", 10, 365, 30, step=1, key="t0_t2")
        vol_t2 = st.slider("Volatilité (σ)", 0.05, 1.0, 0.20, step=0.01, key="v_t2")
        
        st.markdown("---")
        st.markdown("**Éditez les mouvements (dS)**")
        default_moves = pd.DataFrame({'Jour': range(1, 11), 'Move (dS)': [0.0, 1.2, -0.4, -2.5, 0.5, 3.0, -0.2, -1.5, 1.0, 0.0]})
        edited_moves = st.data_editor(default_moves, hide_index=True, use_container_width=True)
        
    with col2_2:
        dt = 1.0 / 365.0
        r_t2 = 0.0  # Kept 0 to purely study Gamma vs Theta tradeoff
        
        results = []
        S = S0_t2
        K = S0_t2
        T = T0_t2 / 365.0
        
        for index, row in edited_moves.iterrows():
            move = row['Move (dS)']
            S_new = S + move
            
            gamma_call = bsm_gamma(S, K, T, r_t2, vol_t2)
            straddle_gamma = gamma_call * 2
            
            theta_call = bsm_theta(S, K, T, r_t2, vol_t2, 'call')
            theta_put = bsm_theta(S, K, T, r_t2, vol_t2, 'put')
            straddle_theta = theta_call + theta_put
            
            daily_theta = straddle_theta * dt
            gamma_pnl_approx = 0.5 * straddle_gamma * (move ** 2)
            
            V_old = bsm_price(S, K, T, r_t2, vol_t2, 'call') + bsm_price(S, K, T, r_t2, vol_t2, 'put')
            delta_old = bsm_delta(S, K, T, r_t2, vol_t2, 'call') + bsm_delta(S, K, T, r_t2, vol_t2, 'put')
            
            T_new = max(T - dt, 0.0001)
            V_new = bsm_price(S_new, K, T_new, r_t2, vol_t2, 'call') + bsm_price(S_new, K, T_new, r_t2, vol_t2, 'put')
            
            exact_pnl = (V_new - V_old) - delta_old * move
            
            results.append({
                'Jour': int(row['Jour']),
                'Spot Final': round(S_new, 2),
                'Move (dS)': round(move, 2),
                'Gamma P&L Approx': round(gamma_pnl_approx, 4),
                'Theta Decay Approx': round(daily_theta, 4),
                'Net P&L (Exact BSM)': round(exact_pnl, 4)
            })
            
            S = S_new
            T = T_new
        
        df_res = pd.DataFrame(results)
        df_res['Cumul P&L'] = df_res['Net P&L (Exact BSM)'].cumsum().round(4)
        
        st.dataframe(df_res, use_container_width=True, hide_index=True)
        
        fig2 = make_subplots(specs=[[{"secondary_y": True}]])
        fig2.add_trace(go.Bar(x=df_res['Jour'], y=df_res['Net P&L (Exact BSM)'], name="P&L Journalier", marker_color=np.where(df_res['Net P&L (Exact BSM)']>0, '#2ecc71', '#e74c3c')), secondary_y=False)
        fig2.add_trace(go.Scatter(x=df_res['Jour'], y=df_res['Cumul P&L'], mode='lines+markers', name="P&L Cumulé", line=dict(color='#f39c12', width=3)), secondary_y=True)
        
        fig2.update_layout(title="Dynamique des Gains du Re-Hedging", xaxis_title="Jour de Simulation", template="streamlit", hovermode="x unified", margin=dict(t=40, b=20, l=20, r=20), height=350)
        st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: GAP RISK & CONVEXITY
# ---------------------------------------------------------
with tab3:
    st.subheader("Écart Prime vs Hedging (Convexité)")
    
    col3_1, col3_2 = st.columns([1, 3])
    with col3_1:
        st.markdown("**Point d'ancrage**")
        S0_t3 = st.number_input("Point de Couverture (S0)", value=100.0, step=1.0, key="s0_t3")
        K_t3 = st.number_input("Strike (K)", value=100.0, step=1.0, key="k_t3")
        T_t3 = st.slider("Maturité (Années)", 0.01, 2.0, 0.50, step=0.01, key="t3_slider")
        r_t3 = st.slider("Taux (r)", 0.0, 0.15, 0.05, step=0.01, key="r3_slider")
        vol_t3 = st.slider("Volatilité (σ)", 0.01, 1.0, 0.20, step=0.01, key="vol3_slider")
        
    with col3_2:
        S_range_t3 = np.linspace(S0_t3 * 0.7, S0_t3 * 1.3, 200)
        
        c0 = bsm_price(S0_t3, K_t3, T_t3, r_t3, vol_t3, 'call')
        delta0 = bsm_delta(S0_t3, K_t3, T_t3, r_t3, vol_t3, 'call')
        
        option_prices = np.array([bsm_price(s, K_t3, T_t3, r_t3, vol_t3, 'call') for s in S_range_t3])
        hedge_prices = c0 + delta0 * (S_range_t3 - S0_t3)
        
        deltas = np.array([bsm_delta(s, K_t3, T_t3, r_t3, vol_t3, 'call') for s in S_range_t3])
        gammas = np.array([bsm_gamma(s, K_t3, T_t3, r_t3, vol_t3) for s in S_range_t3])
        
        fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7, 0.3], specs=[[{"secondary_y": False}], [{"secondary_y": True}]])
        
        # Top subplot: Price vs Hedge
        fig3.add_trace(go.Scatter(x=S_range_t3, y=option_prices, mode='lines', line=dict(color='#084594', width=3), name="Prime d'Option (BSM)"), row=1, col=1)
        fig3.add_trace(go.Scatter(x=S_range_t3, y=hedge_prices, mode='lines', line=dict(color='#d62728', dash='dash', width=2), name="Couverture Delta (Tangente)"), row=1, col=1)
        
        # Shaded area between curves
        fig3.add_trace(go.Scatter(x=np.concatenate([S_range_t3, S_range_t3[::-1]]),
                                  y=np.concatenate([hedge_prices, option_prices[::-1]]),
                                  fill='toself', fillcolor='rgba(66, 146, 198, 0.3)', line=dict(color='rgba(255,255,255,0)'),
                                  name="Écart (Valeur de la Convexité)"), row=1, col=1)
        
        # Bottom subplot: Greeks Profile
        fig3.add_trace(go.Scatter(x=S_range_t3, y=deltas, mode='lines', line=dict(color='#2ca02c', width=2), name="Delta (Δ)"), row=2, col=1, secondary_y=False)
        fig3.add_trace(go.Scatter(x=S_range_t3, y=gammas, mode='lines', line=dict(color='#ff7f0e', dash='dot', width=2), name="Gamma (Γ)"), row=2, col=1, secondary_y=True)
        
        fig3.add_vline(x=S0_t3, line_dash="dot", line_color="gray", row=1, col=1)
        fig3.add_vline(x=S0_t3, line_dash="dot", line_color="gray", row=2, col=1)
        
        fig3.update_layout(height=700, template="streamlit", hovermode="x unified", margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig3, use_container_width=True)
