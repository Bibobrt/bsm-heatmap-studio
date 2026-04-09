import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Options 3D Surfaces", layout="wide")

add_header_links()

st.title("🌐 Surfaces 3D : Volatilité, Densité & Grecques")
st.markdown("Explorez interactivement les modélisations tridimensionnelles du modèle Black-Scholes.")
st.markdown("---")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?

Cette page exploite la technologie **Plotly 3D** pour modéliser visuellement dans l'espace S (Spot) vs T (Temps) des concepts mathématiques majeurs pour les traders d'options. 

Contrairement aux vues 2D (qui sont de simples coupes), une Surface 3D permet de comprendre la topologie complète d'une dérivée :
- **Onglet 1 : Volatility Surface.** Affiche le "Smile et "Skew" de volatilité combiné avec sa "Term Structure" (déclin dans le temps).
- **Onglet 2 : Probability Density Surface.** Trace l'évolution de la cloche de Gauss induite par le Mouvement Brownien Géométrique. À mesure que les options expirent, l'entonnoir se resserre.
- **Onglet 3 : Matrice 3D des Grecques.** Tableau de bord monumental affichant comment le Prix, Delta, Gamma, Theta, Vega et Rho se déforment lorsque le Temps et le Prix du sous-jacent varient simultanément. 

> 💡 **Conseil d'utilisation :** Sur toutes ces vues, vous pouvez maintenir la **souris ou le doigt (+ clic gauche)** enfoncé pour faire pivoter le cube dans tous les sens et le voir sous votre angle préféré.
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

def normal_pdf(x):
    return (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x**2)


# =========================================================
# TABS LOGIC
# =========================================================
tab1, tab2, tab3 = st.tabs(["1️⃣ Surface de Volatilité", "2️⃣ Densité de Probabilité", "3️⃣ Matrice 3D des Grecques"])

# ---------------------------------------------------------
# TAB 1: VOLATILITY SURFACE
# ---------------------------------------------------------
with tab1:
    st.subheader("Quantitative Volatility Surface (Smile & Term Structure)")
    st.markdown("Cette surface **synthétique** modélise la structure empirique typique d'un marché d'options. Jouez avec les curseurs pour comprendre comment chaque paramètre déforme la nappe de volatilité implicite.")
    
    col1_1, col1_2 = st.columns([1, 4])
    
    with col1_1:
        st.markdown("**Paramètres de la Nappe**")
        base_vol = st.slider("Vol de base (ATM)", 0.05, 0.60, 0.20, step=0.01, key="bv", help="Volatilité implicite At-The-Money de référence.")
        smile_coeff = st.slider("Force du Smile", 0.0, 5.0, 1.0, step=0.1, key="sc", help="Plus c'est élevé, plus les ailes OTM/ITM sont relevées.")
        skew_coeff = st.slider("Intensité du Skew", 0.0, 5.0, 1.0, step=0.1, key="sk", help="Asymétrie gauche/droite. Typiquement le Put OTM coûte plus cher (Skew négatif).")
        term_decay = st.slider("Déclin Term Structure", 0.0, 1.0, 0.50, step=0.05, key="td", help="Amplifie la vol sur les maturités courtes et l'écrase sur les longues.")
        term_speed = st.slider("Vitesse d'aplatissement", 0.01, 0.50, 0.10, step=0.01, key="ts", help="Contrôle la rapidité du déclin de la Term Structure.")
        
        st.markdown("---")
        st.info("💡 **Smile** : Courbure symétrique en U due au risque de queue.\n\n**Skew** : Pente asymétrique (les Puts OTM coûtent plus cher car le marché craindra toujours crashs et gaps baissiers).\n\n**Term Structure** : La vol court-terme est plus volatile que la vol long-terme.")
    
    with col1_2:
        strikes = np.linspace(-300, 300, 50)
        expiries = np.linspace(0.1, 30, 50)
        S_grid, E_grid = np.meshgrid(strikes, expiries)
        
        def simulate_vol(strike, expiry, bv, sc, skc, td, ts):
            smile_strength = sc * 0.0000008 / (np.sqrt(expiry))
            smile = smile_strength * (strike**2)
            skew = -skc * 0.0001 * strike / (expiry**0.3)
            term = 1.0 + td * np.exp(-ts * expiry)
            return (bv + smile + skew) * term
        
        Z_vol = np.vectorize(simulate_vol)(S_grid, E_grid, base_vol, smile_coeff, skew_coeff, term_decay, term_speed)

        fig1 = go.Figure(data=[go.Surface(z=Z_vol, x=strikes, y=expiries, colorscale='turbo')])
        
        fig1.update_layout(
            scene=dict(
                xaxis_title='Strike (points vs ATM)',
                yaxis_title='Maturité (Années)',
                zaxis_title='Volatilité Implicite',
                camera=dict(eye=dict(x=-1.6, y=-1.6, z=1.2))
            ),
            height=700, 
            template="streamlit", 
            margin=dict(l=0, r=0, b=0, t=10)
        )
        st.plotly_chart(fig1, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: PROBABILITY DENSITY
# ---------------------------------------------------------
with tab2:
    st.subheader("Surface de Densité de Probabilité : $n'(d_1)$ et $n'(d_2)$")
    st.markdown(r"Le prix d'une option repose sur la valeur marginale des probabilités. Plus on avance dans le temps ($T \rightarrow \infty$), plus la cloche de probabilités du Mouvement Brownien Géométrique s'aplatit et s'étale.")
    
    col2_1, col2_2 = st.columns([1, 4])
    
    with col2_1:
        st.markdown("**Paramètres BSM**")
        K_t2 = st.number_input("Strike (K)", value=100.0, step=1.0, key="k_t2")
        r_t2 = st.slider("Taux de rentabilité (r)", 0.0, 0.15, 0.05, step=0.01, key="r_t2")
        vol_t2 = st.slider("Volatilité (σ)", 0.01, 1.0, 0.20, step=0.01, key="v_t2")
        
    with col2_2:
        S_range_t2 = np.linspace(K_t2*0.5, K_t2*1.5, 60)
        T_range_t2 = np.linspace(0.01, 2.0, 60)
        S_g, T_g = np.meshgrid(S_range_t2, T_range_t2)
        
        def calc_n_d1(s, t, K, r, vol):
            d1, _, _, _ = d1_d2(s, K, t, r, vol)
            return normal_pdf(d1)

        def calc_n_d2(s, t, K, r, vol):
            _, d2, _, _ = d1_d2(s, K, t, r, vol)
            return normal_pdf(d2)

        Z_nd1 = np.vectorize(calc_n_d1)(S_g, T_g, K_t2, r_t2, vol_t2)
        Z_nd2 = np.vectorize(calc_n_d2)(S_g, T_g, K_t2, r_t2, vol_t2)
        
        fig2 = make_subplots(
            rows=1, cols=2, 
            specs=[[{'type': 'surface'}, {'type': 'surface'}]], 
            subplot_titles=(r"Densité de probabilité d1", r"Densité de probabilité d2")
        )
        
        fig2.add_trace(go.Surface(z=Z_nd1, x=S_range_t2, y=T_range_t2, colorscale='viridis', showscale=False), row=1, col=1)
        fig2.add_trace(go.Surface(z=Z_nd2, x=S_range_t2, y=T_range_t2, colorscale='magma', showscale=False), row=1, col=2)
        
        # Configure scenes
        for i in [1, 2]:
            scene_name = f'scene{i}' if i > 1 else 'scene'
            fig2['layout'][scene_name] = dict(
                xaxis_title='Spot (S)',
                yaxis_title='Maturité (T)',
                zaxis_title='Densité',
                camera=dict(eye=dict(x=-1.5, y=-1.5, z=1.2))
            )
            
        fig2.update_layout(height=650, template="streamlit", margin=dict(l=0, r=0, b=0, t=50))
        st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: 3D GREEKS MATRIX
# ---------------------------------------------------------
with tab3:
    st.subheader("Matrice 3D Complète des Grecques")
    st.markdown(r"Pivotez les cubes pour observer comment la courbure Gamma devient un 'mur' à l'expiration ($T \rightarrow 0$), comment le Theta forme un gouffre, et comment le Delta devient purement binaire (en marche d'escalier).")
    
    col3_1, col3_2 = st.columns([1, 5])
    
    with col3_1:
        st.markdown("**Paramètres**")
        K_t3 = st.number_input("Strike (K)", value=100.0, step=1.0, key="k_t3")
        r_t3 = st.slider("Taux", 0.0, 0.15, 0.05, step=0.01, key="r_t3")
        vol_t3 = st.slider("Vol", 0.01, 1.0, 0.20, step=0.01, key="v_t3")
        otype_t3 = st.radio("Option", ["Call", "Put"])
        
    with col3_2:
        S_arr_t3 = np.linspace(K_t3*0.6, K_t3*1.4, 40)
        T_arr_t3 = np.linspace(0.01, 1.0, 40)
        S_3d, T_3d = np.meshgrid(S_arr_t3, T_arr_t3)
        
        ot = otype_t3.lower()
        Price = bsm_price(S_3d, K_t3, T_3d, r_t3, vol_t3, ot)
        Delta = bsm_delta(S_3d, K_t3, T_3d, r_t3, vol_t3, ot)
        Gamma = bsm_gamma(S_3d, K_t3, T_3d, r_t3, vol_t3)
        Theta = bsm_theta(S_3d, K_t3, T_3d, r_t3, vol_t3, ot)
        Vega = bsm_vega(S_3d, K_t3, T_3d, r_t3, vol_t3)
        Rho = bsm_rho(S_3d, K_t3, T_3d, r_t3, vol_t3, ot)

        # Individual figures in a 2x3 grid using st.columns
        greeks_config = [
            ("Prix", Price, 'viridis'),
            ("Delta (Δ)", Delta, 'rdbu'),
            ("Gamma (Γ)", Gamma, 'magma'),
            ("Theta (Θ)", Theta, 'inferno'),
            ("Vega (ν)", Vega, 'plasma'),
            ("Rho (ρ)", Rho, 'cividis')
        ]
        
        # Row 1
        row1_cols = st.columns(3)
        for i, (title, z_data, cmap) in enumerate(greeks_config[:3]):
            with row1_cols[i]:
                fig = go.Figure(data=[go.Surface(z=z_data, x=S_arr_t3, y=T_arr_t3, colorscale=cmap, showscale=False)])
                fig.update_layout(
                    title=dict(text=title, x=0.5),
                    scene=dict(xaxis_title='Spot S', yaxis_title='Mat T', zaxis_title='',
                               camera=dict(eye=dict(x=-1.5, y=-1.5, z=1.0))),
                    height=400, template="streamlit", margin=dict(l=0, r=0, b=0, t=30)
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Row 2
        row2_cols = st.columns(3)
        for i, (title, z_data, cmap) in enumerate(greeks_config[3:]):
            with row2_cols[i]:
                fig = go.Figure(data=[go.Surface(z=z_data, x=S_arr_t3, y=T_arr_t3, colorscale=cmap, showscale=False)])
                fig.update_layout(
                    title=dict(text=title, x=0.5),
                    scene=dict(xaxis_title='Spot S', yaxis_title='Mat T', zaxis_title='',
                               camera=dict(eye=dict(x=-1.5, y=-1.5, z=1.0))),
                    height=400, template="streamlit", margin=dict(l=0, r=0, b=0, t=30)
                )
                st.plotly_chart(fig, use_container_width=True)
