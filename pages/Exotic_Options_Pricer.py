import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Exotic Options Pricer", layout="wide")
add_header_links()

st.title("🧪 Pricer d'Options Exotiques (Monte Carlo Custom)")
st.markdown("Pricez et analysez des options Vanilles, Asiatiques, Barrières ou Dérivés complexes en tapant directement votre fonction de **Payoff en Python**.")

st.info("👈 Entrez vos paramètres dans la barre latérale et cliquez sur 'Lancer le Pricer' pour voir les résultats. N'oubliez pas de faire défiler la barre latérale vers le bas pour accéder à tous les réglages.")

st.markdown("---")

add_sidebar_links()

# =========================================================
# TEMPLATES DE PAYOFFS
# =========================================================
PAYOFF_TEMPLATES = {
    "Call Vanille": "payoff = np.maximum(S_T - K, 0)",
    "Put Vanille": "payoff = np.maximum(K - S_T, 0)",
    "Call Asiatique (Moyenne arithmétique)": """# L'option verse la différence entre la moyenne de la trajectoire et le strike
S_mean = np.mean(S, axis=1)
payoff = np.maximum(S_mean - K, 0)""",
    "Call Barrière (Up-and-Out)": """# Si le spot casse la barrière H à la hausse, l'option meurt et vaut 0
max_S = np.max(S, axis=1)
payoff = np.where(max_S >= H, 0, np.maximum(S_T - K, 0))""",
    "Put Barrière (Down-and-In)": """# L'option s'active uniquement si le spot touche H à la baisse
min_S = np.min(S, axis=1)
payoff = np.where(min_S <= H, np.maximum(K - S_T, 0), 0)""",
    "Call Lookback (Floating Strike)": """# Permet d'acheter virtuellement au point le plus bas de la trajectoire
min_S = np.min(S, axis=1)
payoff = np.maximum(S_T - min_S, 0)""",
    "Option Binaire / Digitale (Cash-or-Nothing)": """# Paye 100 fixes si le sous-jacent finit ITM
payoff = np.where(S_T > K, 100, 0)""",
    "Contrat Forward / Future": """# Payoff linéaire symétrique
payoff = S_T - K"""
}

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header("⚙️ Configuration (Sous-jacent)")

col_s1, col_s2 = st.sidebar.columns(2)
S0 = col_s1.number_input("Spot Price ($S_0$)", value=100.0, step=1.0)
K = col_s2.number_input("Strike ($K$)", value=100.0, step=1.0)

H = st.sidebar.number_input("Niveau de Barrière ($H$) - Optionnel", value=120.0, step=1.0)

col_r1, col_r2 = st.sidebar.columns(2)
r = col_r1.number_input("Taux sans risque ($r$)", value=0.05, step=0.01, format="%.4f")
q = col_r2.number_input("Dividendes ($q$)", value=0.00, step=0.01, format="%.4f")

sigma = st.sidebar.number_input("Volatilité Implicite ($\sigma$)", value=0.20, step=0.01)
T = st.sidebar.number_input("Maturité ($T$ en années)", value=1.0, step=0.1)

st.sidebar.header("🎲 Paramètres Monte Carlo")
M_paths = st.sidebar.selectbox("Nombre de chemins", [10000, 25000, 50000, 100000], index=1)
N_steps = st.sidebar.selectbox("Pas de temps (Observation)", [50, 100, 252, 500], index=2, help="252 équivaut à un fixing quotidien pour une option d'1 an.")

run_button = st.sidebar.button("🚀 Lancer le Pricer", type="primary")

# =========================================================
# MAIN APP LOGIC
# =========================================================

st.subheader("💻 Rédigez votre Payoff")

template_choice = st.selectbox("Choisir un modèle pré-existant :", list(PAYOFF_TEMPLATES.keys()))

user_code = st.text_area(
    "Code Numpy exécutable", 
    value=PAYOFF_TEMPLATES[template_choice], 
    height=100,
    help="Utilisez les variables `S` (Matrice M x N des chemins), `S_T` (Prix finaux), `K`, `H`, `np`."
)

st.info("Variables disponibles dans votre code : `S` (toute la trajectoire), `S_T` (prix terminaux), `S0`, `K`, `H`, `r`, `T`, `np`.")

# --- Monte Carlo Core Engine ---
def process_monte_carlo(S0_val, seed=42):
    np.random.seed(seed)
    dt = T / N_steps
    Z = np.random.standard_normal((M_paths, N_steps))
    
    # Construction des chemins GBM
    paths = np.zeros((M_paths, N_steps + 1))
    paths[:, 0] = S0_val
    for t in range(1, N_steps + 1):
        paths[:, t] = paths[:, t-1] * np.exp((r - q - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z[:, t-1])
    
    S_T = paths[:, -1]
    
    # Environnement sécurisé pour exec()
    local_env = {
        'S': paths,
        'S_T': S_T,
        'S0': S0_val,
        'K': K,
        'H': H,
        'r': r,
        'T': T,
        'np': np
    }
    
    try:
        exec(user_code, {}, local_env)
        if 'payoff' not in local_env:
            return None, paths, "La variable 'payoff' n'a pas été assignée dans votre code."
        payoffs = local_env['payoff']
        if isinstance(payoffs, (int, float)):
            payoffs = np.full(M_paths, payoffs)
        return payoffs, paths, None
    except Exception as e:
        return None, paths, str(e)

if run_button or 'mc_results' in st.session_state:
    with st.spinner("Génération des trajectoires et évaluation du Payoff..."):
        # 1. Base run for Price
        payoffs, paths, error_msg = process_monte_carlo(S0, seed=42)
        
        if error_msg:
            st.error(f"❌ Erreur d'exécution Python dans votre Payoff :\n\n{error_msg}")
        else:
            # 2. Bump run for Delta (Finite difference, maintaining the same seed)
            bump = S0 * 0.01
            payoffs_bump, _, _ = process_monte_carlo(S0 + bump, seed=42)
            
            # --- Mathematics ---
            df = np.exp(-r * T)
            price = df * np.mean(payoffs)
            price_bump = df * np.mean(payoffs_bump)
            
            mc_std_err = df * np.std(payoffs) / np.sqrt(M_paths)
            true_delta = (price_bump - price) / bump
            
            # Save state
            st.session_state['mc_results'] = True
            
            # --- UI Display ---
            st.markdown("---")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Just Price (Monte Carlo)", f"${price:.3f}")
            col2.metric("True Delta (Bump & Revalue)", f"{true_delta:.3f}")
            col3.metric("Erreur Standard (95%)", f"± {1.96 * mc_std_err:.3f}")
            
            zero_prob = np.mean(payoffs == 0)
            col4.metric("Probabilité Payoff = 0", f"{zero_prob:.1%}")
            
            # =========================================================
            # GRAPHS
            # =========================================================
            tab_paths, tab_hist = st.tabs(["🌪️ Trajectoires (Sample)", "📊 Distribution du Payoff"])
            
            with tab_paths:
                st.subheader(f"Échantillon de Trajectoires ({min(100, M_paths)} chemins)")
                fig_paths = go.Figure()
                
                sample_paths = paths[:min(100, M_paths)]
                for i in range(len(sample_paths)):
                    fig_paths.add_trace(go.Scatter(y=sample_paths[i], mode='lines', line=dict(width=1), opacity=0.3, showlegend=False))
                
                # Guidelines
                fig_paths.add_hline(y=S0, line_dash="solid", line_color="white", annotation_text="Spot S0", annotation_position="top left")
                if "S_T - K" in user_code or "K - S_T" in user_code or K > 0:
                    fig_paths.add_hline(y=K, line_dash="dot", line_color="#32cd32", annotation_text="Strike K")
                if "H" in user_code:
                    fig_paths.add_hline(y=H, line_dash="dash", line_color="#ff4500", annotation_text="Barrière H")
                    
                fig_paths.update_layout(
                    height=500,
                    xaxis_title="Pas de temps observés (N)",
                    yaxis_title="Prix du Sous-jacent",
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig_paths, use_container_width=True)
                
            with tab_hist:
                st.subheader("Distribution des Payoffs à Maturité")
                fig_hist = px.histogram(
                    x=payoffs, 
                    nbins=50, 
                    title="Fréq. Montants perçus (Payoff T)",
                    labels={'x': "Payoff Value", 'y': "Fréquence"}
                )
                fig_hist.add_vline(x=np.mean(payoffs), line_dash="dash", line_color="red", annotation_text="E[Payoff]")
                
                fig_hist.update_layout(
                    height=500,
                    margin=dict(l=20, r=20, t=40, b=20),
                    bargap=0.05
                )
                st.plotly_chart(fig_hist, use_container_width=True)
