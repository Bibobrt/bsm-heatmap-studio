import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
import scipy.optimize as opt
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Strategy Builder", layout="wide")

add_header_links()

st.title("🧩 Strategy Builder : Simulateur de Portefeuille d'Options")
st.markdown("Construisez votre stratégie multi-legs et visualisez le P&L combiné instantanément.")
st.markdown("---")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?

Cet outil vous permet de **construire librement** un portefeuille d'options et de spot, puis de visualiser son profil de rendement (P&L).

#### Comment l'utiliser ?
1. **Ajoutez des lignes** dans le tableau ci-dessous. Chaque ligne représente un "leg" de votre stratégie.
2. **Configurez chaque leg** : Achat/Vente, quantité, type (Call/Put/Spot), strike, maturité, volatilité, taux, dividendes.
3. **Visualisez** : L'outil génère automatiquement :
   - Un graphique **par leg individuel** montrant le P&L à maturité (courbe angulaire) et le P&L instantané à T=0 (courbe lisse).
   - Un graphique **combiné** montrant le résultat net du portefeuille complet.

#### Exemples de stratégies classiques :
- **Straddle** : Achat 1 Call ATM + Achat 1 Put ATM (même strike, même matu)
- **Bull Call Spread** : Achat 1 Call K1 + Vente 1 Call K2 (K2 > K1)
- **Iron Condor** : Vente 1 Put K1 + Achat 1 Put K2 + Vente 1 Call K3 + Achat 1 Call K4
- **Covered Call** : Achat 1 Spot + Vente 1 Call OTM
""")
st.markdown("---")

st.sidebar.header("Navigation Rapide")
add_sidebar_links()

# =========================================================
# BSM MATH (with dividends q)
# =========================================================
def d1_d2(S, K, T, r, q, sigma):
    T_safe = np.maximum(T, 1e-8)
    sigma_safe = np.maximum(sigma, 1e-8)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma_safe**2) * T_safe) / (sigma_safe * np.sqrt(T_safe))
    d2 = d1 - sigma_safe * np.sqrt(T_safe)
    return d1, d2, T_safe

def bsm_price(S, K, T, r, q, sigma, option_type='call'):
    d1, d2, T_safe = d1_d2(S, K, T, r, q, sigma)
    if option_type == 'call':
        intrinsic = np.maximum(S - K, 0.0)
        price = S * np.exp(-q * T_safe) * norm.cdf(d1) - K * np.exp(-r * T_safe) * norm.cdf(d2)
    else:
        intrinsic = np.maximum(K - S, 0.0)
        price = K * np.exp(-r * T_safe) * norm.cdf(-d2) - S * np.exp(-q * T_safe) * norm.cdf(-d1)
    return np.where(T <= 1e-8, intrinsic, price)

def bsm_delta(S, K, T, r, q, sigma, option_type='call'):
    d1, _, T_safe = d1_d2(S, K, T, r, q, sigma)
    if option_type == 'call':
        return np.exp(-q * T_safe) * norm.cdf(d1)
    else:
        return np.exp(-q * T_safe) * (norm.cdf(d1) - 1.0)

def bsm_gamma(S, K, T, r, q, sigma):
    d1, _, T_safe = d1_d2(S, K, T, r, q, sigma)
    sigma_safe = np.maximum(sigma, 1e-8)
    nd1 = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * d1**2)
    return np.exp(-q * T_safe) * nd1 / (S * sigma_safe * np.sqrt(T_safe))

def bsm_theta(S, K, T, r, q, sigma, option_type='call'):
    d1, d2, T_safe = d1_d2(S, K, T, r, q, sigma)
    sigma_safe = np.maximum(sigma, 1e-8)
    nd1 = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * d1**2)
    term1 = - (S * np.exp(-q * T_safe) * nd1 * sigma_safe) / (2 * np.sqrt(T_safe))
    if option_type == 'call':
        ans = term1 + q * S * np.exp(-q * T_safe) * norm.cdf(d1) - r * K * np.exp(-r * T_safe) * norm.cdf(d2)
    else:
        ans = term1 - q * S * np.exp(-q * T_safe) * norm.cdf(-d1) + r * K * np.exp(-r * T_safe) * norm.cdf(-d2)
    return ans / 365.0

def bsm_vega(S, K, T, r, q, sigma):
    d1, _, T_safe = d1_d2(S, K, T, r, q, sigma)
    nd1 = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * d1**2)
    return S * np.exp(-q * T_safe) * nd1 * np.sqrt(T_safe) / 100.0


# =========================================================
# STRATEGY INPUT
# =========================================================
st.subheader("📋 Définition de la Stratégie")

S0 = st.number_input("📍 Spot Actuel (S₀ = Forward)", value=50.0, step=1.0, key="S0_input", help="Le prix actuel du sous-jacent. Le P&L instantané passe par 0 exactement à ce niveau.")

# Use proper session_state keys tied directly to the st.number_input widgets below to fix the refresh bug!
if 'S1_input' not in st.session_state:
    st.session_state.S1_input = float(S0)
if 'days_input' not in st.session_state:
    st.session_state.days_input = 0

current_S1 = st.session_state.S1_input
current_days = st.session_state.days_input

# Session state for legs
if 'legs' not in st.session_state:
    st.session_state.legs = [
        {'side': 'Achat', 'qty': 1, 'type': 'Spot', 'strike': 50.0, 'matu_days': 90, 'vol': 0.20, 'r': 0.00, 'q': 0.0},
        {'side': 'Achat', 'qty': 1, 'type': 'Put',  'strike': 50.0, 'matu_days': 90, 'vol': 0.20, 'r': 0.00, 'q': 0.0},
    ]

col_add, col_remove = st.columns([1, 1])
with col_add:
    if st.button("➕ Ajouter un leg"):
        st.session_state.legs.append({'side': 'Achat', 'qty': 1, 'type': 'Call', 'strike': S0, 'matu_days': 90, 'vol': 0.20, 'r': 0.00, 'q': 0.0})
        st.rerun()
with col_remove:
    if len(st.session_state.legs) > 1 and st.button("➖ Supprimer le dernier leg"):
        st.session_state.legs.pop()
        st.rerun()

# Display leg editors
legs_data = []
for i, leg in enumerate(st.session_state.legs):
    cols = st.columns([1, 1, 1, 1.2, 1, 1, 1, 1])
    with cols[0]:
        side = st.selectbox("A/V", ["Achat", "Vente"], index=0 if leg['side']=='Achat' else 1, key=f"side_{i}", label_visibility="collapsed" if i > 0 else "visible")
    with cols[1]:
        qty = st.number_input("Qté", value=leg['qty'], min_value=1, step=1, key=f"qty_{i}", label_visibility="collapsed" if i > 0 else "visible")
    with cols[2]:
        otype = st.selectbox("Type", ["Call", "Put", "Spot"], index=["Call","Put","Spot"].index(leg['type']), key=f"type_{i}", label_visibility="collapsed" if i > 0 else "visible")
    with cols[3]:
        strike = st.number_input("Strike", value=leg['strike'], step=1.0, key=f"k_{i}", disabled=(otype=="Spot"), label_visibility="collapsed" if i > 0 else "visible")
    with cols[4]:
        matu = st.number_input("Mat (j)", value=leg['matu_days'], min_value=1, step=1, key=f"mat_{i}", disabled=(otype=="Spot"), label_visibility="collapsed" if i > 0 else "visible")
    with cols[5]:
        vol = st.number_input("Vol", value=leg['vol'], step=0.01, format="%.2f", key=f"vol_{i}", disabled=(otype=="Spot"), label_visibility="collapsed" if i > 0 else "visible")
    with cols[6]:
        r_val = st.number_input("r", value=leg['r'], step=0.01, format="%.2f", key=f"r_{i}", label_visibility="collapsed" if i > 0 else "visible")
    with cols[7]:
        q_val = st.number_input("q (div)", value=leg['q'], step=0.01, format="%.2f", key=f"q_{i}", label_visibility="collapsed" if i > 0 else "visible")
    
    # Update session state
    st.session_state.legs[i] = {'side': side, 'qty': qty, 'type': otype, 'strike': strike, 'matu_days': matu, 'vol': vol, 'r': r_val, 'q': q_val}
    legs_data.append(st.session_state.legs[i])

st.markdown("---")

# Parity Detection
def detect_portfolio_structure(legs):
    calls, puts, spots = 0, 0, 0
    for l in legs:
        q = l['qty'] * (1 if l['side'] == 'Achat' else -1)
        if l['type'] == 'Spot': spots += q
        elif l['type'] == 'Call': calls += q
        elif l['type'] == 'Put': puts += q
        
    if spots > 0 and puts > 0 and calls == 0: return "≡ Call Synthétique : F + P = C"
    if spots < 0 and calls > 0 and puts == 0: return "≡ Put Synthétique : C − F = P"
    if spots > 0 and puts > 0 and calls < 0: return "≡ Tunnel haussier [K_put ; K_call]"
    if spots < 0 and puts < 0 and calls > 0: return "≡ Tunnel baissier [K_put ; K_call]"
    if spots == 0 and calls > 0 and puts < 0: return "≡ Risk Reversal / Collar"
    if spots == 0 and puts > 0 and calls == 0: return "≡ Long Put"
    if spots == 0 and calls > 0 and puts == 0: return "≡ Long Call"
    return "Stratégie mixte"

parity_label = detect_portfolio_structure(legs_data)

# =========================================================
# P&L COMPUTATION & VISUALIZATION
# =========================================================

# Determine S range from S0 and all strikes
all_strikes = [l['strike'] for l in legs_data if l['type'] != 'Spot']
all_points = [S0] + all_strikes
lo = min(all_points)
hi = max(all_points)
spread = max(hi - lo, max(S0 * 0.4, 20))
S_range = np.linspace(max(1, lo - spread * 0.8), hi + spread * 0.8, 400)

def compute_leg_pnl(leg, S_eval, S0_ref, at_maturity=False, T_remaining=None, sigma_override=None):
    """Compute P&L for a single leg across S_eval (array or scalar), anchored at S0_ref."""
    side_sign = 1 if leg['side'] == 'Achat' else -1
    qty = leg['qty']
    
    if leg['type'] == 'Spot':
        return side_sign * qty * (S_eval - S0_ref)
    
    K, T, r, q, sigma = leg['strike'], leg['matu_days'] / 365.0, leg['r'], leg['q'], leg['vol']
    otype = leg['type'].lower()
    sigma_live = np.maximum(sigma if sigma_override is None else sigma_override, 1e-8)
    
    premium = bsm_price(S0_ref, K, T, r, q, sigma, otype)
    
    if at_maturity:
        val_mat = np.maximum(S_eval - K, 0.0) if otype == 'call' else np.maximum(K - S_eval, 0.0)
        return side_sign * qty * (val_mat - premium)
    elif T_remaining is not None:
        val_mid = bsm_price(S_eval, K, max(T_remaining, 1e-8), r, q, sigma_live, otype)
        return side_sign * qty * (val_mid - premium)
    else:
        val_now = bsm_price(S_eval, K, T, r, q, sigma_live, otype)
        return side_sign * qty * (val_now - premium)


def compute_leg_curve_at_elapsed(leg, S_eval, S0_ref, elapsed_days, vol_shift=0.0):
    if leg['type'] == 'Spot':
        return compute_leg_pnl(leg, S_eval, S0_ref, at_maturity=False)

    if elapsed_days >= leg['matu_days']:
        return compute_leg_pnl(leg, S_eval, S0_ref, at_maturity=True)

    sigma_live = max(leg['vol'] + vol_shift, 1e-4)
    t_remaining = max(leg['matu_days'] - elapsed_days, 1) / 365.0
    return compute_leg_pnl(leg, S_eval, S0_ref, T_remaining=t_remaining, sigma_override=sigma_live)


def compute_portfolio_curve(legs, S_eval, S0_ref, elapsed_days, vol_shift=0.0):
    total_curve = np.zeros_like(S_eval, dtype=float)
    for leg in legs:
        total_curve += compute_leg_curve_at_elapsed(leg, S_eval, S0_ref, elapsed_days, vol_shift=vol_shift)
    return total_curve


def compute_portfolio_greeks(legs, spot):
    totals = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    per_leg_rows = []

    for idx, leg in enumerate(legs):
        side_sign = 1 if leg['side'] == 'Achat' else -1
        signed_qty = side_sign * leg['qty']
        leg_label = f"Leg {idx+1} - {leg['side']} {leg['qty']} {leg['type']}"

        if leg['type'] == 'Spot':
            row = {
                "Leg": leg_label,
                "Type": "Spot",
                "Distance sigma": "-",
                "Delta": signed_qty,
                "Gamma": 0.0,
                "Theta": 0.0,
                "Vega": 0.0,
                "Gamma ATM/Leg": "-",
                "Theta ATM/Leg": "-",
                "Vega ATM/Leg": "-",
            }
        else:
            T = leg['matu_days'] / 365.0
            option_type = leg['type'].lower()
            sigma_period = max(leg['vol'] * np.sqrt(T), 1e-8)
            sigma_distance = abs(leg['strike'] - spot) / max(spot * sigma_period, 1e-8)

            delta = signed_qty * float(bsm_delta(spot, leg['strike'], T, leg['r'], leg['q'], leg['vol'], option_type))
            gamma = signed_qty * float(bsm_gamma(spot, leg['strike'], T, leg['r'], leg['q'], leg['vol']))
            theta = signed_qty * float(bsm_theta(spot, leg['strike'], T, leg['r'], leg['q'], leg['vol'], option_type))
            vega = signed_qty * float(bsm_vega(spot, leg['strike'], T, leg['r'], leg['q'], leg['vol']))

            atm_gamma = float(bsm_gamma(spot, spot, T, leg['r'], leg['q'], leg['vol']))
            atm_theta = float(abs(bsm_theta(spot, spot, T, leg['r'], leg['q'], leg['vol'], option_type)))
            atm_vega = float(bsm_vega(spot, spot, T, leg['r'], leg['q'], leg['vol']))

            gamma_ratio = atm_gamma / abs(gamma) if abs(gamma) > 1e-10 else np.inf
            theta_ratio = atm_theta / abs(theta) if abs(theta) > 1e-10 else np.inf
            vega_ratio = atm_vega / abs(vega) if abs(vega) > 1e-10 else np.inf

            row = {
                "Leg": leg_label,
                "Type": f"{leg['type']} K={leg['strike']:.1f} T={leg['matu_days']}j",
                "Distance sigma": sigma_distance,
                "Delta": delta,
                "Gamma": gamma,
                "Theta": theta,
                "Vega": vega,
                "Gamma ATM/Leg": gamma_ratio,
                "Theta ATM/Leg": theta_ratio,
                "Vega ATM/Leg": vega_ratio,
            }

        totals["delta"] += row["Delta"]
        totals["gamma"] += row["Gamma"]
        totals["theta"] += row["Theta"]
        totals["vega"] += row["Vega"]
        per_leg_rows.append(row)

    per_leg_rows.append({
        "Leg": "Total Portefeuille",
        "Type": parity_label,
        "Distance sigma": "-",
        "Delta": totals["delta"],
        "Gamma": totals["gamma"],
        "Theta": totals["theta"],
        "Vega": totals["vega"],
        "Gamma ATM/Leg": "-",
        "Theta ATM/Leg": "-",
        "Vega ATM/Leg": "-",
    })

    return totals, pd.DataFrame(per_leg_rows)


def make_pnl_chart(S_range, pnl_t0, pnl_mat, S0, pnl_mid=None, mid_label=None, height=350, S1=None, pnl_t0_S1=None, extra_traces=None):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(x=S_range, y=pnl_mat, mode='lines', line=dict(color='#d62728', width=3, dash='dash'), name='P&L à Maturité'))
    if pnl_mid is not None:
        lbl = mid_label if mid_label else 'P&L Mi-Maturité'
        fig.add_trace(go.Scatter(x=S_range, y=pnl_mid, mode='lines', line=dict(color='#2ecc71', width=2, dash='dot'), name=lbl))
    
    if extra_traces:
        for trace in extra_traces:
            fig.add_trace(trace)
            
    fig.add_trace(go.Scatter(x=S_range, y=pnl_t0, mode='lines', line=dict(color='#1f77b4', width=3), name='P&L Instantané (T=0)'))
    
    fig.add_hline(y=0, line_color="gray", line_width=1, opacity=0.5)
    fig.add_vline(x=S0, line_dash="solid", line_color="#f39c12", line_width=2, annotation_text=f"S₀={S0:.2f}", annotation_position="top")
    
    if S1 is not None and pnl_t0_S1 is not None and S1 != S0:
        fig.add_vline(x=S1, line_dash="dot", line_color="#9b59b6", line_width=2, annotation_text=f"S₁={S1:.2f}", annotation_position="bottom right" if S1 > S0 else "bottom left")
        
        # P&L latent generic annotation
        y_text = pnl_t0_S1 / 2
        ax_px = S1
        
        fig.add_annotation(
            x=S1, y=y_text, ax=S1, ay=0, xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor="#9b59b6"
        )
        fig.add_annotation(
            x=S1, y=y_text, ax=S1, ay=pnl_t0_S1, xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor="#9b59b6"
        )
        fig.add_annotation(
            x=S1, y=min(pnl_t0_S1, 0) - (max(abs(pnl_t0_S1), 10)*0.1),
            text=f"P&L latent = {pnl_t0_S1:+.2f}€",
            showarrow=False,
            font=dict(size=13, color="#9b59b6", family="Arial Black"),
            xanchor="left" if S1 >= S0 else "right",
            xshift=10 if S1 >= S0 else -10
        )
        
    fig.update_layout(
        xaxis_title='Spot (S)',
        yaxis_title='P&L (€)',
        height=height,
        template="streamlit",
        hovermode="x unified",
        margin=dict(t=30, b=20, l=20, r=20)
    )
    return fig

# --- Vol / Standard Deviation Info ---
st.subheader("📊 P&L Combiné du Portefeuille")
st.markdown(f"**Structure détectée :** `{parity_label}`")

# Compute vol info for each leg
option_legs = [l for l in legs_data if l['type'] != 'Spot']
representative_sigma_period = None
if option_legs:
    vol_info_parts = []
    for leg in option_legs:
        T_yr = leg['matu_days'] / 365.0
        vol_ann = leg['vol']
        vol_period = vol_ann * np.sqrt(T_yr)
        if representative_sigma_period is None:
            representative_sigma_period = vol_period
        one_sigma = vol_period * S0
        s_label = "+" if leg['side'] == 'Achat' else "-"
        
        price_exact = bsm_price(S0, leg['strike'], T_yr, leg['r'], leg['q'], vol_ann, leg['type'].lower())
        price_approx = S0 * vol_period * 0.3989
        
        info = (f"**{s_label}{leg['qty']} {leg['type']} K={leg['strike']:.0f} T={leg['matu_days']}j** : "
                f"σ ann.={vol_ann*100:.0f}% → σ période=**{vol_period*100:.1f}%** → 1σ=**{one_sigma:.2f}€**. "
                f"Prix BS exact = **{price_exact:.2f}€** | Approx ATM (1/√(2π)) ≈ **{price_approx:.2f}€**")
        if abs(S0 - leg['strike']) > 1.0:
            info += f" *(Écart car option OTM/ITM)*"
            
        vol_info_parts.append("- " + info)
    st.info("💡 **Détail des Options :**\n\n" + "\n".join(vol_info_parts))

combined_pnl_t0 = np.zeros_like(S_range)
combined_pnl_mat = np.zeros_like(S_range)
individual_pnls = []

all_mats = [l['matu_days'] for l in legs_data if l['type'] != 'Spot']
max_maturity_days = max(all_mats) if all_mats else 90

st.markdown("### Paramètres de scénarios")
col_curve_toggle, col_curve_days, col_vol_toggle, col_vol_shift = st.columns([1.1, 1.2, 1.1, 1.2])
with col_curve_toggle:
    show_custom_curve = st.checkbox("Afficher une courbe intermédiaire", value=False)
with col_curve_days:
    selected_elapsed_days = st.number_input(
        "Jours écoulés pour la courbe",
        min_value=0,
        max_value=int(max_maturity_days),
        value=min(max(1, int(max_maturity_days / 2)), int(max_maturity_days)),
        step=1,
        disabled=not show_custom_curve,
    )
with col_vol_toggle:
    show_vol_shock = st.checkbox("Afficher un choc de vol", value=False)
with col_vol_shift:
    vol_shift_pct = st.number_input(
        "Choc de vol implicite (pts)",
        value=-5.0,
        step=1.0,
        format="%.1f",
        disabled=not show_vol_shock,
        help="Exemple: -5.0 signifie une baisse de 5 points de volatilité implicite.",
    )

custom_curve = None
custom_curve_label = None
shock_curve = None
shock_curve_label = None

# Calculate faint individual traces for combined plot
faint_traces = []

for leg in legs_data:
    pnl_t0 = compute_leg_pnl(leg, S_range, S0, at_maturity=False)
    pnl_mat = compute_leg_pnl(leg, S_range, S0, at_maturity=True)
        
    combined_pnl_t0 += pnl_t0
    combined_pnl_mat += pnl_mat
    individual_pnls.append((pnl_t0, pnl_mat))

    s_label = "Achat" if leg['side'] == 'Achat' else "Vente"
    leg_name = f"{s_label} {leg['qty']} {leg['type']}" if leg['type'] == 'Spot' else f"{s_label} {leg['qty']} {leg['type']} K={leg['strike']:.0f}"
    
    faint_traces.append(
        go.Scatter(x=S_range, y=pnl_t0, mode='lines', line=dict(color='gray', width=1, dash='dot'), opacity=0.8, name=f'{leg_name} (T=0)')
    )

if show_custom_curve:
    custom_curve = compute_portfolio_curve(legs_data, S_range, S0, selected_elapsed_days, vol_shift=0.0)
    custom_curve_label = f"P&L à t={selected_elapsed_days}j"

if show_vol_shock:
    shock_elapsed_days = selected_elapsed_days if show_custom_curve else 0
    shock_curve = compute_portfolio_curve(legs_data, S_range, S0, shock_elapsed_days, vol_shift=vol_shift_pct / 100.0)
    shock_curve_label = f"P&L à t={shock_elapsed_days}j avec choc vol {vol_shift_pct:+.1f} pts"

pnl_t0_S1_total = sum(compute_leg_pnl(l, current_S1, S0, False) for l in legs_data)
extra_main_traces = list(faint_traces)
if shock_curve is not None:
    extra_main_traces.append(
        go.Scatter(
            x=S_range,
            y=shock_curve,
            mode='lines',
            line=dict(color="#8e44ad", width=3, dash='dashdot'),
            name=shock_curve_label,
        )
    )

fig_combined = make_pnl_chart(
    S_range,
    combined_pnl_t0,
    combined_pnl_mat,
    S0,
    pnl_mid=custom_curve,
    mid_label=custom_curve_label,
    height=500,
    S1=current_S1,
    pnl_t0_S1=pnl_t0_S1_total,
    extra_traces=extra_main_traces,
)

# Add vertical lines and delta annotations at each strike on combined chart
for leg in legs_data:
    if leg['type'] != 'Spot':
        K = leg['strike']
        fig_combined.add_vline(x=K, line_dash="dot", line_color="gray", line_width=1)
        
        # Portfolio delta at this strike
        port_delta_at_k = sum(
            ((1 if l2['side']=='Achat' else -1) * l2['qty']) if l2['type'] == 'Spot' else 
            ((1 if l2['side']=='Achat' else -1) * l2['qty'] * float(bsm_delta(K, l2['strike'], l2['matu_days']/365.0, l2['r'], l2['q'], l2['vol'], l2['type'].lower())))
            for l2 in legs_data
        )
        
        pnl_at_k = float(np.interp(K, S_range, combined_pnl_t0))
        fig_combined.add_annotation(
            x=K, y=pnl_at_k,
            text=f"K={K:.0f} | Δ={port_delta_at_k:+.2f}",
            showarrow=True, arrowhead=2, arrowcolor="#e74c3c", font=dict(size=10, color="#e74c3c"), ax=0, ay=-30
        )

# Portofolio Delta at S1
port_delta_at_s1 = sum(
    ((1 if l2['side']=='Achat' else -1) * l2['qty']) if l2['type'] == 'Spot' else 
    ((1 if l2['side']=='Achat' else -1) * l2['qty'] * float(bsm_delta(current_S1, l2['strike'], l2['matu_days']/365.0, l2['r'], l2['q'], l2['vol'], l2['type'].lower())))
    for l2 in legs_data
)

if current_S1 != S0:
    fig_combined.add_annotation(
        x=current_S1, y=pnl_t0_S1_total,
        text=f"Δ={port_delta_at_s1:+.2f}",
        showarrow=True, arrowhead=2, arrowcolor="#f39c12", font=dict(size=12, color="#f39c12", family="Arial Black"), ax=40 if current_S1 >= S0 else -40, ay=-40
    )

st.plotly_chart(fig_combined, use_container_width=True)

# =========================================================
# INDIVIDUAL LEGS (S0)
# =========================================================
st.markdown("---")
st.subheader("📈 P&L par Leg Individuel (à S₀)")

for i in range(0, len(legs_data), 2):
    cols = st.columns(2)
    for j in range(2):
        idx = i + j
        if idx < len(legs_data):
            leg = legs_data[idx]
            pnl_t0, pnl_mat = individual_pnls[idx]
            s_label = "Achat" if leg['side'] == 'Achat' else "Vente"
            
            if leg['type'] == 'Spot':
                title = f"Leg {idx+1} : {s_label} {leg['qty']} Spot"
            else:
                title = f"Leg {idx+1} : {s_label} {leg['qty']} {leg['type']} K={leg['strike']:.0f} T={leg['matu_days']}j"

            leg_mid_curve = None
            leg_mid_label = None
            leg_extra_traces = None
            if show_custom_curve:
                leg_mid_curve = compute_leg_curve_at_elapsed(leg, S_range, S0, selected_elapsed_days, vol_shift=0.0)
                if leg['type'] == 'Spot':
                    leg_mid_label = f"P&L spot à t={selected_elapsed_days}j"
                else:
                    days_to_maturity = max(leg['matu_days'] - selected_elapsed_days, 0)
                    if days_to_maturity == 0:
                        leg_mid_label = f"Leg échu à t={selected_elapsed_days}j"
                    else:
                        leg_mid_label = f"P&L à t={selected_elapsed_days}j (reste {days_to_maturity}j)"

            if show_vol_shock:
                shock_elapsed_days = selected_elapsed_days if show_custom_curve else 0
                leg_shock_curve = compute_leg_curve_at_elapsed(leg, S_range, S0, shock_elapsed_days, vol_shift=vol_shift_pct / 100.0)
                leg_extra_traces = [
                    go.Scatter(
                        x=S_range,
                        y=leg_shock_curve,
                        mode='lines',
                        line=dict(color="#8e44ad", width=2, dash='dashdot'),
                        name=f"Vol choc {vol_shift_pct:+.1f} pts",
                    )
                ]

            fig_leg = make_pnl_chart(
                S_range,
                pnl_t0,
                pnl_mat,
                S0,
                pnl_mid=leg_mid_curve,
                mid_label=leg_mid_label,
                height=350,
                extra_traces=leg_extra_traces,
            )
            
            if leg['type'] != 'Spot':
                K = leg['strike']
                fig_leg.add_vline(x=K, line_dash="dot", line_color="gray", line_width=1)
                
                delta_s0 = float(bsm_delta(S0, K, leg['matu_days'] / 365.0, leg['r'], leg['q'], leg['vol'], leg['type'].lower()))
                delta_k = float(bsm_delta(K, K, leg['matu_days'] / 365.0, leg['r'], leg['q'], leg['vol'], leg['type'].lower()))
                side_sign = 1 if leg['side'] == 'Achat' else -1
                
                fig_leg.add_annotation(
                    x=S0, y=float(np.interp(S0, S_range, pnl_t0)),
                    text=f"Δ={side_sign*delta_s0:+.2f}",
                    showarrow=True, arrowhead=2, arrowcolor="#f39c12", font=dict(size=11, color="#f39c12"), ax=30, ay=-25
                )
                if abs(K - S0) > 1:
                    fig_leg.add_annotation(
                        x=K, y=float(np.interp(K, S_range, pnl_t0)),
                        text=f"Δ={side_sign*delta_k:+.2f}",
                        showarrow=True, arrowhead=2, arrowcolor="#e74c3c", font=dict(size=11, color="#e74c3c"), ax=-30, ay=-25
                    )
            
            with cols[j]:
                st.plotly_chart(fig_leg, use_container_width=True)
                st.caption(f"**{title}**")


# =========================================================
# NORMAL DISTRIBUTION PROBABILITY & TABLE
# =========================================================
if representative_sigma_period:
    st.markdown("---")
    st.subheader("📊 Probabilités et Loi Normale")
    
    col_n1, col_n2 = st.columns([1, 2])
    with col_n1:
         st.markdown(f"La volatilité sur la période indique un **σ (1 écart-type) de {representative_sigma_period*S0:.2f}€**.")
         
         # Use plain strings replacing \sigma by σ to fix rendering bugs in Streamlit markdown
         st.markdown("""
         **Relations de base :**
         - ±1σ : **68.27%** de chances
         - ±2σ : **95.45%** de chances
         - ±3σ : **99.73%** de chances
         """)
         
         c_tab1, c_tab2 = st.columns(2)
         
         with c_tab1:
             st.markdown("""
             **Proba de dépassement :**
             | Région | Prob |
             |---|---|
             | **> +1σ** | ~16% |
             | **> +2σ** | ~2.3%|
             | **> +3σ** | ~0.1%|
             """)
             
         with c_tab2:
             st.markdown(r"""
             **Règle du Delta :**
             | $\Delta$ | Approx |
             |---|---|
             | **0.50** | **0σ** ATM |
             | **0.16** | **1σ** OTM |
             | **0.02** | **2σ** OTM |
             | **<0.01** | **3σ** OTM |
             """)
         
         if current_S1 != S0:
             n_val = (current_S1 - S0) / (representative_sigma_period * S0)
             p_val = (1 - norm.cdf(n_val)) * 100 if n_val > 0 else norm.cdf(n_val) * 100
             sign_str = ">" if n_val > 0 else "<"
             st.success(f"**S₁ = {current_S1}** se trouve à **{n_val:+.2f}σ** de S₀.\n\n$P(S {sign_str} S_1) \\approx {p_val:.1f}\\%$")
             
    with col_n2:
         x_norm = np.linspace(-4, 4, 300)
         y_norm = norm.pdf(x_norm)
         fig_norm = go.Figure()
         fig_norm.add_trace(go.Scatter(x=x_norm, y=y_norm, mode='lines', fill='tozeroy', line=dict(color='#3498db'), name='Distribution N(0,1)'))
         fig_norm.add_vline(x=0, line_dash="solid", line_color="black")
         fig_norm.add_vline(x=1, line_dash="dot", line_color="gray", annotation_text="+1σ", annotation_position="top")
         fig_norm.add_vline(x=-1, line_dash="dot", line_color="gray", annotation_text="-1σ", annotation_position="top")
         fig_norm.add_vline(x=2, line_dash="dot", line_color="lightgray")
         fig_norm.add_vline(x=-2, line_dash="dot", line_color="lightgray")
         
         if current_S1 != S0:
             n_pos = (current_S1 - S0) / (representative_sigma_period * S0)
             fig_norm.add_vline(x=n_pos, line_color="#e74c3c", line_width=3, annotation_text=f"S₁", annotation_font_color="#e74c3c")
             
         fig_norm.update_layout(height=350, margin=dict(t=20, b=20, l=20, r=20), xaxis_title="Écarts-types (σ)", yaxis_visible=False)
         st.plotly_chart(fig_norm, use_container_width=True)

# =========================================================
# GREEKS DASHBOARD (S0)
# =========================================================
st.markdown("---")
st.subheader(f"🔬 Grecques du Portefeuille (évaluées au Spot S₀={S0:.0f})")

greek_totals, greeks_df = compute_portfolio_greeks(legs_data, S0)
total_delta = greek_totals["delta"]
total_gamma = greek_totals["gamma"]
total_theta = greek_totals["theta"]
total_vega = greek_totals["vega"]

def greek_label(value, name):
    if abs(value) < 1e-6:
        return "Neutre", "off"
    elif value > 0:
        return f"Long {name}", "normal"
    else:
        return f"Short {name}", "inverse"

col_d, col_g, col_t, col_v = st.columns(4)
with col_d:
    label_d, _ = greek_label(total_delta, "Delta")
    st.metric("Delta (Δ)", f"{total_delta:+.4f}", delta=label_d)
with col_g:
    label_g, _ = greek_label(total_gamma, "Gamma")
    st.metric("Gamma (Γ)", f"{total_gamma:+.4f}", delta=label_g)
with col_t:
    label_t, _ = greek_label(total_theta, "Theta")
    st.metric("Theta (Θ) / jour", f"{total_theta:+.4f}", delta=label_t)
with col_v:
    label_v, _ = greek_label(total_vega, "Vega")
    st.metric("Vega (ν) / 1%", f"{total_vega:+.4f}", delta=label_v)

st.info(r"""
**📚 Comment lire ces Grecques ?**
- **$\Delta$ (Delta - Directionnalité)** : Formule : $e^{-qT} N(d_1)$ ou $(N(d_1)-1)$. Indique le gain instantané absolu pour une variation de +1€ du sous-jacent.
- **$d_1$** : $\frac{\ln(S/K) + (r-q+\sigma^2/2)T}{\sigma\sqrt{T}}$. C'est la coordonnée normalisée qui relie moneyness, temps et volatilité.
- **$N(d_1)$** : fonction de répartition de la loi normale centrée réduite. Elle relie naturellement Delta et probabilité risk-neutral d'être exercé.
- **$N'(d_1)$** : $\frac{1}{\sqrt{2\pi}} e^{-d_1^2/2}$. C'est la densité normale; elle pilote la concentration de Gamma, Theta et Vega autour de l'ATM.
- **$\Gamma$ (Gamma - Convexité)** : Formule : $\frac{e^{-qT} N'(d_1)}{S \sigma \sqrt{T}}$. Indique de combien le Delta va s'ajuster en notre faveur. (+ : accélération des gains).
- **$\Theta$ (Theta - Temps)** : L'inverse exact du Gamma. C'est l'usure de l'option due au temps qui passe (exprimée par jour).
- **$\nu$ (Vega - Volatilité)** : Formule : $S e^{-qT} N'(d_1) \sqrt{T}$. Sensibilité du portefeuille aux fluctuations du sentiment de marché (volatilité implicite).
""")

def format_signed(value):
    return f"+{value:.4f}" if value > 0 else f"{value:.4f}"


def format_ratio(value):
    if value == "-":
        return value
    if np.isinf(value):
        return "inf"
    return f"{value:.2f}x"


display_df = greeks_df.copy()
display_df["Distance sigma"] = display_df["Distance sigma"].apply(
    lambda x: x if x == "-" else f"{x:.2f}σ"
)
for col in ["Delta", "Gamma", "Theta", "Vega"]:
    display_df[col] = display_df[col].apply(format_signed)
for col in ["Gamma ATM/Leg", "Theta ATM/Leg", "Vega ATM/Leg"]:
    display_df[col] = display_df[col].apply(format_ratio)


def highlight_greek_sign(value):
    if isinstance(value, str):
        if value.startswith("+"):
            return "color: #0a7d32; font-weight: 700;"
        if value.startswith("-"):
            return "color: #c0392b; font-weight: 700;"
    return ""


styled_df = display_df.style.map(highlight_greek_sign, subset=["Delta", "Gamma", "Theta", "Vega"])
st.markdown("### Tableau détaillé des grecques")
st.table(styled_df)

st.caption(
    "Les colonnes `ATM/Leg` indiquent combien d'options de ce leg il faut approximativement pour retrouver la même intensité de greek qu'une option ATM de même maturité et même volatilité. "
    "Exemple: `7.00x` en Gamma signifie qu'une option ATM porte environ 7 fois plus de Gamma que ce leg."
)

break_even = np.sqrt(2.0 * abs(total_theta) / abs(total_gamma)) if abs(total_gamma) > 1e-6 else 0.0
st.success(rf"💡 **Seuil de Break-even journalier** : Sachant que Long Gamma $\leftrightarrow$ Short Theta, il faut un mouvement spot de **|$\Delta S$| = $\sqrt{{2 \times |\Theta| / \Gamma}}$ = {break_even:.2f}€ / jour** pour amortir ce frottement.")

# =========================================================
# S1 ANALYSIS AND RE-HEDGING
# =========================================================
st.markdown("---")
st.subheader("🔄 Analyse au Nouveau Spot S₁ et Re-Hedging")
enable_s1_analysis = st.checkbox("Activer l'analyse S₁ et le re-hedging", value=False)

if enable_s1_analysis:
    col_s1_in, col_days_in, col_tgt = st.columns(3)
    with col_s1_in:
        st.number_input("Nouveau Spot S₁", step=1.0, key="S1_input")
    with col_days_in:
        st.number_input("Jours écoulés (Δt)", min_value=0, step=1, key="days_input")
    with col_tgt:
        target_delta = st.number_input("Delta Cible (après re-hedge)", value=0.5, step=0.01)

    S1 = current_S1
    days_elapsed = current_days

    if S1 != S0:
        # 1. Delta, Gamma, Theta at S0
        d_s0 = sum(((1 if l['side']=='Achat' else -1) * l['qty']) if l['type'] == 'Spot' else ((1 if l['side']=='Achat' else -1) * l['qty'] * bsm_delta(S0, l['strike'], l['matu_days']/365.0, l['r'], l['q'], l['vol'], l['type'].lower())) for l in legs_data)
        g_s0 = sum(0 if l['type'] == 'Spot' else ((1 if l['side']=='Achat' else -1) * l['qty'] * bsm_gamma(S0, l['strike'], l['matu_days']/365.0, l['r'], l['q'], l['vol'])) for l in legs_data)
        t_s0 = sum(0 if l['type'] == 'Spot' else ((1 if l['side']=='Achat' else -1) * l['qty'] * bsm_theta(S0, l['strike'], l['matu_days']/365.0, l['r'], l['q'], l['vol'], l['type'].lower())) for l in legs_data)
        
        delta_s = S1 - S0
        pnl_lin = d_s0 * delta_s
        pnl_gamma = 0.5 * g_s0 * (delta_s**2)
        pnl_theta = t_s0 * days_elapsed
        pnl_est = pnl_lin + pnl_gamma + pnl_theta
        pnl_exact = pnl_t0_S1_total
        
        st.markdown("### 📊 Décomposition du P&L Latent")
        
        st.info(rf"""
        **Décomposition P&L d'après les Grecques en $S_0$ :**
        - $\Delta S$ = $S_1 - S_0$ = {S1:.2f} - {S0:.2f} = **{delta_s:+.2f}€**
        - P&L $\Delta$-linéaire = $\Delta(S_0) \times \Delta S$ = {d_s0:+.4f} $\times$ {delta_s:+.2f} = **{pnl_lin:+.2f}€**
        - Correction $\Gamma$ = $\frac{{1}}{{2}} \times \Gamma(S_0) \times (\Delta S)^2$ = 0.5 $\times$ {g_s0:.5f} $\times$ {delta_s**2:.2f} = **{pnl_gamma:+.2f}€**
        - Coût $\Theta$ = $\Theta(S_0) \times \Delta t$ = {t_s0:+.4f} $\times$ {days_elapsed}j = **{pnl_theta:+.2f}€**
        ---
        - **P&L estimé total** = **{pnl_est:+.2f}€**
        - **P&L exact BS** = **{pnl_exact:+.2f}€** *(Différence : {pnl_exact - pnl_est:+.3f}€)*
        ---
        - $\Delta(S_0)$ = {d_s0:+.4f} $\rightarrow$ $\Delta(S_1)$ = {port_delta_at_s1:+.4f} *(Variation : {port_delta_at_s1 - d_s0:+.4f})*
        """)
        
        delta_corr = port_delta_at_s1 - target_delta
        
        st.markdown("### 🛠️ Stratégies de Re-Hedging pour revenir au Delta Cible")
        st.markdown(f"Votre delta actuel en S₁ est **{port_delta_at_s1:+.4f}**. Pour atteindre la cible de **{target_delta:+.2f}**, il faut corriger le delta de **{-delta_corr:+.4f}**.")
        
        tab1, tab2, tab3 = st.tabs(["Stock Adjustment (Linéaire)", "Rolling Option (Monétisation)", "OTM Options (Tunnels)"])
        
        orig_opt = next((l for l in legs_data if l['type'] != 'Spot'), None)
        if orig_opt:
            t_restant_days = orig_opt['matu_days'] - days_elapsed
            t_restant_days = max(t_restant_days, 1)
            t_restant_yr = t_restant_days / 365.0
            
            with tab1:
                action = "Vente" if delta_corr > 0 else "Achat"
                qty_action = abs(delta_corr)
                cash_flow = qty_action * S1 * (1 if action == "Vente" else -1)
                
                st.markdown(f"""
                **Ajustement de {qty_action:.4f} actions** :
                - **{action} de {qty_action:.4f} actions** à $S_1 = {S1}€$ $\\rightarrow$ Encaissé/Décaissé = **{cash_flow:+.2f}€**
                - Nouveau Delta en $S_1$ = **{target_delta:+.2f}**
                - Le P&L latent accumulé de **{pnl_exact:+.2f}€** est conservé intact. Le nouveau point d'ancrage Gamma (creux de la courbe) est recentré sur $S_1$.
                """)
                
                slope = -delta_corr
                linear_pnl_adj = slope * (S_range - S1)
                new_port_pnl = combined_pnl_t0 + linear_pnl_adj
                new_port_pnl_mat = combined_pnl_mat + linear_pnl_adj
                
                trace_adj_pure = go.Scatter(x=S_range, y=linear_pnl_adj, mode='lines', line=dict(color='orange', width=2, dash='dot'), name=f'Ajustement pur ({action} Action)')
                trace_adj = go.Scatter(x=S_range, y=linear_pnl_adj + pnl_exact, mode='lines', line=dict(color='gray', width=1, dash='dot'), name='Ajustement ancré (shifté)')
                
                fig_tab1 = make_pnl_chart(S_range, combined_pnl_t0, new_port_pnl_mat, S0, height=450, S1=S1, pnl_t0_S1=pnl_exact, extra_traces=[trace_adj_pure, trace_adj])
                fig_tab1.add_trace(go.Scatter(x=S_range, y=new_port_pnl, mode='lines', line=dict(color='#8e44ad', width=3), name=f'Nouveau P&L Global ({action})'))
                st.plotly_chart(fig_tab1, use_container_width=True)

            with tab2:
                opt_type = orig_opt['type']
                side = orig_opt['side']
                r, q, vol = orig_opt['r'], orig_opt['q'], orig_opt['vol']
                orig_K = orig_opt['strike']
                
                px_close = bsm_price(S1, orig_K, t_restant_yr, r, q, vol, opt_type.lower())
                new_K = S1
                px_open = bsm_price(S1, new_K, t_restant_yr, r, q, vol, opt_type.lower())
                
                net_cost = orig_opt['qty'] * (px_open - px_close) if side == 'Achat' else orig_opt['qty'] * (px_close - px_open)
                cf_text = "débit" if net_cost > 0 else "crédit"
                
                st.markdown(f"""
                **Vente {opt_type} K={orig_K:.1f}** (T_restant={t_restant_days}j) $\\rightarrow$ prix = **{px_close:.3f}€**
                *(T restant supposé après écoulement de {days_elapsed}j)*
                **Achat {opt_type} K={new_K:.1f} (ATM)** (T_restant={t_restant_days}j) $\\rightarrow$ prix = **{px_open:.3f}€**
                
                Coût net de l'opération : **{net_cost:+.3f}€** ({cf_text})
                Votre floor a été remonté de {orig_K:.1f}€ à {new_K:.1f}€. Le gain latent de **{pnl_exact:+.2f}€** est cristallisé !
                Nouveau delta en $S_1 \\approx$ **{target_delta:+.2f}** *(Car la nouvelle option est ATM)*
                """)
                
                new_legs = [l for l in legs_data if l != orig_opt]
                new_legs.append({'side': side, 'qty': orig_opt['qty'], 'type': opt_type, 'strike': new_K, 'matu_days': t_restant_days, 'vol': vol, 'r': r, 'q': q})
                
                isolated_leg_old = compute_leg_pnl(orig_opt, S_range, S1, False, t_restant_yr)
                isolated_leg_new = compute_leg_pnl(new_legs[-1], S_range, S1, False, t_restant_yr)
                diff_roll = isolated_leg_new - isolated_leg_old
                
                trace_adj2_pure = go.Scatter(x=S_range, y=diff_roll, mode='lines', line=dict(color='orange', width=2, dash='dot'), name=f'Ajustement pur (Swap {opt_type} {orig_K:.0f} vers {new_K:.0f})')
                trace_adj2 = go.Scatter(x=S_range, y=diff_roll + pnl_exact, mode='lines', line=dict(color='gray', width=1, dash='dot'), name='Ajustement ancré')
                
                new_port_pnl = np.zeros_like(S_range)
                new_port_pnl_mat = np.zeros_like(S_range)
                for l in new_legs:
                    new_port_pnl += compute_leg_pnl(l, S_range, S1, False, t_restant_yr)
                    new_port_pnl_mat += compute_leg_pnl(l, S_range, S1, True, t_restant_yr)
                    
                val_new_at_S1 = sum(compute_leg_pnl(l, S1, S1, False, t_restant_yr) for l in new_legs)
                shift = pnl_exact - val_new_at_S1 
                new_port_pnl += shift
                new_port_pnl_mat += shift
                
                fig_tab2 = make_pnl_chart(S_range, combined_pnl_t0, new_port_pnl_mat, S0, height=450, S1=S1, pnl_t0_S1=pnl_exact, extra_traces=[trace_adj2_pure, trace_adj2])
                fig_tab2.add_trace(go.Scatter(x=S_range, y=new_port_pnl, mode='lines', line=dict(color='#8e44ad', width=3), name=f'Nouveau P&L Global (Roll {new_K:.0f})'))
                st.plotly_chart(fig_tab2, use_container_width=True)

            with tab3:
                opt_type_to_trade = "Call" if delta_corr > 0 else "Put"
                delta_target_opt = delta_corr
                
                r, q, vol = orig_opt['r'], orig_opt['q'], orig_opt['vol']
                
                def objective(K):
                    d = bsm_delta(S1, K, t_restant_yr, r, q, vol, opt_type_to_trade.lower())
                    return d - delta_target_opt

                K_lower, K_upper = max(1.0, S1 * 0.1), S1 * 3.0
                try:
                    if objective(K_lower) * objective(K_upper) > 0:
                         exact_K = S1
                    else:
                         exact_K = opt.brentq(objective, K_lower, K_upper)
                except Exception:
                    exact_K = S1
                    
                if opt_type_to_trade == 'Call':
                    val = delta_target_opt * np.exp(q * t_restant_yr)
                    d1_inv = norm.ppf(val) if 0 < val < 1 else 0
                else:
                    val = delta_target_opt * np.exp(q * t_restant_yr) + 1.0
                    d1_inv = norm.ppf(val) if 0 < val < 1 else 0
                    
                approx_K = S1 * np.exp(-d1_inv * vol * np.sqrt(t_restant_yr))
                prime = bsm_price(S1, exact_K, t_restant_yr, r, q, vol, opt_type_to_trade.lower())
                    
                st.markdown(rf"""
                **Méthode approx ($N^{{{-1}}}$)** : d1 = $N^{{{-1}}}({delta_target_opt:+.2f})$ = {d1_inv:.3f} $\rightarrow$ **K ≈ {approx_K:.2f}€**
                **Méthode exacte (Bisection)** : **K = {exact_K:.2f}€** *(Écart = {abs(exact_K - approx_K):.3f}€)*
                
                **Vente {opt_type_to_trade} K={exact_K:.2f}€** ($\Delta={delta_target_opt:+.2f}$) $\rightarrow$ Prime encaissée = **+{prime:.3f}€**
                
                Portefeuille résultant : Tunnel/Collar [{orig_opt['strike']:.1f} ; {exact_K:.1f}]
                Nouveau delta en $S_1$ = **{target_delta:+.2f}**
                """)
                
                tunnel_leg = {'side': 'Vente', 'qty': 1.0, 'type': opt_type_to_trade, 'strike': exact_K, 'matu_days': t_restant_days, 'vol': vol, 'r': r, 'q': q}
                tunnel_pnl_adj = compute_leg_pnl(tunnel_leg, S_range, S1, False, t_restant_yr)
                tunnel_pnl_adj_mat = compute_leg_pnl(tunnel_leg, S_range, S1, True, t_restant_yr)
                new_tunnel_pnl = combined_pnl_t0 + tunnel_pnl_adj
                new_tunnel_pnl_mat = combined_pnl_mat + tunnel_pnl_adj_mat
                
                trace_adj3_pure = go.Scatter(x=S_range, y=tunnel_pnl_adj, mode='lines', line=dict(color='orange', width=2, dash='dot'), name=f'Ajustement pur ({opt_type_to_trade} {exact_K:.0f})')
                trace_adj3 = go.Scatter(x=S_range, y=tunnel_pnl_adj + pnl_exact, mode='lines', line=dict(color='gray', width=1, dash='dot'), name='Ajustement ancré (shifté)')
                
                fig_tab3 = make_pnl_chart(S_range, combined_pnl_t0, new_tunnel_pnl_mat, S0, height=450, S1=S1, pnl_t0_S1=pnl_exact, extra_traces=[trace_adj3_pure, trace_adj3])
                fig_tab3.add_trace(go.Scatter(x=S_range, y=new_tunnel_pnl, mode='lines', line=dict(color='#8e44ad', width=3), name='Nouveau P&L Global (Tunnel)'))
                st.plotly_chart(fig_tab3, use_container_width=True)
    else:
        st.info("Renseigne un `S₁` différent de `S₀` pour activer les calculs de P&L latent et les suggestions de re-hedging.")
else:
    st.caption("L'analyse `S₁ / re-hedging` est désactivée par défaut. Activez la case ci-dessus pour ouvrir ce panneau.")
