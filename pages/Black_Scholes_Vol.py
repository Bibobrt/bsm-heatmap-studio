import streamlit as st
from core.bsm_pricer_vol_impl import BSMOptionPricer
from branding import add_header_links, add_sidebar_links

st.set_page_config(page_title="Black-Scholes Pricer", layout="wide")
add_header_links()

st.title("💹 Options Pricer & Volatilité Implicite (BSM)")
st.markdown("Utilisez Black-Scholes pour calculer le prix et les Greeks d’une option européenne, ou retrouver sa volatilité implicite.")
st.markdown("---")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?

Cette page repose sur le modèle de Black-Scholes-Merton pour analyser des options européennes.

Elle propose deux usages :
- **Pricer d’options** : calculer le prix théorique d’un Call ou d’un Put ainsi que leurs Greeks ;
- **Volatilité implicite** : retrouver la volatilité compatible avec un prix de marché observé.

L’outil permet donc soit de partir des paramètres pour obtenir un prix, soit de partir d’un prix pour retrouver la volatilité implicite.

---
### Comment utiliser l’outil

Deux modes sont disponibles :

**1. Pricer d’Options**
Vous renseignez :
- Sous-jacent (S) ;
- Strike (K) ;
- Maturité (T) ;
- Taux sans risque (r) ;
- Dividendes continus (q) ;
- Volatilité (sigma).

L’outil calcule alors le prix théorique du Call et du Put, ainsi que leurs principales sensibilités.

**2. Volatilité Implicite**
Vous renseignez :
- Sous-jacent (S) ;
- Strike (K) ;
- Maturité (T) ;
- Taux sans risque (r) ;
- Dividendes continus (q) ;
- Prix de marché de l’option ;
- Type d’option : Call ou Put.

L’outil cherche alors la volatilité qui reproduit ce prix dans Black-Scholes.

---
### Ce que mesure l’outil

En mode pricer, les principales sensibilités sont :
- **Delta** : sensibilité au sous-jacent.
- **Gamma** : variation du delta.
- **Vega** : sensibilité à la volatilité.
- **Theta** : effet du temps.
- **Rho** : sensibilité aux taux.

En mode vol implicite, l’outil fait l’inverse du pricing : il déduit la volatilité implicite à partir du prix de marché.

---
### Logique du modèle

Le modèle utilise les formules fermées de Black-Scholes-Merton pour valoriser les options européennes.
Le calcul repose sur les termes d1 et d2, puis sur les formules du Call et du Put actualisés.
Pour la volatilité implicite, l’outil utilise une méthode itérative de type Newton-Raphson, qui ajuste sigma jusqu’à retrouver le prix de marché saisi.

---
### Ce qu’il faut retenir

Cette page est utile pour :
- valoriser rapidement une option européenne ;
- comprendre ses sensibilités ;
- relier prix de marché et volatilité implicite ;
- manipuler les principaux paramètres du modèle BSM dans un cadre clair et intuitif.
    """)
st.markdown("---")

add_sidebar_links()

st.markdown("### Sélectionnez l'outil :")
mode = st.radio("Sélectionnez l'outil :", ["💶 Pricer d'Options", "📈 Volatilité Implicite"], horizontal=True, label_visibility="collapsed")
st.markdown("<br>", unsafe_allow_html=True) # Espace visuel

if mode == "💶 Pricer d'Options":
    st.header("Calculateur de Prix et Grecques")
    
    col1, col2 = st.columns(2)
    with col1:
        S = st.number_input("Sous-jacent (S)", value=100.0, step=1.0, key='bs_S')
        K = st.number_input("Strike (K)", value=100.0, step=1.0, key='bs_K')
        T = st.number_input("Maturité en années (T)", value=1.0, step=0.1, key='bs_T')
    with col2:
        r = st.number_input("Taux sans risque (r)", value=0.05, step=0.01, format="%.4f", key='bs_r')
        q = st.number_input("Dividendes continus (q)", value=0.0, step=0.01, format="%.4f", key='bs_q')
        sigma = st.number_input("Volatilité (σ)", value=0.20, step=0.01, format="%.4f", key='bs_sigma')

    if st.button("Calculer", type="primary", key='btn_price'):
        pricer = BSMOptionPricer(S, K, T, r, sigma, q)
        d1, d2 = pricer._d1_d2()
        
        st.markdown("### Résultats")
        if d1 is not None and d2 is not None:
            st.info(f"**Paramètres intermédiaires:** d1 = {d1:.4f} | d2 = {d2:.4f}")
        
        c1, c2 = st.columns(2)
        with c1:
            st.success("#### Option CALL")
            st.metric("Prix du Call", f"{pricer.price('call'):.4f}")
            greeks_c = pricer.greeks('call')
            st.json({k: round(v, 4) for k, v in greeks_c.items()})
            
        with c2:
            st.error("#### Option PUT")
            st.metric("Prix du Put", f"{pricer.price('put'):.4f}")
            greeks_p = pricer.greeks('put')
            st.json({k: round(v, 4) for k, v in greeks_p.items()})

elif mode == "📈 Volatilité Implicite":
    st.header("Calculateur de Volatilité Implicite")
    
    col3, col4 = st.columns(2)
    with col3:
        iv_S = st.number_input("Sous-jacent (S)", value=100.0, step=1.0, key='iv_S')
        iv_K = st.number_input("Strike (K)", value=100.0, step=1.0, key='iv_K')
        iv_T = st.number_input("Maturité en années (T)", value=1.0, step=0.1, key='iv_T')
        option_type = st.selectbox("Type d'Option", options=["Call", "Put"]).lower()
    with col4:
        iv_r = st.number_input("Taux sans risque (r)", value=0.05, step=0.01, format="%.4f", key='iv_r')
        iv_q = st.number_input("Dividendes continus (q)", value=0.0, step=0.01, format="%.4f", key='iv_q')
        market_price = st.number_input("Prix de marché de l'option", value=10.4506, step=0.1, format="%.4f")
    
    if st.button("Calculer la Volatilité Implicite", type="primary", key='btn_iv'):
        pricer_iv = BSMOptionPricer(iv_S, iv_K, iv_T, iv_r, 0.20, iv_q) # Initial dummy sigma
        try:
            iv = pricer_iv.implied_volatility(market_price, option_type)
            pricer_iv.sigma = iv
            
            st.success(f"### Volatilité Implicite trouvée : {iv:.4%} ({iv:.6f})")
            
            st.markdown("#### Grecques correspondantes")
            greeks_iv = pricer_iv.greeks(option_type)
            
            col_g1, col_g2, col_g3 = st.columns(3)
            col_g1.metric("Delta", f"{greeks_iv['Delta']:.4f}")
            col_g2.metric("Gamma", f"{greeks_iv['Gamma']:.4f}")
            col_g3.metric("Vega (Math)", f"{greeks_iv['Vega (Math)']:.4f}")
            
            col_g4, col_g5, col_g6 = st.columns(3)
            col_g4.metric("Theta (Jour)", f"{greeks_iv['Theta (Day)']:.4f}")
            col_g5.metric("Rho (Math)", f"{greeks_iv['Rho (Math)']:.4f}")
            
        except ValueError as e:
            st.error(f"Erreur lors du calcul : {e}")
