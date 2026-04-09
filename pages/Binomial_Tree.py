import streamlit as st
from core.crr_pricer_delta import CRROptionPricer
from branding import add_header_links, add_sidebar_links

st.set_page_config(page_title="Binomial Tree Pricer", layout="wide")
add_header_links()

st.title("🌲 CRR Binomial Tree Pricer")
st.markdown("Valorisez des options européennes et américaines avec un arbre binomial CRR et visualisez leur couverture delta.")
st.markdown("---")
st.info("👈 **Modifiez les paramètres dans la barre latérale** (faites défiler vers le bas si besoin) pour actualiser les résultats.")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?

Cette page utilise le modèle binomial de Cox-Ross-Rubinstein (CRR) pour valoriser des options en temps discret.
Contrairement à Black-Scholes, qui fonctionne avec une formule continue, l’arbre binomial décompose l’évolution du sous-jacent pas par pas.
Cela le rend particulièrement utile pour les options américaines, qui peuvent être exercées avant l’échéance.

L’outil permet de comparer facilement :
- Call vs Put ;
- Européenne vs Américaine ;
- Prix de l’option vs couverture delta.

---
### Comment utiliser l’outil

Dans la sidebar, vous pouvez ajuster :
- Sous-jacent (S) ;
- Strike (K) ;
- Maturité (T) ;
- Taux sans risque (r) ;
- Volatilité (sigma) ;
- Nombre de pas (Tree Steps).

Le nombre de pas contrôle la précision de l’arbre : plus il est grand, plus l’approximation est fine.

---
### Ce que fait l’outil

L’arbre suppose qu’à chaque pas, le prix peut :
- monter d’un facteur u ;
- baisser d’un facteur d.

À partir de cela, l’outil calcule :
- u : facteur de hausse ;
- d : facteur de baisse ;
- p : probabilité risque-neutre.

Puis il remonte l’arbre depuis la maturité jusqu’à aujourd’hui pour valoriser les options.

---
### Ce que l’utilisateur peut analyser

L’outil met surtout en avant :
- **Option européenne** : exercice uniquement à l’échéance.
- **Option américaine** : exercice possible avant l’échéance.
- **Delta initial** : sensibilité locale au sous-jacent.
- **Réplication** : quantité d’actions à acheter ou vendre pour couvrir l’option.

---
### Logique du modèle

Pour une option européenne, la valeur provient uniquement de la valeur de continuation.
Pour une option américaine, l’outil compare à chaque nœud :
- la valeur de continuation ;
- la valeur d’exercice immédiat.

La valeur retenue est la plus élevée des deux.

---
### Ce qu’il faut retenir

Cet outil est utile pour comprendre :
- la logique discrète du pricing ;
- l’effet de l’exercice anticipé ;
- la différence entre européen et américain ;
- la construction intuitive d’une couverture delta.

C’est aussi un très bon outil pédagogique pour voir comment un modèle numérique converge vers Black-Scholes sur les options européennes.
    """)
st.markdown("---")

add_sidebar_links()

st.sidebar.header("Paramètres")
S = st.sidebar.number_input("Sous-jacent (S)", value=100.0, step=1.0)
K = st.sidebar.number_input("Strike (K)", value=100.0, step=1.0)
T = st.sidebar.number_input("Maturité (T, en années)", value=1.0, step=0.1)
r = st.sidebar.number_input("Taux sans risque (r)", value=0.05, step=0.01, format="%.4f")
sigma = st.sidebar.number_input("Volatilité (σ)", value=0.20, step=0.01, format="%.4f")
N = st.sidebar.number_input("Nombre de pas (Tree Steps)", value=3, min_value=1, step=1)

pricer = CRROptionPricer(S, K, T, r, sigma, N)

st.subheader("Paramètres de l'Arbre")
col_tree_1, col_tree_2, col_tree_3 = st.columns(3)
with col_tree_1:
    st.metric("Up Factor (u)", f"{pricer.u:.6f}")
with col_tree_2:
    st.metric("Down Factor (d)", f"{pricer.d:.6f}")
with col_tree_3:
    st.metric("Probabilité risque-neutre (p)", f"{pricer.p:.6f}")

st.markdown("---")
st.subheader("Prix et Deltas (Couverture)")

euro_call, delta_euro_call = pricer.price('call', 'european')
amer_call, delta_amer_call = pricer.price('call', 'american')
euro_put, delta_euro_put = pricer.price('put', 'european')
amer_put, delta_amer_put = pricer.price('put', 'american')

def format_rep(delta):
    action = "Acheter" if delta > 0 else "Vendre"
    return f"{action} **{abs(delta):.4f}** actions"

col_call, col_put = st.columns(2)

with col_call:
    st.success("### Options CALL")
    st.markdown("#### Européenne")
    cc1, cc2 = st.columns(2)
    cc1.metric("Prix", f"{euro_call:.4f}")
    cc2.metric("Delta initial", f"{delta_euro_call:.4f}")
    st.info(f"**Réplication :** {format_rep(delta_euro_call)}")
    
    st.markdown("#### Américaine")
    ca1, ca2 = st.columns(2)
    ca1.metric("Prix", f"{amer_call:.4f}")
    ca2.metric("Delta initial", f"{delta_amer_call:.4f}")
    st.info(f"**Réplication :** {format_rep(delta_amer_call)}")

with col_put:
    st.error("### Options PUT")
    st.markdown("#### Européenne")
    pc1, pc2 = st.columns(2)
    pc1.metric("Prix", f"{euro_put:.4f}")
    pc2.metric("Delta initial", f"{delta_euro_put:.4f}")
    st.info(f"**Réplication :** {format_rep(delta_euro_put)}")
    
    st.markdown("#### Américaine")
    pa1, pa2 = st.columns(2)
    pa1.metric("Prix", f"{amer_put:.4f}")
    pa2.metric("Delta initial", f"{delta_amer_put:.4f}")
    st.info(f"**Réplication :** {format_rep(delta_amer_put)}")
