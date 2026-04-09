import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from branding import add_header_links, add_sidebar_links

# --- Page Config ---
st.set_page_config(page_title="Correlation Matrix", layout="wide")

add_header_links()

st.title("🔗 Matrice de Corrélation")
st.markdown("Analysez les corrélations entre actifs financiers à partir de données Yahoo Finance.")
st.markdown("---")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?

La **matrice de corrélation** mesure la relation linéaire entre les rendements de différents actifs :
- **+1** : Les actifs bougent parfaitement ensemble (même direction, même magnitude relative).
- **0** : Aucune relation linéaire (mouvements indépendants).
- **-1** : Corrélation inverse parfaite (quand l'un monte, l'autre baisse).

#### Applications pratiques
- **Diversification** : Identifier des actifs peu corrélés pour réduire le risque global d'un portefeuille.
- **Couverture (Hedging)** : Trouver des actifs négativement corrélés pour couvrir une position.
- **Risk Management** : Comprendre les expositions croisées et les risques de contagion.

#### Comment l'utiliser ?
1. Renseignez les tickers Yahoo Finance séparés par des virgules (ex: `AAPL, MSFT, GOOGL, AMZN`).
2. Choisissez une période d'analyse.
3. Cliquez sur **Générer** pour voir la matrice et le dataset des rendements.

> 💡 **Conseil :** Les corrélations ne sont pas stables dans le temps ! En période de crise, elles tendent toutes vers +1 (contagion). Comparez différentes fenêtres temporelles pour le vérifier.
""")
st.markdown("---")

st.sidebar.header("Navigation Rapide")
add_sidebar_links()

# =========================================================
# PARAMETERS
# =========================================================
st.sidebar.header("Paramètres")

tickers_input = st.sidebar.text_input(
    "Tickers (séparés par des virgules)",
    value="AAPL, MSFT, GOOGL, AMZN, NVDA",
    help="Ex: AAPL, MSFT, ^GSPC, GC=F, BTC-USD"
)

st.sidebar.markdown("---")
st.sidebar.header("Période")
col_d1, col_d2 = st.sidebar.columns(2)
start_date = col_d1.date_input("Début", value=pd.to_datetime("2024-01-01"))
end_date = col_d2.date_input("Fin", value=pd.to_datetime("today"))

colorscale = st.sidebar.selectbox(
    "Palette de couleurs",
    ["RdBu_r", "Viridis", "Plasma", "Inferno", "Magma", "Cividis", "Turbo", "Blues"],
    index=0
)

generate = st.sidebar.button("🚀 Générer la Matrice", type="primary")

# =========================================================
# MAIN LOGIC
# =========================================================
if generate:
    # Parse tickers
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    
    if len(tickers) < 2:
        st.error("Veuillez entrer au moins 2 tickers.")
    else:
        with st.spinner(f"Récupération des données pour {', '.join(tickers)}..."):
            try:
                raw = yf.download(tickers, start=start_date, end=end_date, auto_adjust=False)
                
                if raw.empty:
                    st.error("Aucune donnée récupérée. Vérifiez les tickers et la période.")
                    st.stop()
                
                # Extract Adjusted Close
                if 'Adj Close' in raw.columns.get_level_values(0):
                    prices = raw['Adj Close']
                elif 'Close' in raw.columns.get_level_values(0):
                    prices = raw['Close']
                else:
                    prices = raw
                
                # Handle single ticker (Series -> DataFrame)
                if isinstance(prices, pd.Series):
                    prices = prices.to_frame(name=tickers[0])
                
                prices.dropna(inplace=True)
                
                # Daily log returns
                returns = np.log(prices / prices.shift(1)).dropna()
                
                # Correlation matrix
                corr_matrix = returns.corr()
                
                # =========================================================
                # HEATMAP
                # =========================================================
                st.subheader("📊 Matrice de Corrélation")
                
                labels = corr_matrix.columns.tolist()
                z_values = corr_matrix.values
                
                # Show full matrix
                z_masked = z_values
                
                # Text annotations
                text_vals = [[f"{z_masked[i][j]:.2f}" for j in range(len(labels))] for i in range(len(labels))]
                
                fig = go.Figure(data=go.Heatmap(
                    z=z_masked,
                    x=labels,
                    y=labels,
                    colorscale=colorscale,
                    zmin=-1,
                    zmax=1,
                    text=text_vals,
                    texttemplate="%{text}",
                    textfont=dict(size=14, color="white"),
                    hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Corrélation: %{z:.3f}<extra></extra>",
                    colorbar=dict(title="Corr", thickness=15)
                ))
                
                fig.update_layout(
                    height=max(450, 80 * len(labels)),
                    template="streamlit",
                    margin=dict(t=10, b=10, l=10, r=10),
                    xaxis=dict(side='bottom'),
                    yaxis=dict(autorange='reversed')
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # =========================================================
                # KEY STATS
                # =========================================================
                st.markdown("---")
                
                # Find most/least correlated pairs
                n = len(labels)
                pairs = []
                for i in range(n):
                    for j in range(i+1, n):
                        pairs.append((labels[i], labels[j], corr_matrix.iloc[i, j]))
                
                pairs_sorted = sorted(pairs, key=lambda x: x[2])
                
                col_s1, col_s2, col_s3 = st.columns(3)
                with col_s1:
                    avg_corr = np.mean([p[2] for p in pairs])
                    st.metric("Corrélation Moyenne", f"{avg_corr:.3f}")
                with col_s2:
                    least = pairs_sorted[0]
                    st.metric(f"Min : {least[0]}/{least[1]}", f"{least[2]:.3f}")
                with col_s3:
                    most = pairs_sorted[-1]
                    st.metric(f"Max : {most[0]}/{most[1]}", f"{most[2]:.3f}")
                
                # =========================================================
                # FULL CORRELATION TABLE
                # =========================================================
                st.markdown("---")
                st.subheader("📋 Tableau Complet des Corrélations")
                
                pairs_df = pd.DataFrame(pairs_sorted, columns=["Actif 1", "Actif 2", "Corrélation"])
                pairs_df["Corrélation"] = pairs_df["Corrélation"].round(4)
                st.dataframe(pairs_df, use_container_width=True, hide_index=True)
                
                # =========================================================
                # ANNUALIZED VOL & RETURNS
                # =========================================================
                st.markdown("---")
                st.subheader("📈 Statistiques Annualisées")
                
                ann_ret = returns.mean() * 252
                ann_vol = returns.std() * np.sqrt(252)
                sharpe = ann_ret / ann_vol
                
                stats_df = pd.DataFrame({
                    "Actif": labels,
                    "Rendement Ann.": [f"{r:.2%}" for r in ann_ret],
                    "Volatilité Ann.": [f"{v:.2%}" for v in ann_vol],
                    "Sharpe (Rf=0)": [f"{s:.2f}" for s in sharpe]
                })
                st.dataframe(stats_df, use_container_width=True, hide_index=True)
                
                # =========================================================
                # RAW DATA (collapsible)
                # =========================================================
                st.markdown("---")
                with st.expander("📂 Dataset des Rendements Quotidiens (Log Returns)", expanded=False):
                    display_df = returns.copy()
                    display_df.index = display_df.index.strftime('%Y-%m-%d')
                    st.dataframe(display_df.round(4), use_container_width=True, height=400)
                    st.caption(f"**{len(returns)} jours de trading** | Période : {returns.index[0].strftime('%Y-%m-%d')} → {returns.index[-1].strftime('%Y-%m-%d')}")
                    
            except Exception as e:
                st.error(f"Erreur lors du téléchargement des données : {e}")
else:
    st.info("👈 Configurez les paramètres dans la sidebar puis cliquez sur **Générer la Matrice**.")
