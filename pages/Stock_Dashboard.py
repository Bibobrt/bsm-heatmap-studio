import streamlit as st
import sys
import os
import numpy as np
import plotly.graph_objects as go
import scipy.stats as stats

# Import from local core folder
from core.stock_dashb_montecarl import (
    fetch_data_simple, compute_indicators, calculate_stats, 
    run_monte_carlo, calculate_mc_risk_metrics
)
from branding import add_header_links, add_sidebar_links

st.set_page_config(page_title="Stock Dashboard Interactive", layout="wide")
add_header_links()

st.title("📊 Stock Dashboard & Monte Carlo Analysis")
st.markdown("Analysez une action avec des données Yahoo Finance, des indicateurs de risque et de tendance, puis des projections Monte Carlo.")
st.markdown("---")

with st.expander("ℹ️ A quoi sert cet outil ? - Guide d'utilisation", expanded=False):
    st.markdown("""
### A quoi sert cet outil ?

Cette page est un tableau de bord quantitatif qui combine :
- données de marché via Yahoo Finance ;
- analyse historique ;
- indicateurs de risque ;
- projection Monte Carlo.

L’objectif est de donner une lecture à la fois :
- historique : comment le titre s’est comporté ;
- statistique : quel risque il présente ;
- prospective : quels scénarios futurs sont plausibles selon le modèle choisi.

---
### Comment utiliser l’outil

Dans la sidebar, vous pouvez renseigner :
- **Ticker action** : titre analysé.
- **Benchmark marché** : indice de comparaison.
- **Taux sans risque** : référence pour certains ratios.
- **Période historique** : fenêtre de données analysée.
- **Horizon Monte Carlo** : durée de la projection.
- **Nombre de simulations** : volume de scénarios futurs.

L’application récupère ensuite les données de marché et construit automatiquement l’analyse.

---
### Ce que montre l’outil

La page regroupe plusieurs angles d’analyse :

**Performances & tendances**
- Prix historique : évolution du titre sur la période.
- Moyennes mobiles : tendance courte et longue.
- RSI : indicateur de momentum.

**Profil de risque**
- Volatilité : intensité des variations.
- Drawdown : pertes depuis les plus hauts précédents.
- Distribution des rendements : forme statistique des variations.
- QQ-Plot : comparaison à une loi normale.
- VaR historique : estimation d’un seuil de perte sur les rendements.

**Analyse relative**
- Beta : sensibilité au benchmark.
- Alpha : surperformance ou sous-performance relative.
- Sharpe ratio : rendement ajusté du risque.

**Projection Monte Carlo**
- Trajectoires futures : simulations de prix.
- Fan chart : cône de probabilités dans le temps.
- Distribution terminale : répartition des prix à l’horizon.
- Probabilité de perte : part des scénarios défavorables.
- VaR / CVaR : mesure des pertes potentielles à maturité.

---
### Logique de calcul

La partie historique exploite les données téléchargées pour estimer les rendements, la volatilité, les statistiques de distribution et les indicateurs de tendance.
La partie prospective calibre ensuite un GBM sur ces données historiques afin de générer des trajectoires futures aléatoires.
Autrement dit :
- l’historique sert à estimer les paramètres ;
- le Monte Carlo utilise ces paramètres pour simuler le futur.

---
### Ce qu’il faut retenir

Cette page permet de centraliser en un seul endroit :
- l’analyse du prix ;
- la lecture de la tendance ;
- la mesure du risque ;
- la comparaison au marché ;
- une projection probabiliste du futur.

C’est un outil de synthèse très utile pour passer d’une analyse descriptive à une analyse plus quantitative et prospective.
    """)
st.markdown("---")

add_sidebar_links()

st.sidebar.header("Paramètres")
ticker = st.sidebar.text_input("Ticker Action (ex: AAPL)", value="AAPL").upper()
mkt_ticker = st.sidebar.text_input("Benchmark Marché (ex: ^GSPC, ^STOXX50E, ^FCHI)", value="^GSPC").upper()
rfr_ticker = st.sidebar.text_input("Taux sans risque (ex: ^IRX, ^DE10YT=RR)", value="^IRX").upper()

st.sidebar.markdown("---")
st.sidebar.header("Période Historique")
col_date1, col_date2 = st.sidebar.columns(2)
start_date = col_date1.date_input("Début (optionnel)", value=None)
end_date = col_date2.date_input("Fin (optionnel)", value=None)

st.sidebar.markdown("---")
st.sidebar.header("Monte Carlo")
years = st.sidebar.number_input("Horizon (années)", value=1.0, min_value=0.1, step=0.5)
num_sims = st.sidebar.number_input("Nombre de simulations", value=1000, step=500, min_value=100)

run_button = st.sidebar.button("Générer l'Analyse Interactive", type="primary")

if run_button:
    with st.spinner(f"Récupération et calcul des données {ticker}..."):
        # 1. Fetch data
        rfr_data = fetch_data_simple(rfr_ticker, start=start_date, end=end_date)
        mkt_data = fetch_data_simple(mkt_ticker, start=start_date, end=end_date)
        
        rf_scalar = 0.04
        if not rfr_data.empty:
            rf_scalar = rfr_data['Price'].iloc[-1] / 100.0
            
        df = fetch_data_simple(ticker, start=start_date, end=end_date)
        
        if df.empty:
            st.error("Erreur de récupération des données Yahoo Finance.")
        else:
            df_calc = compute_indicators(df)
            stats_dict = calculate_stats(df_calc, mkt_data, rf_scalar)
            
            log_rets = df_calc['Log_Returns'].dropna()
            sigma = log_rets.std() * np.sqrt(252)
            mu = log_rets.mean() * 252 + 0.5 * sigma**2
            current_price = df['Price'].iloc[-1]
            
            prices_mc = run_monte_carlo(current_price, mu, sigma, years, int(num_sims))
            mc_metrics = calculate_mc_risk_metrics(prices_mc)
            
            # --- SUMMARY SECTION (textuel style dashboard) ---
            st.subheader(f"Résumé Financier : {ticker}")
            
            sum_c1, sum_c2 = st.columns(2)
            with sum_c1:
                st.info(f"""
                **📊 PERFORMANCE HISTORIQUE & DISTRIBUTION**
                - **Prix Actuel :** ${stats_dict['Last Price']:.2f}
                - **Retour Annualisé :** {stats_dict['Ann. Return']:.2%} (Total: {stats_dict['Total Return']:.2%})
                - **Volatilité Annualisée :** {stats_dict['Ann. Volatility']:.2%}
                - **Max Drawdown :** {stats_dict['Max Drawdown']:.2%}
                - **Sharpe Ratio :** {stats_dict['Sharpe Ratio']:.2f} *(Rf={rf_scalar:.1%})*
                - **Beta ({mkt_ticker}) / Alpha :** {stats_dict.get('Beta', 'N/A'):.2f} / {stats_dict.get('Alpha', 'N/A'):+.4f}
                - **Extrêmes (jour) :** Meilleur: {stats_dict['Best Day']:+.2%} | Pire: {stats_dict['Worst Day']:+.2%}
                - **VaR 95% (1 jour) :** {stats_dict['VaR 95%']:.2%}
                - **Skewness / Kurtosis :** {stats_dict['Skewness']:.2f} / {stats_dict['Kurtosis']:.2f}
                """)
            with sum_c2:
                st.success(f"""
                **🎲 PROJECTIONS MONTE CARLO (Mouvement Brownien)**
                - **Paramètres :** Drift estimé = {mu:.2%} | Vol estimée = {sigma:.2%}
                - **Horizon :** {years} ans | **Simulations :** {num_sims}
                - **Prix Initial :** ${mc_metrics['Initial Price']:.2f}
                - **Prix Attendu (Moyenne) :** ${mc_metrics['Expected Price']:.2f}
                - **Prix Médian :** ${mc_metrics['Median Price']:.2f}
                - **Probabilité de Perte :** {mc_metrics['Probability of Loss']:.2%}
                - **VaR 95% à maturité :** ${mc_metrics['VaR 95%']:.2f} *(Seuil de perte des 5%)*
                - **CVaR 95% à maturité :** ${mc_metrics['CVaR 95%']:.2f} *(Moyenne du pire 5%)*
                """)
                
            st.markdown("---")
            
            # --- INTERACTIVE CHARTS ---
            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("Price Action & Trend Analysis")
            
            # Plotly Price + SMA
            fig_price = go.Figure()
            fig_price.add_trace(go.Scatter(x=df_calc.index, y=df_calc['Price'], name="Prix", line=dict(width=2)))
            fig_price.add_trace(go.Scatter(x=df_calc.index, y=df_calc['SMA_50'], name="SMA 50", line=dict(color="#3498db", width=1.5, dash='dash')))
            fig_price.add_trace(go.Scatter(x=df_calc.index, y=df_calc['SMA_200'], name="SMA 200", line=dict(color="#e74c3c", width=1.5, dash='dash')))
            fig_price.update_layout(height=450, title="", hovermode="x unified", margin=dict(t=10, b=10))
            st.plotly_chart(fig_price, theme="streamlit", use_container_width=True)
            
            c_rsi, c_kpi = st.columns([3, 1])
            with c_rsi:
                # RSI Chart
                fig_rsi = go.Figure()
                fig_rsi.add_trace(go.Scatter(x=df_calc.index, y=df_calc['RSI'], name="RSI", line=dict(color="#9b59b6", width=1.5)))
                fig_rsi.add_hline(y=70, line=dict(color="red", width=1, dash="dash"))
                fig_rsi.add_hline(y=30, line=dict(color="green", width=1, dash="dash"))
                fig_rsi.update_layout(height=280, title="RSI (14) - Momentum", yaxis=dict(range=[0, 100]), margin=dict(t=30, b=10))
                st.plotly_chart(fig_rsi, theme="streamlit", use_container_width=True)
            
            with c_kpi:
                st.markdown("<br>", unsafe_allow_html=True)
                beta_txt = f"{stats_dict['Beta']:.2f}" if not np.isnan(stats_dict['Beta']) else "N/A"
                alpha_txt = f"{stats_dict['Alpha']:+.4f}" if not np.isnan(stats_dict['Alpha']) else "N/A"
                min_date = df_calc.index.min().strftime('%Y-%m-%d')
                max_date = df_calc.index.max().strftime('%Y-%m-%d')
                
                # By using blockquotes, Streamlit natively styles this for dark/light mode!
                st.markdown(f"""
                > **Key Performance Indicators**  
                >   
                > **PERIOD:** {min_date}  
                > **-** {max_date}  
                > **RET:** Total {stats_dict['Total Return']:+.1%} | Ann {stats_dict['Ann. Return']:+.1%}  
                > **RISK:** Vol {stats_dict['Ann. Volatility']:.1%} | DD {stats_dict['Max Drawdown']:.1%}  
                >   
                > **SHARPE** (Rf={rf_scalar:.0%}): {stats_dict['Sharpe Ratio']:.2f}  
                > **BETA** ({mkt_ticker}): {beta_txt}  
                > **ALPHA:** {alpha_txt}  
                >   
                > **EXTREMES**  
                > Best Day: {stats_dict['Best Day']:+.2%}  
                > Worst Day: {stats_dict['Worst Day']:+.2%}  
                >   
                > **DISTRIBUTION**  
                > VaR 95%: {stats_dict['VaR 95%']:.2%}  
                > Skew: {stats_dict['Skewness']:.2f}  
                """)
            
            st.markdown("---")
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.subheader("Risk & Distribution Profile")
            r1, r2 = st.columns(2)
            
            with r1:
                # Drawdown
                fig_dd = go.Figure()
                fig_dd.add_trace(go.Scatter(x=df_calc.index, y=df_calc['Drawdown'], fill='tozeroy', line=dict(color="red", width=1), name="Drawdown"))
                fig_dd.update_layout(height=350, title="Drawdown (Underwater)", margin=dict(t=40, b=10))
                st.plotly_chart(fig_dd, theme="streamlit", use_container_width=True)
                
            with r2:
                # Rolling Vol
                fig_vol = go.Figure()
                fig_vol.add_trace(go.Scatter(x=df_calc.index, y=df_calc['Vol_20d'], name="Vol 20d", line=dict(color="#8e44ad", width=1.5)))
                fig_vol.add_trace(go.Scatter(x=df_calc.index, y=df_calc['Vol_60d'], name="Vol 60d", line=dict(color="#f39c12", width=1.5)))
                fig_vol.update_layout(height=350, title="Rolling Volatility (Ann.)", margin=dict(t=40, b=10))
                st.plotly_chart(fig_vol, theme="streamlit", use_container_width=True)
                
            r3, r4 = st.columns(2)
            with r3:
                # Distribution vs Normal
                fig_hist = go.Figure()
                fig_hist.add_trace(go.Histogram(x=df_calc['Returns'].dropna(), nbinsx=50, histnorm='probability density', name="Retours", marker_color='skyblue', opacity=0.6))
                
                mu_ret, std_ret = stats.norm.fit(df_calc['Returns'].dropna())
                xmin, xmax = df_calc['Returns'].min(), df_calc['Returns'].max()
                x_grid = np.linspace(xmin, xmax, 100)
                p = stats.norm.pdf(x_grid, mu_ret, std_ret)
                fig_hist.add_trace(go.Scatter(x=x_grid, y=p, mode='lines', name='Normal', line=dict(width=2)))
                fig_hist.add_vline(x=stats_dict['VaR 95%'], line_dash="dash", line_color="red", annotation_text="VaR 95%")
                
                fig_hist.update_layout(height=350, title="Return Dist. vs Normal", margin=dict(t=40, b=10))
                st.plotly_chart(fig_hist, theme="streamlit", use_container_width=True)
                
            with r4:
                # QQ Plot
                osr, slope_intercept_r = stats.probplot(df_calc['Returns'].dropna(), dist="norm")
                osm_vals = osr[0]
                osr_vals = osr[1]
                slope, intercept = slope_intercept_r[0], slope_intercept_r[1]
                
                fig_qq = go.Figure()
                fig_qq.add_trace(go.Scatter(x=osm_vals, y=osr_vals, mode='markers', name='Quantiles', marker=dict(color='blue', size=4)))
                fig_qq.add_trace(go.Scatter(x=osm_vals, y=slope*osm_vals + intercept, mode='lines', name='Fit', line=dict(color='red', width=2)))
                fig_qq.update_layout(height=350, title="QQ Plot (Fat Tails Check)", margin=dict(t=40, b=10))
                st.plotly_chart(fig_qq, theme="streamlit", use_container_width=True)
                
            st.markdown("---")
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.subheader("Monte Carlo Simulation Analysis")
            
            c_mc1, c_mc2 = st.columns(2)
            
            n_steps = prices_mc.shape[0]
            time_axis = np.linspace(0, years, n_steps)
            
            with c_mc1:
                # Spaghetti Plot
                fig_mc = go.Figure()
                display_paths = min(prices_mc.shape[1], 100)
                for i in range(display_paths):
                    fig_mc.add_trace(go.Scatter(x=time_axis, y=prices_mc[:, i], mode='lines', line=dict(color="steelblue", width=0.5), opacity=0.15, showlegend=False))
                fig_mc.add_trace(go.Scatter(x=time_axis, y=np.median(prices_mc, axis=1), name="Médiane", line=dict(color="red", width=2)))
                fig_mc.update_layout(height=450, title=f"1. Future MC Paths ({display_paths} samples)", xaxis_title="Years", yaxis_title="Price ($)", margin=dict(t=40, b=10))
                st.plotly_chart(fig_mc, theme="streamlit", use_container_width=True)
                
            with c_mc2:
                # Fan Chart
                fig_fan = go.Figure()
                p05, p25, p50, p75, p95 = np.percentile(prices_mc, [5, 25, 50, 75, 95], axis=1)
                
                # 5-95 (Outer cone)
                fig_fan.add_trace(go.Scatter(x=time_axis, y=p95, mode='lines', line=dict(width=0), showlegend=False))
                fig_fan.add_trace(go.Scatter(x=time_axis, y=p05, mode='lines', fill='tonexty', fillcolor='rgba(150,150,150,0.15)', line=dict(width=0), name='5th-95th Pctl'))
                
                # 25-75 (Inner cone)
                fig_fan.add_trace(go.Scatter(x=time_axis, y=p75, mode='lines', line=dict(width=0), showlegend=False))
                fig_fan.add_trace(go.Scatter(x=time_axis, y=p25, mode='lines', fill='tonexty', fillcolor='rgba(52,152,219,0.2)', line=dict(width=0), name='25th-75th Pctl'))
                
                # Median
                fig_fan.add_trace(go.Scatter(x=time_axis, y=p50, mode='lines', line=dict(color='red', width=2), name='Median Forecast'))
                
                fig_fan.update_layout(height=450, title="2. Fan Chart (Risk Cone)", xaxis_title="Years", margin=dict(t=40, b=10))
                st.plotly_chart(fig_fan, theme="streamlit", use_container_width=True)
                
            # Distribution row
            st.markdown("<br>", unsafe_allow_html=True)
            
            c_dist1, c_dist2 = st.columns([1, 2])
            with c_dist1:
                st.markdown("<br><br>", unsafe_allow_html=True)
                st.info(f"""
                **Distribution finale ({years} M.)**
                - **Prix Initial:** ${mc_metrics['Initial Price']:.2f}
                - **Prix Médian:** ${mc_metrics['Median Price']:.2f}
                - **VaR 95%:** ${mc_metrics['VaR 95%']:.2f}
                """)
            with c_dist2:
                # Terminal Distribution
                final_prices = prices_mc[-1, :]
                fig_dist = go.Figure()
                fig_dist.add_trace(go.Histogram(x=final_prices, nbinsx=50, histnorm='probability density', name="Simulation", marker_color="#3498db", opacity=0.7))
                
                # KDE
                kde = stats.gaussian_kde(final_prices)
                kde_x = np.linspace(min(final_prices), max(final_prices), 200)
                fig_dist.add_trace(go.Scatter(x=kde_x, y=kde(kde_x), mode='lines', name='Density', line=dict(width=2)))
                
                fig_dist.add_vline(x=mc_metrics['Initial Price'], line_dash="dash", line_color="green", annotation_text="Start Price")
                fig_dist.add_vline(x=mc_metrics['VaR 95%'], line_dash="dash", line_color="red", annotation_text="VaR 95%")
                
                fig_dist.update_layout(height=400, title="3. Terminal Price Distribution", margin=dict(t=40, b=10))
                st.plotly_chart(fig_dist, theme="streamlit", use_container_width=True)
else:
    st.info("👈 Entrez vos tickers dans la barre latérale et cliquez sur 'Lancer l'Optimisation' pour voir les résultats.")
