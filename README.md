# 🏦 Master Finance Studio

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit-app-studio.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Une suite analytique interactive conçue pour les professionnels de la finance, les quants et les étudiants en master finance. Cette plateforme regroupe des outils allant du snapshot de marché en temps réel au pricing d'options exotiques par Monte Carlo.

## 🚀 Installation Rapide

```bash
# 1. Cloner le dépôt
git clone https://github.com/Bibobrt/Master-Finance-Studio.git
cd Master-Finance-Studio/streamlit-app-studio

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer l'application
streamlit run app.py
```

## 🛠️ Modules de l'Application

### 🌍 Marché & Portefeuille

* **Market Snapshot** : Tableaux de bord financiers (Indices, Forex, Taux souverains, Inflation YoY, Swaps).
* **Stock Dashboard** : Analyse technique, fondamentaux et graphiques historiques par ticker.
* **Portfolio Optimizer** : Optimisation de Markowitz, frontière efficiente et calcul du ratio de Sharpe optimal.

### 🧩 Pricing & Stratégies d'Options

* **Strategy Builder** : Simulateur multi-legs (Straddle, Condor, Spreads) avec visualisation du P&L instantané vs maturité.
* **Exotic Options Pricer** : Moteur Monte Carlo (GBM) avec éditeur de payoff Python (Asiatiques, Barrières, Lookbacks).
* **Black Scholes & Binomial** : Modèles de pricing analytiques et par arbre (Cox-Ross-Rubinstein) pour options Européennes et Américaines.

### ⚖️ Analyse de Risque & Grecques

* **Hedging & Gamma Scalping** : Simulateur de re-hedging dynamique pour comprendre la décomposition du P&L.
* **Options Sensitivities (Greeks)** : Analyse détaillée de Δ (Delta), Γ (Gamma), Θ (Theta), ν (Vega) et ρ (Rho).
* **3D Surfaces & Heatmaps** : Visualisation multidimensionelle des prix et des sensibilités.

### 🎲 Données & Simulations

* **Monte Carlo Studio** : Projection de trajectoires de prix et analyse du risque (VaR, Expected Shortfall).
* **Correlation Matrix** : Analyse des relations croisées entre actifs financiers.

## 🏗️ Architecture du Projet

* `app.py` : Entrée principale et système de navigation multi-pages.
* `branding.py` : Composants UI réutilisables (En-têtes, liens profil).
* `pages/` : Ensemble des modules métiers indépendants.
* `requirements.txt` : Liste exhaustive des bibliothèques nécessaires.

## 👤 Auteur

**Thibault Berton** – Étudiant en Master Finance / ESCP.
[LinkedIn](https://www.linkedin.com/in/thibault-berton/)
