import streamlit as st

def add_header_links():
    st.markdown(f"""
    <div style="position: fixed; top: 15px; right: 50px; display: flex; align-items: center; gap: 15px; z-index: 1000000; background-color: rgba(128, 128, 128, 0.1); padding: 5px 15px; border-radius: 30px; border: 1px solid rgba(128, 128, 128, 0.2); backdrop-filter: blur(10px);">
        <a href="https://github.com/Bibobrt/streamlit-app-studio" target="_blank" style="text-decoration: none; color: inherit; display: flex; align-items: center; gap: 8px;">
            <img src="https://github.githubassets.com/images/modules/logos_page/GitHub-Mark.png" width="24" style="opacity: 0.8;">
            <span style="font-size: 11px; font-weight: 600;">Code Source</span>
        </a>
        <a href="https://www.linkedin.com/in/thibault-berton/" target="_blank" style="text-decoration: none; color: inherit; display: flex; align-items: center; gap: 8px;">
            <img src="https://content.linkedin.com/content/dam/me/business/en-us/amp/brand-site/v2/bg/LI-Bug.svg.original.svg" width="24">
            <span style="font-size: 11px; font-weight: 600;">Thibault Berton</span>
        </a>
    </div>
    """, unsafe_allow_html=True)

def add_sidebar_links():
    st.sidebar.markdown(f"""
    <div style="display: flex; flex-direction: column; gap: 10px;">
        <a href="https://github.com/Bibobrt/streamlit-app-studio" target="_blank" style="display: flex; align-items:center; gap: 10px; text-decoration: none; color: inherit;">
            <img src="https://github.githubassets.com/images/modules/logos_page/GitHub-Mark.png" width="28">
            <span style="font-size: 13px;"><b>Dépôt GitHub</b></span>
        </a>
        <a href="https://www.linkedin.com/in/thibault-berton/" target="_blank" style="display: flex; align-items:center; gap: 10px; text-decoration: none; color: inherit;">
            <img src="https://content.linkedin.com/content/dam/me/business/en-us/amp/brand-site/v2/bg/LI-Bug.svg.original.svg" width="28">
            <span style="font-size: 13px;"><b>Thibault Berton</b> (ESCP)</span>
        </a>
    </div>
    """, unsafe_allow_html=True)
    st.sidebar.markdown("---")
