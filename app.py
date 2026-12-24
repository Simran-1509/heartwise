"""Local Streamlit entry point. Start with python -m streamlit run app.py."""
import streamlit as st
import streamlit.components.v1 as components

from build import portable

st.set_page_config(page_title="HeartWise V2", page_icon=":material/ecg_heart:", layout="wide")
# Fit the local component to the browser viewport. The document handles its own
# responsive layout and scroll, isolated from Streamlit's default typography.
st.html("""<style>
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {display:none!important}
[data-testid="stMainBlockContainer"] {max-width:none!important;padding:0!important}
[data-testid="stMain"], [data-testid="stAppViewContainer"] {background:#f3f7f8}
iframe[title="st.iframe"], iframe[data-testid="stIFrame"] {display:block;height:100vh!important;height:100dvh!important;border:0}
</style>""")
components.html(portable(), height=850, scrolling=True)
