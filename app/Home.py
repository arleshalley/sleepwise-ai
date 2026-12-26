import streamlit as st

st.set_page_config(
    page_title="SLEEPWISE AI",
    page_icon="🌙",
    layout="wide"
)

st.title("🌙 SLEEPWISE AI")

st.subheader(
    "AI-Powered Adult Sleep Health Assessment"
)

st.markdown("""
Welcome to SLEEPWISE AI.

An explainable machine learning application
for exploring sleep health and behavioral patterns.
""")

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Project Status",
        value="Development"
    )

with col2:
    st.metric(
        label="ML Models",
        value="0"
    )

with col3:
    st.metric(
        label="Version",
        value="0.1.0"
    )

st.info(
    "The machine learning prediction engine "
    "is currently under development."
)

st.caption(
    "SLEEPWISE AI | Healthcare AI Research Project"
)