import streamlit as st

from research_agent import run_research

st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("AI Research Agent")
st.write("Enter a topic. The agent searches the web and writes a report.")

# The key is stored in Streamlit Cloud "Secrets", never in your code
try:
    api_key = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error("Add GROQ_API_KEY in your app's Settings, under Secrets.")
    st.stop()

topic = st.text_input("Research topic", placeholder="e.g. Solid-state batteries")

if st.button("Write report", type="primary"):
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        with st.spinner("Researching... this can take a minute or two."):
            try:
                st.session_state.report = run_research(topic.strip(), api_key)
                st.session_state.topic = topic.strip()
            except Exception as e:
                st.error(f"Something went wrong: {e}")

# session_state keeps the report on screen after you click Download
if "report" in st.session_state:
    st.markdown(st.session_state.report)
    st.download_button(
        "Download report",
        data=st.session_state.report,
        file_name="research_report.md",
        mime="text/markdown",
    )
