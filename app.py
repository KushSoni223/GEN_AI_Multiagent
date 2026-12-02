import streamlit as st
from agents import build_search_agent, build_summarize_agent, writer_chain, critics_chain

st.set_page_config(page_title="Research Agent", page_icon="🔎", layout="wide")

# ---------- Sidebar ----------
with st.sidebar:
    st.title("🔎 Research Agent")
    st.markdown(
        "A multi-agent research pipeline:\n\n"
        "1. **Search agent** finds recent sources\n"
        "2. **Reader agent** scrapes the best one\n"
        "3. **Writer chain** drafts the report\n"
        "4. **Critic chain** reviews the report"
    )
    st.divider()
    if st.button("Clear results", use_container_width=True):
        st.session_state.pop("result", None)
        st.session_state.pop("topic", None)
        st.rerun()

# ---------- Header ----------
st.title("Multi-Agent Research System")
st.caption("Enter a topic and let the agents research, write and review a report for you.")

topic = st.text_input(
    "Research topic",
    placeholder="e.g. Latest advances in solid-state batteries",
    value=st.session_state.get("topic", ""),
)
run = st.button("Run research", type="primary", disabled=not topic.strip())


# ---------- Pipeline (same steps as pipeline.py, with live UI progress) ----------
def run_with_ui(topic: str) -> dict:
    state = {}

    # Step 1: search
    with st.status("Step 1: Search agent is working...", expanded=True) as status:
        search_agent = build_search_agent()
        search_result = search_agent.invoke(
            {"messages": [("user", f"Search for recent and relevant information on the topic: {topic}")]}
        )
        state["search_results"] = search_result["messages"][-1].content
        st.markdown(state["search_results"])
        status.update(label="Step 1: Search complete", state="complete", expanded=False)

    # Step 2: reader
    with st.status("Step 2: Reader agent is scraping top resources...", expanded=True) as status:
        reader_agent = build_summarize_agent()
        reader_result = reader_agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        f"Based on the following search results about {topic}, "
                        f"pick the most relevant URL and scrape it for deeper content.\n\n"
                        f"Search Results:\n{state['search_results']}",
                    )
                ]
            }
        )
        state["scrapped_content"] = reader_result["messages"][-1].content
        st.markdown(state["scrapped_content"])
        status.update(label="Step 2: Scraping complete", state="complete", expanded=False)

    # Step 3: writer
    with st.status("Step 3: Writer is drafting the report...", expanded=False) as status:
        research_combined = (
            f"SEARCH RESULTS: \n{state['search_results']}\n\n"
            f"DETAILED SCRAPPED CONTENT: \n{state['scrapped_content']}\n\n"
        )
        state["report"] = writer_chain.invoke({"topic": topic, "research": research_combined})
        status.update(label="Step 3: Report drafted", state="complete")

    # Step 4: critic
    with st.status("Step 4: Critic is reviewing the report...", expanded=False) as status:
        state["feedback"] = critics_chain.invoke({"report": state["report"]})
        status.update(label="Step 4: Review complete", state="complete")

    return state


# ---------- Run ----------
if run:
    st.session_state["topic"] = topic.strip()
    try:
        st.session_state["result"] = run_with_ui(topic.strip())
    except Exception as e:
        st.session_state.pop("result", None)
        st.error(f"The pipeline failed: {e}")

# ---------- Results ----------
result = st.session_state.get("result")
if result:
    st.divider()
    st.success("Research complete!")

    tab_report, tab_feedback, tab_search, tab_scrape = st.tabs(
        ["📄 Report", "🧐 Critic feedback", "🔍 Search results", "🌐 Scraped content"]
    )

    with tab_report:
        st.markdown(result["report"])
        st.download_button(
            "Download report (.md)",
            data=str(result["report"]),
            file_name="research_report.md",
            mime="text/markdown",
        )

    with tab_feedback:
        st.markdown(result["feedback"])

    with tab_search:
        st.markdown(result["search_results"])

    with tab_scrape:
        st.markdown(result["scrapped_content"])