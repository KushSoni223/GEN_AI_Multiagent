from agents import build_search_agent, build_summarize_agent, writer_chain, critics_chain

def run_research_pipeline(topic: str) -> dict:

    state = {}

    print("\n"+" = "*50)
    print("step 1: search agent is working...")
    print(" = "*50+"\n")

    search_agent = build_search_agent()
    search_result = search_agent.invoke({"messages": [("user", f"Search for recent and relevant information on the topic: {topic}")]})
    state["search_results"] = search_result["messages"][-1].content

    print("\n Search results:", state["search_results"])

    # setp-2 - Reader agent
    print("\n"+" = "*50)
    print("step 2: reader agent is srapping top resources...")
    print(" = "*50+"\n")

    reader_agent = build_summarize_agent()
    reader_result = reader_agent.invoke({
    "messages": [("user",
        f"Based on the following search results about {topic}, "
        f"pick the most relevant URL and scrape it for deeper content.\n\n"
        f"Search Results:\n{state['search_results']}"
        )]
    })
    state["scrapped_content"] = reader_result["messages"][-1].content

    print("\n scrapped results:", state["scrapped_content"])

    # step -3 Writer chain
    print("\n"+" = "*50)
    print("step 3: writer chain is working...")
    print(" = "*50+"\n")

    reseach_combined = (
        f"SEARCH RESULTS: \n{state['search_results']}\n\n"
        f"DETAILED SCRAPPED CONTENT: \n{state['scrapped_content']}\n\n"
    )

    writer_result = writer_chain.invoke({"topic": topic, "research": reseach_combined})
    state["report"] = writer_result

    print("\n Report:", state["report"])

    # step -4 Critics chain
    print("\n"+" = "*50)
    print("step 4: critics chain is reviewing the report...")
    print(" = "*50+"\n")

    critics_result = critics_chain.invoke({"report": state["report"]})
    state["feedback"] = critics_result
    print("\n Critics Review:\n", state["feedback"])

    return state

if __name__ == "__main__":
    topic = input("Enter the topic for research: ")
    result = run_research_pipeline(topic)