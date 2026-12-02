from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from tools import web_search, scrape_website
from dotenv import load_dotenv

load_dotenv()

mistral = ChatMistralAI(model="ministral-3b-2512", temperature=0)

# First agent
def build_search_agent():
    return create_agent(
        model=mistral,
        tools=[web_search],
    )

#second agent
def build_summarize_agent():
    return create_agent(
        model=mistral,
        tools=[scrape_website],
        system_prompt=(
            "You read web pages for a research pipeline. "
            "Choose the most relevant URL from the search results and call scrape_website. "
            "If the tool returns an error, including HTTP 403, call it again with the next URL. "
            "Try up to 3 different URLs. "
            "Reply with the scraped text and the URL it came from. "
            "Do not replace a failed scrape with your own knowledge. "
            "If every URL fails, list each URL and the error."
        ),
    )

# writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | mistral | StrOutputParser()

# critics chain
critics_prompt = ChatPromptTemplate.from_messages([
     ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critics_chain = critics_prompt | mistral | StrOutputParser()