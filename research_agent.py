import os
from datetime import date

# Turn off CrewAI telemetry and tracing (must be set before importing crewai)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from ddgs import DDGS


def run_research(topic: str, api_key: str) -> str:
    """Run one research agent on a topic and return a Markdown report."""

    # Created inside the function so the search limit resets for every report
    @tool("web_search", max_usage_count=3)
    def web_search(query: str) -> str:
        """Search the web with DuckDuckGo. Input is a short search query."""
        try:
            results = DDGS().text(query, max_results=4)
        except Exception as e:
            return f"Search failed: {e}"
        # Short snippets keep us inside Groq's free token limit
        return "\n\n".join(
            f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body'][:300]}"
            for r in results
        )

    # We use Groq's OpenAI-compatible API. The double "openai/" is on purpose:
    # the first picks CrewAI's provider, the rest is the Groq model name.
    llm = LLM(
        model="openai/openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0.2,
        max_tokens=3000,
        reasoning_effort="low",
        max_retries=6,  # waits and retries if you hit the rate limit
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Write accurate, clear research reports backed by web sources",
        backstory="You check facts with web searches and never invent sources.",
        tools=[web_search],
        llm=llm,
        allow_delegation=False,
        max_iter=6,
        verbose=True,
    )

    task = Task(
        description=(
            "Today is {today}. Research this topic: {topic}\n"
            "Use web_search 2 or 3 times with different queries. "
            "Base the report only on what the searches return. "
            "If the searches fail, say so instead of guessing."
        ),
        expected_output=(
            "A Markdown report of about 600 words with: a title, Summary, "
            "Key Findings, Challenges, Outlook, and Sources (real URLs only)."
        ),
        agent=researcher,
    )

    crew = Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        tracing=False,
    )

    result = crew.kickoff(inputs={"topic": topic, "today": str(date.today())})
    return result.raw
