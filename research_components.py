"""
AI Research Team - tools, agents, tasks and crew.

Six CrewAI agents plan, research, analyse, review and write a report.
For speed, web and journal searches run first in plain Python (in parallel,
no AI tokens). Each agent then makes a single AI call using that evidence.
"""

import os
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Type

import requests
from pydantic import BaseModel, Field
from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool


# =====================================================
# AGENT PIPELINE (used by the app to show live progress)
# "role" must match the Agent role below exactly.
# "after" lists the agents that must finish first.
# Agents run one after another; consecutive agents use different
# Groq models so each model's per-minute limit is shared less.
# =====================================================

AGENT_PIPELINE = [
    {"key": "director", "icon": "🧭", "name": "Research Director",
     "role": "Research Director", "after": []},
    {"key": "web", "icon": "🌐", "name": "Web Researcher",
     "role": "Web Research Specialist", "after": ["director"]},
    {"key": "academic", "icon": "🎓", "name": "Academic Researcher",
     "role": "Academic Research Specialist", "after": ["web"]},
    {"key": "data", "icon": "📊", "name": "Data Analyst",
     "role": "Data and Economic Analyst", "after": ["web", "academic"]},
    {"key": "reviewer", "icon": "🔍", "name": "Critical Reviewer",
     "role": "Critical Research Reviewer", "after": ["web", "academic", "data"]},
    {"key": "writer", "icon": "✍️", "name": "Report Writer",
     "role": "Professional Research Report Writer", "after": ["reviewer"]},
]


# =====================================================
# 1. WEB SEARCH TOOL (Tavily)
# =====================================================

class WebSearchInput(BaseModel):
    query: str = Field(..., description="The topic or question to search on the web.")


class WebSearchTool(BaseTool):
    name: str = "Web Research Search"
    description: str = (
        "Searches the internet for relevant information, reports, statistics, "
        "policy documents and reliable web sources. Returns titles, URLs and content."
    )
    args_schema: Type[BaseModel] = WebSearchInput

    def _run(self, query: str) -> str:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return "Error: TAVILY_API_KEY is not configured."

        try:
            response = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": 4,
                    "include_answer": True,
                },
                timeout=45,
            )
            response.raise_for_status()
            data = response.json()

            output = []
            if data.get("answer"):
                output.append("SEARCH SUMMARY:\n" + data["answer"])

            for item in data.get("results", []):
                content = (item.get("content") or "")[:500]
                output.append(
                    f"Title: {item.get('title', 'N/A')}\n"
                    f"URL: {item.get('url', 'N/A')}\n"
                    f"Content: {content}"
                )

            return "\n\n".join(output) or "No useful web results found."

        except requests.RequestException as error:
            return f"Web search error: {error}"


# =====================================================
# 2. ACADEMIC SEARCH TOOL (Crossref)
# =====================================================

class AcademicSearchInput(BaseModel):
    query: str = Field(..., description="Academic research topic or keywords.")


class AcademicSearchTool(BaseTool):
    name: str = "Academic Research Search"
    description: str = (
        "Searches Crossref for academic publications, journal articles, "
        "authors, publication years and DOI links."
    )
    args_schema: Type[BaseModel] = AcademicSearchInput

    def _run(self, query: str) -> str:
        try:
            response = requests.get(
                "https://api.crossref.org/works",
                params={
                    "query": query,
                    "rows": 5,
                    "select": "title,author,published,container-title,DOI,URL,type",
                },
                timeout=45,
            )
            response.raise_for_status()
            items = response.json().get("message", {}).get("items", [])

            results = []
            for item in items:
                title = (item.get("title") or ["Unknown title"])[0]
                journal = (item.get("container-title") or ["Unknown journal"])[0]

                authors = []
                for author in item.get("author", [])[:5]:
                    name = " ".join(
                        p for p in [author.get("given", ""), author.get("family", "")] if p
                    )
                    if name:
                        authors.append(name)

                date_parts = item.get("published", {}).get("date-parts", [[]])[0]
                year = date_parts[0] if date_parts else "Unknown"

                results.append(
                    f"Title: {title}\n"
                    f"Authors: {', '.join(authors) or 'Not listed'}\n"
                    f"Journal: {journal}\n"
                    f"Year: {year}\n"
                    f"DOI: {item.get('DOI', 'Not available')}\n"
                    f"URL: {item.get('URL', 'Not available')}"
                )

            return "\n\n".join(results) or "No academic records found."

        except requests.RequestException as error:
            return f"Academic search error: {error}"


# =====================================================
# 3. DATA ANALYSIS TOOL
# =====================================================

class DataAnalysisInput(BaseModel):
    numbers: str = Field(
        ..., description="Comma-separated numerical values, for example 10,20,30,40."
    )


class DataAnalysisTool(BaseTool):
    name: str = "Descriptive Data Analysis"
    description: str = (
        "Calculates count, total, mean, median, minimum, maximum and "
        "standard deviation from a list of numerical values."
    )
    args_schema: Type[BaseModel] = DataAnalysisInput

    def _run(self, numbers: str) -> str:
        try:
            values = [float(v.strip()) for v in numbers.split(",") if v.strip()]
            if not values:
                return "No numerical values were provided."

            result = (
                f"Number of observations: {len(values)}\n"
                f"Total: {sum(values):,.2f}\n"
                f"Mean: {statistics.mean(values):,.2f}\n"
                f"Median: {statistics.median(values):,.2f}\n"
                f"Minimum: {min(values):,.2f}\n"
                f"Maximum: {max(values):,.2f}\n"
            )
            if len(values) > 1:
                result += f"Standard deviation (sample): {statistics.stdev(values):,.2f}\n"
            return result

        except ValueError:
            return "Error: Please provide valid comma-separated numbers."


# =====================================================
# 4. RESEARCH PLANNING TOOL
# =====================================================

class PlanningInput(BaseModel):
    topic: str = Field(..., description="The research topic.")


class ResearchPlanningTool(BaseTool):
    name: str = "Research Planning Tool"
    description: str = (
        "Creates a preliminary checklist of research dimensions for a topic."
    )
    args_schema: Type[BaseModel] = PlanningInput

    def _run(self, topic: str) -> str:
        return f"""
Prepare a research plan for: {topic}

Consider these research dimensions:
1. Background and introduction
2. Definition and scope of the problem
3. Historical development and current situation
4. Key concepts and theoretical framework
5. Relevant government policies and institutional context
6. International evidence and comparative experiences
7. Academic literature and previous research
8. Available statistics and quantitative evidence
9. Challenges, gaps and limitations
10. Policy options and recommendations

Use credible sources, record source URLs, distinguish facts from
assumptions, and identify evidence gaps.
"""


# =====================================================
# 5. REPORT QUALITY TOOL
# =====================================================

class ReportQualityInput(BaseModel):
    report: str = Field(..., description="The draft research report.")


class ReportQualityTool(BaseTool):
    name: str = "Report Quality Checker"
    description: str = (
        "Checks a research report for essential sections and basic structure."
    )
    args_schema: Type[BaseModel] = ReportQualityInput

    def _run(self, report: str) -> str:
        required = ["introduction", "methodology", "findings", "recommendations", "references"]
        missing = [s for s in required if s not in report.lower()]

        if missing:
            return "Quality check: please add or review these sections: " + ", ".join(missing)

        return (
            "Basic structural check passed. This does not verify factual "
            "accuracy, citation validity or the quality of the evidence."
        )


# =====================================================
# 6. GATHER EVIDENCE (fast, no AI calls)
# =====================================================

def _clean_for_prompt(text: str, limit: int) -> str:
    """Remove curly braces (they break CrewAI templates) and cut length."""
    text = text.replace("{", "(").replace("}", ")")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:limit]


def gather_evidence(topic: str, region: str) -> dict:
    """Run web and academic searches at the same time."""
    web = WebSearchTool()
    academic = AcademicSearchTool()

    jobs = {
        "web_main": (web._run, f"{topic} {region}"),
        "web_data": (web._run, f"{topic} {region} statistics official report data"),
        "academic": (academic._run, topic),
    }

    results = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {name: pool.submit(func, arg) for name, (func, arg) in jobs.items()}
        for name, future in futures.items():
            try:
                results[name] = future.result(timeout=60)
            except Exception as error:  # noqa: BLE001
                results[name] = f"Search failed: {error}"

    web_text = results["web_main"] + "\n\n" + results["web_data"]
    return {
        "web_evidence": _clean_for_prompt(web_text, 6000),
        "academic_evidence": _clean_for_prompt(results["academic"], 3000),
    }


# =====================================================
# 7. THE SIX AGENTS (one AI call each, no tools)
# =====================================================

def create_agents(model_a, model_b):
    """Alternate two models so neither hits its per-minute limit as quickly."""

    def make(role, goal, backstory, llm):
        return Agent(role=role, goal=goal, backstory=backstory, llm=llm,
                     tools=[], verbose=False, allow_delegation=False, max_iter=2)

    director = make(
        "Research Director",
        "Develop a clear, focused research plan for the team.",
        "You are an experienced research director in economics, public policy "
        "and multidisciplinary research management.",
        model_a,
    )
    web_researcher = make(
        "Web Research Specialist",
        "Extract credible, current findings from web search results.",
        "You are a professional web researcher. You report findings with their "
        "exact source URLs and never invent sources.",
        model_b,
    )
    academic_researcher = make(
        "Academic Research Specialist",
        "Summarise relevant academic publications and research gaps.",
        "You are an academic researcher. You give DOI references and say clearly "
        "when only metadata (not the full paper) is available.",
        model_a,
    )
    data_analyst = make(
        "Data and Economic Analyst",
        "Identify and interpret the key numbers in the evidence.",
        "You are an experienced economist. You use only figures actually found "
        "in the evidence and never invent data.",
        model_b,
    )
    critical_reviewer = make(
        "Critical Research Reviewer",
        "Find unsupported claims, weak sources and evidence gaps.",
        "You are an independent research reviewer who challenges assumptions.",
        model_a,
    )
    report_writer = make(
        "Professional Research Report Writer",
        "Write a clear, evidence-based research report from the team's work.",
        "You are a professional policy and research report writer. You never "
        "fabricate references or data.",
        model_b,
    )
    return director, web_researcher, academic_researcher, data_analyst, critical_reviewer, report_writer


# =====================================================
# 8. BUILD THE RESEARCH CREW
# Inputs: topic, depth, report_length, audience, region,
# citation_style, web_evidence, academic_evidence
# =====================================================

def build_research_crew(model_a, model_b, task_callback: Optional[Callable] = None):

    (director, web_researcher, academic_researcher,
     data_analyst, critical_reviewer, report_writer) = create_agents(model_a, model_b)

    planning_task = Task(
        description="""
        Create a research plan for the topic: {topic}
        Depth: {depth}. Geographic focus: {region}. Audience: {audience}.
        List 4-6 key research questions and the evidence needed for each.
        """,
        expected_output="A concise research plan (maximum 200 words).",
        agent=director,
    )

    web_task = Task(
        description="""
        Topic: {topic} (focus: {region})

        Below are web search results. Extract the most important, credible
        findings that answer the research plan. Give each finding with its
        source title and exact URL. Ignore weak or irrelevant results.
        If a search failed, say so briefly.

        WEB SEARCH RESULTS:
        {web_evidence}
        """,
        expected_output="A web research brief (maximum 350 words) with findings and exact URLs.",
        agent=web_researcher,
        context=[planning_task],
    )

    academic_task = Task(
        description="""
        Topic: {topic}

        Below are academic search results from Crossref. Select the most relevant
        publications (up to 6) and explain briefly what each is likely to cover.
        Give authors, year, journal and DOI. Do not claim to have read full papers.

        ACADEMIC SEARCH RESULTS:
        {academic_evidence}
        """,
        expected_output="An academic brief (maximum 300 words) with citation details and DOIs.",
        agent=academic_researcher,
        context=[planning_task],
    )

    data_task = Task(
        description="""
        From the web and academic briefs on {topic}, pick out the key numbers
        (statistics, percentages, amounts, trends). Present them in a Markdown
        table with columns: Indicator | Value | Year | Source.
        Use only figures that appear in the briefs. Note any data limitations.
        """,
        expected_output="A data note (maximum 250 words) with a Markdown table of key figures.",
        agent=data_analyst,
        context=[web_task, academic_task],
    )

    review_task = Task(
        description="""
        Critically review the team's findings on {topic}.
        Identify unsupported claims, weak or outdated sources, contradictions,
        evidence gaps and limitations. Suggest how the report should handle them.
        """,
        expected_output="A critical review (maximum 250 words).",
        agent=critical_reviewer,
        context=[web_task, academic_task, data_task],
    )

    writing_task = Task(
        description="""
        Write a complete, professional research report on: {topic}

        Report length: {report_length}
        Depth: {depth}. Audience: {audience}. Geographic focus: {region}.
        Citation style: {citation_style}

        Use Markdown with this structure (## for main sections):
        # Title
        ## Executive Summary
        ## Introduction and Background
        ## Research Objectives and Scope
        ## Methodology
        ## Literature Review
        ## Findings and Analysis (include the table of key figures if available)
        ## Critical Discussion
        ## Conclusions
        ## Recommendations
        ## References (in {citation_style} style, with URLs or DOIs)

        Write in a tone suitable for {audience}. Use only the sources and
        figures found by the team, and follow the reviewer's advice.
        Do not invent statistics or references. Stay within the requested length.
        Return only the report in Markdown.
        """,
        expected_output="A complete, well-formatted research report in Markdown.",
        agent=report_writer,
        context=[web_task, academic_task, data_task, review_task],
    )

    return Crew(
        agents=[director, web_researcher, academic_researcher,
                data_analyst, critical_reviewer, report_writer],
        tasks=[planning_task, web_task, academic_task,
               data_task, review_task, writing_task],
        process=Process.sequential,
        verbose=False,
        task_callback=task_callback,
    )
