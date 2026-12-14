"""
AI Research Team - tools, agents, tasks and crew.

Six CrewAI agents plan, research, analyse, review and write a report.
Outputs are kept short so each request fits Groq free-tier limits.
"""

import os
import statistics
from typing import Callable, Optional, Type

import requests
from pydantic import BaseModel, Field
from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool


# =====================================================
# AGENT PIPELINE (used by the app to show live progress)
# "role" must match the Agent role below exactly.
# "after" lists the agents that must finish first.
# Agents run one after another to stay within Groq's free-tier
# limit of tokens per minute.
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
# 6. THE SIX AGENTS
# =====================================================

def create_agents(fast_llm, smart_llm):
    """Fast model for research steps, stronger model for review and writing."""

    web_tool = WebSearchTool()
    academic_tool = AcademicSearchTool()

    director = Agent(
        role="Research Director",
        goal=(
            "Develop a clear research plan and make sure every agent works "
            "towards the same research objectives."
        ),
        backstory=(
            "You are an experienced research director with expertise in economics, "
            "public policy, academic research and multidisciplinary research management."
        ),
        tools=[ResearchPlanningTool()],
        llm=fast_llm, verbose=False, allow_delegation=False, max_iter=5,
    )

    web_researcher = Agent(
        role="Web Research Specialist",
        goal=(
            "Find credible and current information from government websites, "
            "international institutions and research organisations."
        ),
        backstory=(
            "You are a professional web researcher. You collect evidence, record "
            "exact source URLs and never invent sources."
        ),
        tools=[web_tool],
        llm=fast_llm, verbose=False, allow_delegation=False, max_iter=4,
    )

    academic_researcher = Agent(
        role="Academic Research Specialist",
        goal=(
            "Identify relevant academic publications, theories, empirical "
            "findings and research gaps."
        ),
        backstory=(
            "You are an academic researcher experienced in literature reviews. "
            "You provide DOI references and say clearly when only metadata is available."
        ),
        tools=[academic_tool],
        llm=fast_llm, verbose=False, allow_delegation=False, max_iter=4,
    )

    data_analyst = Agent(
        role="Data and Economic Analyst",
        goal=(
            "Analyse numerical evidence, identify trends and give statistical "
            "and economic interpretations."
        ),
        backstory=(
            "You are an experienced economist and data analyst. You use only "
            "data actually found by the team and never invent figures."
        ),
        tools=[DataAnalysisTool()],
        llm=fast_llm, verbose=False, allow_delegation=False, max_iter=5,
    )

    critical_reviewer = Agent(
        role="Critical Research Reviewer",
        goal=(
            "Evaluate the quality of the findings, identify unsupported claims "
            "and check references."
        ),
        backstory=(
            "You are an independent research reviewer. You challenge assumptions, "
            "find contradictory evidence and highlight limitations."
        ),
        tools=[web_tool, academic_tool],
        llm=smart_llm, verbose=False, allow_delegation=False, max_iter=3,
    )

    report_writer = Agent(
        role="Professional Research Report Writer",
        goal=(
            "Prepare a comprehensive, evidence-based research report using the "
            "findings of all agents."
        ),
        backstory=(
            "You are a professional policy and research report writer. You write "
            "clear, well-structured reports and never fabricate references or data."
        ),
        tools=[],
        llm=smart_llm, verbose=False, allow_delegation=False, max_iter=3,
    )

    return director, web_researcher, academic_researcher, data_analyst, critical_reviewer, report_writer


# =====================================================
# 7. BUILD THE RESEARCH CREW
# Inputs used in tasks: topic, depth, report_length,
# audience, region, citation_style
# =====================================================

def build_research_crew(fast_llm, smart_llm,
                        task_callback: Optional[Callable] = None,
                        max_rpm: int = 10):

    (director, web_researcher, academic_researcher,
     data_analyst, critical_reviewer, report_writer) = create_agents(fast_llm, smart_llm)

    planning_task = Task(
        description="""
        Develop a research plan for the topic: {topic}
        Research depth: {depth}
        Geographic focus: {region}
        Target audience: {audience}

        Use the planning tool. Identify 4-6 key research questions and the
        evidence needed to answer them. Do not present assumptions as facts.
        """,
        expected_output="A concise research plan (maximum 250 words) with key questions and evidence needs.",
        agent=director,
    )

    web_task = Task(
        description="""
        Research the topic: {topic}, with a focus on {region}.

        Follow the research plan. Search for recent government reports, policy
        documents, statistics from official bodies and credible institutions.
        For every finding, give the source title and its exact URL.
        Clearly mark any information that could not be verified.
        """,
        expected_output="A web research brief (maximum 350 words) with key findings, numbers and exact source URLs.",
        agent=web_researcher,
        context=[planning_task],
    )

    academic_task = Task(
        description="""
        Find academic literature relevant to: {topic} (focus: {region}).

        List publications with authors, journal, year and DOI link.
        Do not claim to have read full papers when only metadata is available.
        """,
        expected_output="An academic literature brief (maximum 350 words) listing up to 6 publications with citation details and DOIs.",
        agent=academic_researcher,
        context=[planning_task],
    )

    data_task = Task(
        description="""
        Examine the numerical evidence found by the web and academic researchers
        on {topic}. Use the data analysis tool only when real numerical
        observations are available. Never invent or estimate missing data.
        Present key figures in a Markdown table where possible, with sources,
        and explain the data limitations.
        """,
        expected_output="A data analysis note (maximum 300 words) with a table of key figures and their sources.",
        agent=data_analyst,
        context=[web_task, academic_task],
    )

    review_task = Task(
        description="""
        Critically review all findings on {topic}.
        Identify unsupported claims, inconsistencies, weak sources, evidence
        gaps and limitations. Verify the most important claims where possible.
        """,
        expected_output="A critical review (maximum 300 words) listing strengths, weaknesses and gaps in the evidence.",
        agent=critical_reviewer,
        context=[web_task, academic_task, data_task],
    )

    writing_task = Task(
        description="""
        Write a complete, professional research report on: {topic}

        Research depth: {depth}
        Report length: {report_length}
        Target audience: {audience}
        Geographic focus: {region}
        Citation style: {citation_style}

        Use this structure with Markdown headings (## for main sections):
        # Title
        ## Executive Summary
        ## Introduction and Background
        ## Research Objectives and Scope
        ## Methodology
        ## Literature Review
        ## Findings and Analysis (include a Markdown table of key figures if data exists)
        ## Critical Discussion
        ## Conclusions
        ## Recommendations
        ## References (in {citation_style} style, with URLs or DOIs)

        Write in a tone suitable for {audience}.
        Use only sources found by the team. Do not invent statistics, citations
        or references. Stay within the requested report length.
        Return only the report in Markdown.
        """,
        expected_output="A complete, well-formatted research report in Markdown.",
        agent=report_writer,
        context=[planning_task, web_task, academic_task, data_task, review_task],
    )

    return Crew(
        agents=[director, web_researcher, academic_researcher,
                data_analyst, critical_reviewer, report_writer],
        tasks=[planning_task, web_task, academic_task,
               data_task, review_task, writing_task],
        process=Process.sequential,
        verbose=False,
        max_rpm=max_rpm,
        task_callback=task_callback,
    )
