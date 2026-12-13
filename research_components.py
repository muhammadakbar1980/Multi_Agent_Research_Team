import os
import requests
import statistics

from typing import Type
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool

# =====================================================
# 1. WEB SEARCH TOOL
# =====================================================

class WebSearchInput(BaseModel):
    query: str = Field(description="Topic to search on the internet")


class WebSearchTool(BaseTool):
    name: str = "Web Research Search"
    description: str = "Searches the internet for research information."
    args_schema: Type[BaseModel] = WebSearchInput

    def _run(self, query: str) -> str:
        api_key = os.getenv("TAVILY_API_KEY")

        if not api_key:
            return "TAVILY_API_KEY is missing."

        try:
            response = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": 6
                },
                timeout=45
            )
            response.raise_for_status()
            data = response.json()

            results = []
            if data.get("answer"):
                results.append("Summary: " + data["answer"])

            for item in data.get("results", []):
                results.append(
                    f"Title: {item.get('title')}\n"
                    f"URL: {item.get('url')}\n"
                    f"Content: {item.get('content')}"
                )

            return "\n\n".join(results) or "No results found."

        except Exception as error:
            return f"Web search error: {error}"


# =====================================================
# 2. ACADEMIC SEARCH TOOL
# =====================================================

class AcademicSearchInput(BaseModel):
    query: str = Field(description="Academic research topic")


class AcademicSearchTool(BaseTool):
    name: str = "Academic Research Search"
    description: str = "Searches Crossref for academic publications."
    args_schema: Type[BaseModel] = AcademicSearchInput

    def _run(self, query: str) -> str:
        try:
            response = requests.get(
                "https://api.crossref.org/works",
                params={
                    "query": query,
                    "rows": 8
                },
                timeout=45
            )
            response.raise_for_status()

            items = response.json()["message"]["items"]
            results = []

            for item in items:
                title = (item.get("title") or ["Unknown"])[0]
                journal = (item.get("container-title") or ["Unknown"])[0]
                authors = [
                    " ".join(filter(None, [
                        author.get("given", ""),
                        author.get("family", "")
                    ]))
                    for author in item.get("author", [])[:5]
                ]

                date_parts = item.get(
                    "published", {}
                ).get("date-parts", [[]])[0]

                year = date_parts[0] if date_parts else "Unknown"

                results.append(
                    f"Title: {title}\n"
                    f"Authors: {', '.join(authors)}\n"
                    f"Journal: {journal}\n"
                    f"Year: {year}\n"
                    f"DOI: {item.get('DOI', 'Not available')}\n"
                    f"URL: {item.get('URL', 'Not available')}"
                )

            return "\n\n".join(results) or "No academic records found."

        except Exception as error:
            return f"Academic search error: {error}"


# =====================================================
# 3. DATA ANALYSIS TOOL
# =====================================================

class DataAnalysisInput(BaseModel):
    numbers: str = Field(
        description="Comma-separated numerical values"
    )


class DataAnalysisTool(BaseTool):
    name: str = "Descriptive Data Analysis"
    description: str = "Calculates descriptive statistics."
    args_schema: Type[BaseModel] = DataAnalysisInput

    def _run(self, numbers: str) -> str:
        try:
            values = [
                float(x.strip())
                for x in numbers.split(",")
                if x.strip()
            ]

            if not values:
                return "No numerical values provided."

            result = (
                f"Count: {len(values)}\n"
                f"Total: {sum(values):,.2f}\n"
                f"Mean: {statistics.mean(values):,.2f}\n"
                f"Median: {statistics.median(values):,.2f}\n"
                f"Minimum: {min(values):,.2f}\n"
                f"Maximum: {max(values):,.2f}\n"
            )

            if len(values) > 1:
                result += (
                    f"Standard deviation: "
                    f"{statistics.stdev(values):,.2f}"
                )

            return result

        except ValueError:
            return "Please provide valid comma-separated numbers."


# =====================================================
# 4. RESEARCH PLANNING TOOL
# =====================================================

class PlanningInput(BaseModel):
    topic: str = Field(description="Research topic")


class ResearchPlanningTool(BaseTool):
    name: str = "Research Planning Tool"
    description: str = "Develops a preliminary research checklist."
    args_schema: Type[BaseModel] = PlanningInput

    def _run(self, topic: str) -> str:
        return f"""
Research topic: {topic}

Research dimensions:

1. Background and introduction
2. Research problem and objectives
3. Historical development
4. Theoretical framework
5. Government policies and institutional context
6. International experiences
7. Academic literature
8. Available statistics
9. Challenges and evidence gaps
10. Policy recommendations

Use credible sources and distinguish facts from assumptions.
"""


# =====================================================
# 5. REPORT QUALITY TOOL
# =====================================================

class ReportQualityInput(BaseModel):
    report: str = Field(description="Draft research report")


class ReportQualityTool(BaseTool):
    name: str = "Report Quality Checker"
    description: str = "Checks the structure of a research report."
    args_schema: Type[BaseModel] = ReportQualityInput

    def _run(self, report: str) -> str:
        required_sections = [
            "introduction",
            "methodology",
            "findings",
            "recommendations",
            "references"
        ]

        missing = [
            section for section in required_sections
            if section not in report.lower()
        ]

        if missing:
            return "Please review missing sections: " + ", ".join(missing)

        return (
            "Basic structural check passed. "
            "This does not verify factual accuracy or references."
        )


# =====================================================
# 6. THE SIX AGENTS
# =====================================================

def create_research_director(llm, planning_tool):
    return Agent(
        role="Research Director",
        goal=(
            "Develop a clear research plan, coordinate the research "
            "process and ensure that all agents work towards the "
            "same research objectives."
        ),
        backstory=(
            "You are an experienced research director with expertise "
            "in economics, public policy, academic research and "
            "multidisciplinary research management."
        ),
        tools=[planning_tool], llm=llm, verbose=True, allow_delegation=False
    )


def create_web_researcher(llm, web_tool):
    return Agent(
        role="Web Research Specialist",
        goal=(
            "Find credible and current information from government "
            "websites, institutions and research organisations."
        ),
        backstory=(
            "You are a professional web researcher. You collect evidence, "
            "verify source URLs and identify relevant publications."
        ),
        tools=[web_tool], llm=llm, verbose=False, allow_delegation=False
    )


def create_academic_researcher(llm, academic_tool):
    return Agent(
        role="Academic Research Specialist",
        goal=(
            "Identify relevant academic publications, theories, "
            "empirical findings and research gaps."
        ),
        backstory=(
            "You are an academic researcher experienced in literature "
            "reviews and scholarly publications. You provide DOI references "
            "and disclose when full text is unavailable."
        ),
        tools=[academic_tool], llm=llm, verbose=False, allow_delegation=False
    )


def create_data_analyst(llm, data_tool):
    return Agent(
        role="Data and Economic Analyst",
        goal=(
            "Analyse numerical evidence, identify trends and provide "
            "statistical and economic interpretations."
        ),
        backstory=(
            "You are an experienced economist and data analyst. You use "
            "actual available data and never invent observations or "
            "statistical findings."
        ),
        tools=[data_tool], llm=llm, verbose=False, allow_delegation=False
    )


def create_critical_reviewer(llm, web_tool, academic_tool):
    return Agent(
        role="Critical Research Reviewer",
        goal=(
            "Evaluate the quality of research findings, identify "
            "unsupported claims and check references."
        ),
        backstory=(
            "You are an independent research reviewer. You challenge "
            "assumptions, identify contradictory evidence and highlight "
            "research limitations."
        ),
        tools=[web_tool, academic_tool], llm=llm, verbose=False, allow_delegation=False
    )


def create_report_writer(llm, quality_tool):
    return Agent(
        role="Professional Research Report Writer",
        goal=(
            "Prepare a comprehensive, evidence-based research report "
            "using the findings of all agents."
        ),
        backstory=(
            "You are a professional policy and research report writer. "
            "You prepare structured reports with executive summaries, "
            "findings, conclusions and practical recommendations. "
            "You never fabricate references or data."
        ),
        tools=[quality_tool], llm=llm, verbose=False, allow_delegation=False
    )


# =====================================================
# 7. BUILD THE RESEARCH CREW
# =====================================================

def build_research_crew(llm):

    # Create tools
    web_tool = WebSearchTool()
    academic_tool = AcademicSearchTool()
    data_tool = DataAnalysisTool()
    planning_tool = ResearchPlanningTool()
    quality_tool = ReportQualityTool()

    # Create agents
    director = create_research_director(llm, planning_tool)

    web_researcher = create_web_researcher(
        llm, web_tool
    )

    academic_researcher = create_academic_researcher(
        llm, academic_tool
    )

    data_analyst = create_data_analyst(
        llm, data_tool
    )

    critical_reviewer = create_critical_reviewer(
        llm, web_tool, academic_tool
    )

    report_writer = create_report_writer(
        llm, quality_tool
    )

    # Task 1: Research planning
    planning_task = Task(
        description="""
        Develop a research plan for {topic}.
        Use the planning tool.
        Consider the requested research depth: {depth}.
        Identify research questions and evidence requirements.
        """,
        expected_output="A structured research plan.",
        agent=director
    )

    # Task 2: Web research
    web_task = Task(
        description="""
        Research {topic} using credible websites,
        government reports, policy documents and statistics.
        Provide findings and source URLs.
        """,
        expected_output="A web research brief with source URLs.",
        agent=web_researcher,
        context=[planning_task]
    )

    # Task 3: Academic research
    academic_task = Task(
        description="""
        Find academic literature relevant to {topic}.
        Identify publications, authors, journals, years and DOI links.
        Do not claim to have read full papers when only metadata is available.
        """,
        expected_output="An academic literature review brief.",
        agent=academic_researcher,
        context=[planning_task]
    )

    # Task 4: Data analysis
    data_task = Task(
        description="""
        Examine numerical evidence from the research.
        Use the data analysis tool when actual numerical observations
        are available. Do not invent or fabricate data.
        Explain any data limitations.
        """,
        expected_output="A data analysis note.",
        agent=data_analyst,
        context=[web_task, academic_task]
    )

    # Task 5: Critical review
    review_task = Task(
        description="""
        Critically review the research findings on {topic}.
        Identify unsupported claims, inconsistencies, evidence gaps
        and limitations. Verify important claims where possible.
        """,
        expected_output="A critical review of the evidence.",
        agent=critical_reviewer,
        context=[web_task, academic_task, data_task]
    )

    # Task 6: Final report
    writing_task = Task(
        description="""
        Prepare a complete research report on {topic}.

        Research depth: {depth}
        Report length: {report_length}

        Include:
        1. Title
        2. Executive summary
        3. Introduction and background
        4. Research objectives and scope
        5. Methodology
        6. Literature review
        7. Findings and analysis
        8. Critical discussion
        9. Conclusions
        10. Recommendations
        11. References

        Do not invent statistics, citations or references.
        Use the report quality checker before finalising.
        """,
        expected_output="A complete research report in Markdown.",
        agent=report_writer,
        context=[
            planning_task,
            web_task,
            academic_task,
            data_task,
            review_task
        ]
    )

    # Assemble the crew
    research_crew = Crew(
        agents=[
            director,
            web_researcher,
            academic_researcher,
            data_analyst,
            critical_reviewer,
            report_writer
        ],
        tasks=[
            planning_task,
            web_task,
            academic_task,
            data_task,
            review_task,
            writing_task
        ],
        process=Process.sequential,
        verbose=True
    )

    return research_crew
