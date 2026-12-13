import os
import streamlit as st
from crewai import LLM

from research_components import build_research_crew


# Page configuration
st.set_page_config(
    page_title="AI Research Team",
    page_icon="📚",
    layout="wide"
)


# Read API keys
def get_secret(name):
    try:
        value = st.secrets.get(name)
        if value:
            return value
    except Exception:
        pass

    return os.getenv(name)


# Application heading
st.title("📚 AI Research Team")

st.markdown("""
Your AI-powered research team has six specialised agents:

1. Research Director
2. Web Researcher
3. Academic Researcher
4. Data Analyst
5. Critical Reviewer
6. Report Writer

Together, they plan, research, analyse, review and prepare reports.
""")

st.divider()


# Research inputs
st.subheader("Research Requirements")

topic = st.text_area(
    "Enter your research topic",
    placeholder="Example: Economic impact of artificial intelligence on employment",
    height=120
)

col1, col2 = st.columns(2)

with col1:
    depth = st.selectbox(
        "Research Depth",
        ["Basic", "Intermediate", "Advanced"]
    )

with col2:
    report_length = st.selectbox(
        "Report Length",
        [
            "Short (1,000–1,500 words)",
            "Medium (2,000–3,000 words)",
            "Detailed (4,000–5,000 words)"
        ]
    )


# Research execution
if st.button(
    "🚀 Start Research",
    type="primary",
    use_container_width=True
):

    if not topic.strip():
        st.warning("Please enter a research topic.")

    else:
        groq_key = get_secret("GROQ_API_KEY")
        tavily_key = get_secret("TAVILY_API_KEY")

        if not groq_key:
            st.error("GROQ_API_KEY is missing from Streamlit Secrets.")

        elif not tavily_key:
            st.error("TAVILY_API_KEY is missing from Streamlit Secrets.")

        else:
            os.environ["GROQ_API_KEY"] = groq_key
            os.environ["TAVILY_API_KEY"] = tavily_key

            try:
                with st.spinner(
                    "Your six AI agents are conducting research. "
                    "Please wait..."
                ):

                    # Connect to Groq
                    llm = LLM(
                        model="groq/openai/gpt-oss-120b",
                        api_key=groq_key,
                        timeout=180
                    )

                    # Build the research team
                    research_crew = build_research_crew(llm)

                    # Run all research tasks
                    result = research_crew.kickoff(
                        inputs={
                            "topic": topic.strip(),
                            "depth": depth,
                            "report_length": report_length
                        }
                    )

                    report = (
                        result.raw
                        if hasattr(result, "raw")
                        else str(result)
                    )

                st.success("Research report generated successfully!")

                st.divider()
                st.subheader("Final Research Report")

                st.markdown(report)

                st.download_button(
                    label="📥 Download Research Report",
                    data=report,
                    file_name="AI_Research_Report.md",
                    mime="text/markdown",
                    use_container_width=True
                )

            except Exception as error:
                st.error("The research process encountered an error.")

                with st.expander("Technical Error Details"):
                    st.exception(error)


st.divider()

st.caption(
    "AI Research Team | CrewAI | Groq | Tavily | Crossref | Streamlit"
)
