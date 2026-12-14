"""
AI Research Team - Streamlit app
Six CrewAI agents plan, research, analyse, review and write a report.
"""

import os

# Turn off CrewAI telemetry (avoids thread/signal issues on Streamlit Cloud)
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import re
import threading
import time
from datetime import datetime

import streamlit as st
from crewai import LLM

from exporters import markdown_to_docx, markdown_to_pdf
from research_components import AGENT_PIPELINE, build_research_crew, gather_evidence


# =====================================================
# SETTINGS - change models here if needed
# =====================================================

# Groq model names (exactly as shown on console.groq.com/docs/models)
# Agents alternate between these two models. Each model has its own
# per-minute limit on Groq, so alternating means less waiting.
MODEL_A = "openai/gpt-oss-20b"   # director, academic, reviewer
MODEL_B = "openai/gpt-oss-120b"  # web, data, report writer
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MAX_RETRIES = 4                     # waits and retries when Groq says "slow down"

EXAMPLE_TOPICS = [
    "Impact of artificial intelligence on employment in Pakistan",
    "Climate change and agricultural productivity in South Asia",
    "Digital financial inclusion for women in developing countries",
    "Role of SMEs in economic growth and job creation",
]


# =====================================================
# PAGE SETUP AND STYLE
# =====================================================

st.set_page_config(
    page_title="AI Research Team",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextArea textarea { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1200px; }

.hero {
    background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 55%, #06B6D4 100%);
    padding: 2rem 2.2rem; border-radius: 18px; color: white; margin-bottom: 1.5rem;
    box-shadow: 0 10px 30px rgba(37, 99, 235, 0.25);
}
.hero h1 { color: white; margin: 0; font-size: 2.2rem; font-weight: 700; }
.hero p  { color: #E0ECFF; margin: .4rem 0 0 0; font-size: 1.05rem; }
.hero .badges span {
    display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
    padding: .2rem .7rem; border-radius: 999px; font-size: .78rem; margin: .8rem .35rem 0 0;
}

.agent-card {
    border-radius: 14px; padding: .9rem .6rem; text-align: center; min-height: 118px;
    border: 1px solid #E2E8F0; background: #FFFFFF; transition: all .3s ease;
}
.agent-card .icon { font-size: 1.7rem; }
.agent-card .name { font-weight: 600; font-size: .85rem; margin-top: .3rem; color: #0F172A; }
.agent-card .status { font-size: .75rem; margin-top: .35rem; font-weight: 500; }
.agent-card.waiting { opacity: .55; }
.agent-card.waiting .status { color: #64748B; }
.agent-card.working { border: 2px solid #2563EB; background: #EFF6FF;
                      box-shadow: 0 0 0 4px rgba(37,99,235,.12); }
.agent-card.working .status { color: #2563EB; }
.agent-card.done { border: 1px solid #86EFAC; background: #F0FDF4; }
.agent-card.done .status { color: #16A34A; }

.report-box {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 2rem 2.4rem; box-shadow: 0 2px 10px rgba(15, 23, 42, .04);
}
div[data-testid="stMetric"] {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px; padding: .7rem 1rem;
}
.footer { text-align: center; color: #94A3B8; font-size: .8rem; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)


# =====================================================
# HELPERS
# =====================================================

def get_secret(name):
    try:
        value = st.secrets.get(name)
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name)


def check_password():
    """If APP_PASSWORD is set in Secrets, ask for it before using the app."""
    password = get_secret("APP_PASSWORD")
    if not password or st.session_state.get("authenticated"):
        return True

    st.markdown('<div class="hero"><h1>📚 AI Research Team</h1>'
                '<p>Please enter the access password to continue.</p></div>',
                unsafe_allow_html=True)
    entered = st.text_input("Password", type="password")
    if st.button("Enter", type="primary"):
        if entered == password:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    return False


def agent_states(done_roles):
    """Return waiting / working / done for each agent."""
    done_keys = {a["key"] for a in AGENT_PIPELINE if a["role"] in done_roles}
    states = {}
    for agent in AGENT_PIPELINE:
        if agent["key"] in done_keys:
            states[agent["key"]] = "done"
        elif all(dep in done_keys for dep in agent["after"]):
            states[agent["key"]] = "working"
        else:
            states[agent["key"]] = "waiting"
    return states


def render_agent_cards(container, done_roles, finished=False):
    states = agent_states(done_roles)
    labels = {"waiting": "⏳ Waiting", "working": "⚙️ Working…", "done": "✅ Done"}
    with container.container():
        cols = st.columns(len(AGENT_PIPELINE))
        for col, agent in zip(cols, AGENT_PIPELINE):
            state = "done" if finished else states[agent["key"]]
            col.markdown(
                f'<div class="agent-card {state}"><div class="icon">{agent["icon"]}</div>'
                f'<div class="name">{agent["name"]}</div>'
                f'<div class="status">{labels[state]}</div></div>',
                unsafe_allow_html=True,
            )


def extract_sources(texts):
    """Collect unique URLs and DOIs from all agent outputs."""
    urls = []
    for text in texts:
        for url in re.findall(r"https?://[^\s\)\]\>\"'`|,]+", text or ""):
            url = url.rstrip(".;:")
            if url not in urls:
                urls.append(url)
    return urls


def friendly_error(error):
    message = str(error).lower()
    if "per day" in message or "(tpd)" in message or "(rpd)" in message:
        return ("Today's free Groq limit has been used up. It resets within 24 hours. "
                "To keep working now, upgrade your Groq plan or use another Groq account's API key.")
    if "request too large" in message or "413" in message:
        return ("This request was too large for the Groq free plan (8,000 tokens per minute). "
                "Please choose a shorter report length or 'Basic' depth and try again.")
    if "rate limit" in message or "rate_limit" in message or "429" in message:
        return ("The AI service is still busy after several automatic retries "
                "(Groq per-minute limit). Please wait 1-2 minutes and try again.")
    if "api key" in message or "authentication" in message or "401" in message:
        return "An API key is invalid. Please check GROQ_API_KEY and TAVILY_API_KEY in Secrets."
    if "timeout" in message or "timed out" in message:
        return "The request took too long. Please try again."
    if "decommissioned" in message or "model_not_found" in message or "does not exist" in message:
        return "The selected AI model is no longer available. Update the model names in app.py."
    return "The research process encountered an unexpected error."


def make_llm(model, api_key, timeout=180):
    """Connect to Groq through CrewAI's built-in OpenAI-compatible client.
    This does not need the LiteLLM package."""
    return LLM(
        model=model,
        provider="openai",
        base_url=GROQ_BASE_URL,
        api_key=api_key,
        temperature=0.3,
        timeout=timeout,
        max_retries=MAX_RETRIES,     # waits for Groq's "retry-after" time
        reasoning_effort="low",      # gpt-oss models: less hidden thinking, fewer tokens
    )


def run_research(inputs, groq_key, cards_placeholder, timer_placeholder):
    """Run the crew in a background thread and update the agent cards live."""
    shared = {"done_roles": [], "outputs": [], "result": None, "error": None,
              "phase": "Starting…"}

    def on_task_done(task_output):
        role = (getattr(task_output, "agent", "") or "").strip()
        shared["done_roles"].append(role)
        shared["outputs"].append({"role": role, "text": getattr(task_output, "raw", str(task_output))})

    model_a = make_llm(MODEL_A, groq_key, timeout=90)
    model_b = make_llm(MODEL_B, groq_key, timeout=120)
    crew = build_research_crew(model_a, model_b, task_callback=on_task_done)

    def worker():
        try:
            shared["phase"] = "Searching the web and academic journals…"
            evidence = gather_evidence(inputs["topic"], inputs["region"])
            shared["phase"] = "Agents are working…"
            shared["result"] = crew.kickoff(inputs={**inputs, **evidence})
        except Exception as error:  # noqa: BLE001
            shared["error"] = error

    start = time.time()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    while thread.is_alive():
        render_agent_cards(cards_placeholder, list(shared["done_roles"]))
        elapsed = int(time.time() - start)
        done = len(shared["done_roles"])
        timer_placeholder.progress(
            min(done / len(AGENT_PIPELINE), 0.99),
            text=(f"⏱️ {elapsed // 60}m {elapsed % 60:02d}s · {shared['phase']} "
                  f"· {done} of {len(AGENT_PIPELINE)} agents finished"),
        )
        time.sleep(1)

    shared["seconds"] = int(time.time() - start)
    return shared


def show_report(entry):
    """Display one report with metrics, tabs and downloads."""
    report = entry["report"]
    words = len(re.findall(r"\w+", report))

    st.markdown(f"### 📄 {entry['topic']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Words", f"{words:,}")
    m2.metric("Sources found", len(entry["sources"]))
    m3.metric("Research time", f"{entry['seconds'] // 60}m {entry['seconds'] % 60:02d}s")
    m4.metric("Depth", entry["settings"]["depth"])

    tab_report, tab_sources, tab_log, tab_download = st.tabs(
        ["📄 Report", "🔗 Sources", "🧠 Agent Work Log", "📥 Download"]
    )

    with tab_report:
        st.markdown('<div class="report-box">', unsafe_allow_html=True)
        st.markdown(report)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_sources:
        if entry["sources"]:
            st.caption("All links found by the agents during research. "
                       "Please verify important sources before citing them.")
            for i, url in enumerate(entry["sources"], 1):
                st.markdown(f"{i}. [{url}]({url})")
        else:
            st.info("No source links were captured for this report.")

    with tab_log:
        st.caption("What each agent produced. Useful for checking how the report was built.")
        icons = {a["role"]: (a["icon"], a["name"]) for a in AGENT_PIPELINE}
        for item in entry["outputs"]:
            icon, name = icons.get(item["role"], ("🤖", item["role"]))
            with st.expander(f"{icon} {name}"):
                st.markdown(item["text"])

    with tab_download:
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", entry["topic"])[:50].strip("_") or "Research_Report"
        d1, d2, d3 = st.columns(3)
        with d1:
            try:
                st.download_button("📕 Download PDF", markdown_to_pdf(report, entry["topic"]),
                                   file_name=f"{safe_name}.pdf", mime="application/pdf",
                                   use_container_width=True, key=f"pdf_{entry['id']}")
            except Exception as error:  # noqa: BLE001
                st.warning(f"PDF export failed: {error}")
        with d2:
            try:
                st.download_button(
                    "📘 Download Word", markdown_to_docx(report, entry["topic"]),
                    file_name=f"{safe_name}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True, key=f"docx_{entry['id']}")
            except Exception as error:  # noqa: BLE001
                st.warning(f"Word export failed: {error}")
        with d3:
            st.download_button("📝 Download Markdown", report, file_name=f"{safe_name}.md",
                               mime="text/markdown", use_container_width=True,
                               key=f"md_{entry['id']}")


# =====================================================
# APP
# =====================================================

if not check_password():
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []
if "topic" not in st.session_state:
    st.session_state.topic = ""
if "selected" not in st.session_state:
    st.session_state.selected = None


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## ⚙️ Research Settings")

    depth = st.select_slider("Research depth", ["Basic", "Intermediate", "Advanced"],
                             value="Intermediate")
    report_length = st.selectbox("Report length", [
        "Short (800–1,200 words)",
        "Medium (1,500–2,000 words)",
        "Detailed (2,000–2,500 words)",
    ])
    audience = st.selectbox("Target audience", [
        "Policy makers and government officials",
        "Academic researchers",
        "Business leaders and investors",
        "General public",
        "Students",
    ])
    region = st.selectbox("Geographic focus", [
        "Pakistan", "South Asia", "Middle East", "Global",
        "Developing countries", "United Kingdom", "United States",
    ])
    citation_style = st.selectbox("Citation style", ["APA 7th", "Harvard", "Chicago"])

    if st.session_state.history:
        st.divider()
        st.markdown("## 🗂️ Reports This Session")
        for entry in reversed(st.session_state.history):
            label = entry["topic"][:40] + ("…" if len(entry["topic"]) > 40 else "")
            if st.button(f"📄 {label}", key=f"hist_{entry['id']}", use_container_width=True):
                st.session_state.selected = entry["id"]
                st.rerun()

    st.divider()
    with st.expander("ℹ️ About this app"):
        st.markdown(
            "Six AI agents work as a research team:\n\n"
            "🧭 **Director** plans the research · 🌐 **Web Researcher** searches "
            "official and credible websites · 🎓 **Academic Researcher** finds "
            "journal articles · 📊 **Data Analyst** checks the numbers · "
            "🔍 **Reviewer** challenges weak evidence · ✍️ **Writer** prepares "
            "the final report.\n\n"
            "AI can make mistakes. Please verify important facts and references."
        )


# ---------- Header ----------
st.markdown("""
<div class="hero">
  <h1>📚 AI Research Team</h1>
  <p>Six specialised AI agents plan, research, analyse, review and write a
  professional research report on any topic.</p>
  <div class="badges"><span>🤖 CrewAI</span><span>⚡ Groq</span>
  <span>🌐 Tavily Web Search</span><span>🎓 Crossref Journals</span></div>
</div>
""", unsafe_allow_html=True)


# ---------- Input ----------
st.markdown("#### 🔎 What would you like to research?")
st.caption("Try an example:")
example_cols = st.columns(len(EXAMPLE_TOPICS))
for col, example in zip(example_cols, EXAMPLE_TOPICS):
    if col.button(example, use_container_width=True):
        st.session_state.topic = example
        st.rerun()

topic = st.text_area(
    "Research topic",
    key="topic",
    placeholder="Example: Economic impact of artificial intelligence on employment",
    height=100,
    label_visibility="collapsed",
)

start = st.button("🚀 Start Research", type="primary", use_container_width=True)

cards_placeholder = st.empty()
timer_placeholder = st.empty()

if not start:
    render_agent_cards(cards_placeholder, [])


# ---------- Run ----------
if start:
    groq_key = get_secret("GROQ_API_KEY")
    tavily_key = get_secret("TAVILY_API_KEY")

    if not topic.strip():
        st.warning("Please enter a research topic.")
        render_agent_cards(cards_placeholder, [])
    elif not groq_key:
        st.error("GROQ_API_KEY is missing from Streamlit Secrets.")
    elif not tavily_key:
        st.error("TAVILY_API_KEY is missing from Streamlit Secrets.")
    else:
        os.environ["GROQ_API_KEY"] = groq_key
        os.environ["TAVILY_API_KEY"] = tavily_key

        settings = {
            "topic": topic.strip(),
            "depth": depth,
            "report_length": report_length,
            "audience": audience,
            "region": region,
            "citation_style": citation_style,
        }

        outcome = run_research(settings, groq_key, cards_placeholder, timer_placeholder)

        if outcome["error"] is not None:
            render_agent_cards(cards_placeholder, outcome["done_roles"])
            timer_placeholder.empty()
            st.error("⚠️ " + friendly_error(outcome["error"]))
            with st.expander("Technical error details"):
                st.exception(outcome["error"])
        else:
            result = outcome["result"]
            report = result.raw if hasattr(result, "raw") else str(result)
            report = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", report.strip())

            render_agent_cards(cards_placeholder, [], finished=True)
            timer_placeholder.success(
                f"✅ Research completed in {outcome['seconds'] // 60}m "
                f"{outcome['seconds'] % 60:02d}s"
            )

            entry = {
                "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
                "topic": settings["topic"],
                "report": report,
                "outputs": outcome["outputs"],
                "sources": extract_sources([o["text"] for o in outcome["outputs"]] + [report]),
                "seconds": outcome["seconds"],
                "settings": settings,
            }
            st.session_state.history.append(entry)
            st.session_state.selected = entry["id"]


# ---------- Show report ----------
if st.session_state.selected:
    chosen = next((e for e in st.session_state.history
                   if e["id"] == st.session_state.selected), None)
    if chosen:
        st.divider()
        show_report(chosen)


st.markdown(
    '<div class="footer">AI Research Team · CrewAI · Groq · Tavily · Crossref · Streamlit<br>'
    'AI-generated research may contain errors. Always verify key facts and references.</div>',
    unsafe_allow_html=True,
)
