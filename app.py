import streamlit as st
import os
from dotenv import load_dotenv
import ollama
from tavily import TavilyClient

load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# Model information
MODEL_INFO = "gpt-4o-mini"
MODEL_SCRIPT = "gemma4:26b-a4b-it-q4_K_M "
MODEL_SCRIPT_OPENAI = "gpt-4o-mini"

st.set_page_config(page_title="OpticScript", page_icon=":movie_camera:", layout="centered", initial_sidebar_state="expanded")

def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            /* Global app background */
            .stApp {
                background: linear-gradient(135deg, #0f172a 0%, #111827 45%, #1e293b 100%);
                color: #e5e7eb;
            }

            /* Main content wrapper */
            .main .block-container {
                max-width: 920px;
                padding-top: 2rem;
                padding-bottom: 2rem;
            }

            /* Hero card */
            .hero-card {
                background: rgba(255, 255, 255, 0.07);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 16px;
                padding: 1.8rem 1.4rem;
                backdrop-filter: blur(8px);
                box-shadow: 0 16px 34px rgba(0, 0, 0, 0.28);
                text-align: center;
                margin-bottom: 1.25rem;
            }

            .hero-title {
                margin: 0;
                color: #f8fafc;
                font-size: 2rem;
                font-weight: 700;
                letter-spacing: 0.2px;
            }

            .hero-subtitle {
                margin-top: 0.7rem;
                color: #cbd5e1;
                font-size: 1rem;
                line-height: 1.6;
            }

            /* Inputs */
            .stTextInput > div > div > input,
            .stTextArea textarea,
            .stSelectbox > div > div {
                background-color: #0b1220 !important;
                color: #e5e7eb !important;
                border: 1px solid #334155 !important;
                border-radius: 10px !important;
            }

            /* Buttons */
            .stButton > button {
                background: linear-gradient(90deg, #2563eb 0%, #1d4ed8 100%);
                color: white;
                border: none;
                border-radius: 10px;
                font-weight: 600;
                padding: 0.55rem 1.1rem;
                transition: all 0.2s ease-in-out;
                box-shadow: 0 8px 20px rgba(37, 99, 235, 0.35);
            }

            .stButton > button:hover {
                transform: translateY(-1px);
                box-shadow: 0 10px 24px rgba(37, 99, 235, 0.45);
            }

            /* Sidebar */
            section[data-testid="stSidebar"] {
                background: #0b1220;
                border-right: 1px solid rgba(148, 163, 184, 0.22);
            }

            section[data-testid="stSidebar"] * {
                color: #e2e8f0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_realtime_info(query: str) -> str | None:
    try:
        response = tavily_client.search(
            query=query, 
            num_results=5,
            topic = "general")
        
        if response and response.get("results"):
            
            summaries = []
            for r in response["results"]:
                title = r.get("title", "")
                snippet = r.get("snippet", "")
                url = r.get("url", "")
                summaries.append(f"**{title}**\n\n{snippet}\n\n[Read more]({url})")
            
            source_info = "\n\n -- \n\n".join(summaries)
        
        else:
            source_info = f"No real-time information found for this {query}"

        return source_info
    
    except Exception as e:
        st.error(f"❌Error fetching real-time information: {str(e)}")
        return None


def get_openai_client(show_errors: bool = True):
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        if show_errors:
            st.error("❌ OPENAI_API_KEY is missing in your .env file.")
        return None

    try:
        from openai import OpenAI
    except Exception:
        if show_errors:
            st.error("❌ OpenAI SDK not installed. Run: `pip install openai`")
        return None

    return OpenAI(api_key=openai_api_key)


def generate_research_brief(query: str, source_info: str) -> str:
    prompt_openai = f"""
You are a real-time research analyst.
Task:
Synthesize the source information into a factual briefing about: "{query}".
Rules:
1) Use ONLY facts present in the source information below.
2) If sources conflict, mention the conflict briefly.
3) If evidence is weak/missing, explicitly say "Insufficient evidence" for that point.
4) No greetings, no self-reference, no fluff.
5) Keep it concise and clear (170-230 words).
Output format (exact headings):
## Summary
(4-6 sentences with the most important facts)
## Key Takeaways
- (3 to 5 bullets, each one sentence)
## Trends / Insights
- (2 to 3 bullets)
## Sources Used
- [Title](URL)
- [Title](URL)
Source information:
{source_info}
"""
    client = get_openai_client(show_errors=True)
    if not client:
        return source_info

    try:
        response = client.chat.completions.create(
            model=MODEL_INFO,
            temperature=0.3,
            messages=[
                {"role": "system", "content": "You produce concise, factual research summaries from provided source text."},
                {"role": "user", "content": prompt_openai},
            ],
        )
        content = response.choices[0].message.content if response and response.choices else ""
        return content.strip() if content else source_info
    except Exception as e:
        st.error(f"❌ Error generating summary with OpenAI: {str(e)}")
        return source_info


def is_ollama_available() -> bool:
    try:
        ollama.list()
        return True
    except Exception:
        return False


def generate_youtube_script(query: str, research_brief: str, backend: str) -> str | None:
    prompt_gemma = f"""
You are a senior YouTube scriptwriter.
Goal:
Write an engaging YouTube script on "{query}" using the research briefing below.
Hard constraints:
- Be accurate to the briefing; do not invent facts.
- Tone: confident, natural, creator-style.
- Length: ~500-700 words.
- Short sentences, spoken-language friendly.
- Include one hook in first 2 lines.
- Include one CTA at the end.
- No clichés, no repetitive phrasing.
Output format (exact sections):
[HOOK]
(1-2 lines)
[INTRO]
(why this topic matters now, 3-4 lines)
[MAIN POINTS]
1) ...
2) ...
3) ...
[WRAP-UP]
(quick recap + practical takeaway)
[CTA]
(one clear call to action)
Research briefing:
{research_brief}
"""
    def _generate_with_ollama() -> str | None:
        try:
            response = ollama.chat(
                model=MODEL_SCRIPT.strip(),
                messages=[{"role": "user", "content": prompt_gemma}],
            )
            return response.get("message", {}).get("content", "").strip() or "Could not generate video script."
        except Exception as e:
            st.error(f"❌ Error generating script with Ollama: {str(e)}")
            return None

    def _generate_with_openai() -> str | None:
        client = get_openai_client(show_errors=True)
        if not client:
            return None
        try:
            response = client.chat.completions.create(
                model=MODEL_SCRIPT_OPENAI,
                temperature=0.7,
                messages=[
                    {"role": "system", "content": "You write engaging, accurate YouTube scripts from research briefs."},
                    {"role": "user", "content": prompt_gemma},
                ],
            )
            content = response.choices[0].message.content if response and response.choices else ""
            return content.strip() if content else "Could not generate video script."
        except Exception as e:
            st.error(f"❌ Error generating script with OpenAI: {str(e)}")
            return None

    if backend == "Ollama":
        return _generate_with_ollama()
    if backend == "OpenAI":
        return _generate_with_openai()

    # Auto mode: prefer Ollama if available, fallback to OpenAI.
    if is_ollama_available():
        st.caption("Script backend: `Ollama` (auto-selected)")
        result = _generate_with_ollama()
        if result:
            return result
        st.caption("Falling back to `OpenAI`...")
        return _generate_with_openai()

    st.caption("Script backend: `OpenAI` (Ollama unavailable)")
    return _generate_with_openai()


def safe_slug(text: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in text.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "youtube_script"


def main():
    inject_custom_css()
    st.markdown(
        """
        <div class="hero-card">
            <h1 class="hero-title">📹 OpticScript Agent</h1>
            <p class="hero-subtitle">
                Create engaging YouTube videos with AI-powered script generation from
                topics you provide.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Generation Settings")
        script_backend = st.selectbox(
            "Script provider",
            ("Auto", "Ollama", "OpenAI"),
            index=0,
            help="Auto uses Ollama locally when available, otherwise OpenAI (great for cloud deployments).",
        )
        st.caption(f"Ollama model: `{MODEL_SCRIPT.strip()}`")
        st.caption(f"OpenAI models: `{MODEL_INFO}` (research), `{MODEL_SCRIPT_OPENAI}` (script)")

    query = st.text_input("🔍Enter your video topic")

    if "last_query" not in st.session_state:
        st.session_state.last_query = ""
    if "research_brief" not in st.session_state:
        st.session_state.research_brief = ""
    if "video_script" not in st.session_state:
        st.session_state.video_script = ""

    if st.button("Generate Research + Script", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a topic first.")
            return

        with st.spinner("Fetching real-time information..."):
            source_info = get_realtime_info(query)

        if not source_info:
            return

        with st.spinner("Summarizing with OpenAI..."):
            research_brief = generate_research_brief(query, source_info)

        with st.spinner(f"Creating script with {script_backend}..."):
            video_script = generate_youtube_script(query, research_brief, script_backend)

        st.session_state.last_query = query
        st.session_state.research_brief = research_brief or ""
        st.session_state.video_script = video_script or ""

    if st.session_state.research_brief:
        st.subheader("Research Brief")
        st.markdown(st.session_state.research_brief)
        st.download_button(
            "Download Research Brief (.md)",
            data=st.session_state.research_brief,
            file_name=f"{safe_slug(st.session_state.last_query)}_research_brief.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if st.session_state.video_script:
        st.subheader("Generated YouTube Script")
        st.markdown(st.session_state.video_script)
        st.download_button(
            "Download Script (.txt)",
            data=st.session_state.video_script,
            file_name=f"{safe_slug(st.session_state.last_query)}_script.txt",
            mime="text/plain",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()