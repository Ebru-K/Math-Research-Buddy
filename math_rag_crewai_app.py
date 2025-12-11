# ═══════════════════════════════════════════════════════════════════════════════
# Mathematical Research Assistant - Multi-Agent AI System
# ═══════════════════════════════════════════════════════════════════════════════
# An intelligent system that combines RAG (Retrieval-Augmented Generation),
# multi-agent collaboration, and reflection mechanisms to answer mathematical
# questions with accuracy, depth, and pedagogical clarity.
# ═══════════════════════════════════════════════════════════════════════════════

# ========== IMPORTS ==========
# Core libraries for multi-agent orchestration, vector search, and UI rendering

import os
import streamlit as st

# Language detection for multilingual support (optional dependency)
try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0  # Ensure consistent detection results
    _LANGDETECT_AVAILABLE = True
except ImportError:
    _LANGDETECT_AVAILABLE = False

# CrewAI framework - Powers the hierarchical multi-agent system
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool

# LangChain components - Enables RAG with vector embeddings and document retrieval
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI
from openai import OpenAI

from pydantic import Field

# ========== STREAMLIT SETUP ==========
# Configure the web interface and collect user inputs

# Initialize Streamlit with wide layout for better content display
st.set_page_config(page_title="Math Research Buddy | Ebru Kara", layout="wide")

# Display main application title and description
st.title("📚 Math Research Buddy")
st.markdown("**Ebru Kara's multi-agent math companion with RAG and reflection.**")

# Light styling refresh for a distinct look
custom_css = """
<style>
:root {
    --accent: #4b7bec;
    --accent-2: #a78bfa;
    --card: rgba(255, 255, 255, 0.05);
}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 10% 20%, rgba(71, 85, 105, 0.15), transparent 25%),
                            radial-gradient(circle at 90% 10%, rgba(79, 70, 229, 0.12), transparent 25%),
                            linear-gradient(135deg, #0b1220 0%, #0f172a 45%, #0b1220 100%);
    color: #e5e7eb;
}
[data-testid="stSidebar"] {
    background: #0b1020;
}
.stTextArea textarea, .stTextInput input {
    background: #0f172a;
    color: #e5e7eb;
    border: 1px solid #1f2937;
    border-radius: 10px;
}
.stButton button {
    background: var(--accent);
    border: 1px solid #1d4ed8;
    color: #f8fafc;
    border-radius: 12px;
    box-shadow: 0 8px 20px rgba(79, 70, 229, 0.35);
}
.pill {
    display: inline-block;
    padding: 6px 12px;
    margin-right: 8px;
    margin-bottom: 8px;
    border-radius: 999px;
    background: var(--card);
    color: #e5e7eb;
    border: 1px solid rgba(255,255,255,0.08);
    font-size: 0.9rem;
}
.card-lite {
    padding: 12px 14px;
    background: var(--card);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Sidebar: Configuration panel for API credentials and system overview
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Collect OpenAI API key from user (required for GPT model access)
    api_key = st.text_input("OpenAI API Key:", type="password")
    
    # Stop execution if API key is missing (required dependency)
    if not api_key:
        st.warning("⚠️ Please enter your OpenAI API key to continue.")
        st.stop()
    
    st.divider()
    
    # Display the hierarchical agent team structure for transparency
    st.markdown("### 🤖 Crew Snapshot")
    st.markdown("""
    - **Coordinator** keeps everyone on track
    - **Context Scout** searches the local knowledge base
    - **Deep Dive Analyst** builds the answer and computes when needed
    - **Quality Coach** checks clarity and correctness
    - **Voice & Clarity Editor** polishes the final reply
    """)

# ========== RAG SETUP (ChromaDB) ==========
# Retrieval-Augmented Generation: Semantic search over mathematical knowledge base
# Uses vector embeddings to find relevant context and enhance answer quality

@st.cache_resource  # Cache the vector store to avoid expensive rebuilds on every app rerun
def init_rag_store():
    """
    Initialize and return the ChromaDB vector store for semantic search.
    
    This function:
    1. Creates the knowledge directory and seed file if missing
    2. Loads mathematical text content from the knowledge base
    3. Generates vector embeddings using HuggingFace model
    4. Builds a persistent ChromaDB store for similarity search
    
    Returns:
        Chroma: Vector database instance ready for semantic queries
    """
    
    # Create knowledge directory if it doesn't exist
    if not os.path.exists("knowledge"):
        os.makedirs("knowledge")
    
    knowledge_path = "knowledge/math_knowledge.txt"
    
    # Generate seed knowledge base file with mathematical content (first-time setup)
    if not os.path.exists(knowledge_path):
        with open(knowledge_path, "w", encoding="utf-8") as f:
            f.write("""Calculus is a branch of mathematics focused on limits, functions, derivatives, integrals, and infinite series.
                    
The derivative measures the rate of change of a function. For a function f(x), the derivative f'(x) represents 
the instantaneous rate of change at point x. It is defined as: f'(x) = lim(h->0) [f(x+h) - f(x)] / h

The integral is the reverse operation of differentiation. The definite integral of f(x) from a to b represents 
the area under the curve between those points.

Linear algebra deals with vector spaces, linear mappings, matrices, and systems of linear equations. 
A matrix is a rectangular array of numbers arranged in rows and columns.

Probability theory is the branch of mathematics concerned with probability. It provides a mathematical framework 
for quantifying uncertainty. The probability of an event is a number between 0 and 1.

Statistics involves collecting, analyzing, interpreting, and presenting data. Descriptive statistics summarize data, 
while inferential statistics make predictions based on samples.

Number theory is a branch of pure mathematics devoted to the study of integers and integer-valued functions. 
Prime numbers are fundamental in number theory.

Topology studies properties of space that are preserved under continuous deformations. It is sometimes called 
rubber sheet geometry.

Graph theory studies graphs as mathematical structures used to model pairwise relations between objects. 
A graph consists of vertices connected by edges.""")
    
    # Load text documents from the knowledge base file
    loader = TextLoader(knowledge_path, encoding="utf-8")
    docs = loader.load()
    
    # Initialize HuggingFace embedding model for semantic vector generation
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Create ChromaDB vector store with embedded documents (persisted to disk)
    db = Chroma.from_documents(docs, embedding=embedding_model, persist_directory="math_db")
    
    return db

# Initialize the vector store (cached to prevent redundant processing)
vector_store = init_rag_store()

# ========== CREWAI TOOLS ==========
# Custom agent tools that provide specialized capabilities to the agent team

# ────────────────────────────────────────────────────────────────────────────
# TOOL 1: RAG Search Tool
# ────────────────────────────────────────────────────────────────────────────
# Provides semantic search capability over the mathematical knowledge base
class RAGSearchTool(BaseTool):
    # Tool identification and description for agent understanding
    name: str = "RAG Search Tool"
    description: str = "Retrieval-Augmented Generation tool for searching mathematical knowledge base. Uses ChromaDB vector database to find relevant information."
    
    def _run(self, query: str) -> str:
        """
        Execute semantic search against the knowledge base and return relevant passages.
        
        Args:
            query: User's question or search terms
            
        Returns:
            String containing retrieved context with relevance score, or guidance
            to use general knowledge if no relevant information is found
        """
        # Retrieve top 3 most similar documents from vector store with similarity scores
        results = vector_store.similarity_search_with_relevance_scores(query, k=3)
        
        # Handle case when no documents are found
        if not results:
            return "No relevant information found in knowledge base. Please use your general knowledge to answer the question."
        
        # Extract highest relevance score (0.0 = unrelated, 1.0 = perfect match)
        best_score = results[0][1] if results else 0
        
        # Flag low-confidence results (score below 0.3 threshold)
        if best_score < 0.3:
            return f"Knowledge base search found low relevance results (score: {best_score:.2f}). The information may not be directly relevant. Consider using general knowledge to supplement the answer."
        
        # Combine all retrieved passages into a single context string
        context = "\n\n".join([doc.page_content for doc, score in results])
        
        # Return formatted context with confidence indicator
        return f"Retrieved Knowledge (relevance score: {best_score:.2f}):\n{context}"

# Helper function for programmatic RAG queries outside of agent tool calls
def run_rag_query(query: str):
    """
    Execute a RAG search and return structured results.
    
    This utility function is used for pre-flight checks before agent execution
    to determine if fallback GPT should be used when RAG confidence is low.
    
    Args:
        query: Search query string
        
    Returns:
        Dictionary with 'score' (float, 0.0-1.0) and 'context' (combined passages)
    """
    try:
        results = vector_store.similarity_search_with_relevance_scores(query, k=3)
        if not results:
            return {"score": 0.0, "context": ""}
        best_score = results[0][1]
        context = "\n\n".join([doc.page_content for doc, _ in results])
        return {"score": float(best_score), "context": context}
    except Exception:
        return {"score": 0.0, "context": ""}

# ────────────────────────────────────────────────────────────────────────────
# TOOL 2: Math Calculator Tool
# ────────────────────────────────────────────────────────────────────────────
# Enables agents to perform arithmetic calculations during problem solving
class MathCalculatorTool(BaseTool):
    # Tool identification and description for agent understanding
    name: str = "Math Calculator Tool"
    description: str = "Simple calculator tool for basic mathematical operations. Supports +, -, *, /, ** (power), and parentheses."
    
    def _run(self, expression: str) -> str:
        """
        Safely evaluate mathematical expressions using sandboxed environment.
        
        Args:
            expression: Mathematical expression string (e.g., "2 + 2", "5 ** 2")
            
        Returns:
            Formatted string with calculation result or error message
        """
        try:
            # Execute in restricted scope (no builtins) for security
            result = eval(expression, {"__builtins__": {}}, {})
            return f"Calculation result: {result}"
        except Exception as e:
            # Return detailed error information for debugging
            return f"Error in calculation: {str(e)}"

# ========== CREWAI AGENTS ==========
# Build the specialized agent team: 1 Manager + 4 Worker agents
# Each agent has a unique role, expertise, and set of tools

def build_agents(api_key: str):
    """
    Construct and configure the hierarchical multi-agent team.
    
    The team consists of:
    - 1 Manager (Coordinator) - Delegates and synthesizes
    - 4 Workers (Specialists) - Execute specific tasks
    
    Args:
        api_key: OpenAI API key for GPT model access
        
    Returns:
        Dictionary mapping role identifiers to Agent instances
    """
    
    # Configure OpenAI credentials for all agents
    os.environ["OPENAI_API_KEY"] = api_key
    
    # Initialize tool instances that agents will use
    rag_tool = RAGSearchTool()
    calc_tool = MathCalculatorTool()
    
    # ────────────────────────────────────────────────────────────────────────
    # AGENT 1: Context Scout (Worker)
    # ────────────────────────────────────────────────────────────────────────
    # Role: Search the vector database and retrieve relevant mathematical context
    # Tools: RAG Search Tool
    retrieval_agent = Agent(
        role="Context Scout",
        goal="Surface the best math snippets from the local knowledge base using RAG and flag gaps when context is weak",
        backstory="""You are the scout for Ebru Kara's math buddy. You comb through the local notes, return only the most relevant context, and speak up when the knowledge base is thin so others can lean on general math expertise.""",
        tools=[rag_tool],
        verbose=True,
        allow_delegation=False
    )
    
    # ────────────────────────────────────────────────────────────────────────
    # AGENT 2: Deep Dive Analyst (Worker)
    # ────────────────────────────────────────────────────────────────────────
    # Role: Analyze questions and generate detailed mathematical explanations
    # Tools: Math Calculator Tool
    analysis_agent = Agent(
        role="Deep Dive Analyst",
        goal="Blend retrieved context with solid math reasoning to craft clear, step-by-step explanations",
        backstory="""You handle the heavy lifting for Ebru Kara's project: reason through problems, compute when necessary, and keep explanations grounded in both the pulled context and solid math fundamentals.""",
        tools=[calc_tool],
        verbose=True,
        allow_delegation=False
    )
    
    # ────────────────────────────────────────────────────────────────────────
    # AGENT 3: Quality Coach (Worker)
    # ────────────────────────────────────────────────────────────────────────
    # Role: Review answers for accuracy, clarity, and completeness
    # Tools: None (uses analytical reasoning)
    review_agent = Agent(
        role="Quality Coach",
        goal="Stress-test answers for accuracy, clarity, completeness, and teachability",
        backstory="""You review every draft with a teacher's eye—tightening reasoning, spotting gaps, and nudging the team toward clearer, more helpful math explanations for Ebru Kara's users.""",
        verbose=True,
        allow_delegation=False
    )
    
    # ────────────────────────────────────────────────────────────────────────
    # AGENT 4: Voice & Clarity Editor (Worker)
    # ────────────────────────────────────────────────────────────────────────
    # Role: Synthesize feedback and create polished final answers
    # Tools: None (uses synthesis and writing skills)
    summary_agent = Agent(
        role="Voice & Clarity Editor",
        goal="Deliver a polished, approachable final answer that still respects the math",
        backstory="""You rewrite the team's work so it sounds like a friendly explainer: concise, structured, and faithful to the math, tailored for Ebru Kara's audience.""",
        verbose=True,
        allow_delegation=False
    )
    
    # ────────────────────────────────────────────────────────────────────────
    # AGENT 5: Research Conductor (Manager)
    # ────────────────────────────────────────────────────────────────────────
    # Role: Orchestrate the entire workflow and delegate to specialists
    # Tools: Can delegate to all worker agents
    coordinator_agent = Agent(
        role="Research Conductor",
        goal="Keep the crew aligned and ensure the best possible answer reaches the user",
        backstory="""You orchestrate the team for Ebru Kara's app: delegate smartly, keep timelines tight, and assemble the clearest possible response from the specialists' work.""",
        verbose=True,
        allow_delegation=True
    )
    
    return {
        "rag": retrieval_agent,
        "research": analysis_agent,
        "reflection": review_agent,
        "summarization": summary_agent,
        "manager": coordinator_agent
    }

# ========== CREWAI TASKS ==========
# Task generation and language detection utilities

def detect_language_info(question: str):
    """
    Identify the language of the user's question for multilingual support.
    
    Args:
        question: User's input text
        
    Returns:
        Tuple of (language_code, language_name), defaults to ("en", "English")
    """
    if not question.strip():
        return "en", "English"
    if _LANGDETECT_AVAILABLE:
        try:
            language_code = detect(question)
        except Exception:
            language_code = "en"
    else:
        language_code = "en"
    language_names = {
        "en": "English",
        "tr": "Turkish",
        "fr": "French",
        "de": "German",
        "es": "Spanish",
        "it": "Italian",
        "ru": "Russian",
        "ar": "Arabic",
        "zh-cn": "Chinese",
        "zh-tw": "Chinese (Traditional)",
        "ja": "Japanese",
        "ko": "Korean",
        "pt": "Portuguese"
    }
    return language_code, language_names.get(language_code, "English")

def build_tasks(question: str, agents: dict, lang_code: str, lang_name: str, rag_result: dict, memory_notes: str):
    """
    Generate the task sequence for the agent crew to execute.
    
    Creates four sequential tasks that implement the research workflow:
    1. RAG context retrieval
    2. Research and analysis
    3. Quality review and reflection
    4. Final synthesis and summarization
    
    Args:
        question: User's mathematical question
        agents: Dictionary of configured agents
        lang_code: Language code (e.g., "en", "tr")
        lang_name: Human-readable language name
        rag_result: Pre-computed RAG search results
        memory_notes: User preferences and feedback from previous sessions
        
    Returns:
        List of Task objects in execution order
    """
    language_instruction = f"Respond strictly in {lang_name}. If source context is in another language, translate faithfully preserving technical accuracy." if lang_code != "en" else "Respond in clear English."

    # Incorporate user preferences and feedback for continuous improvement
    feedback_notes = memory_notes
    
    # ────────────────────────────────────────────────────────────────────────
    # Task 1: Knowledge Retrieval via RAG
    # ────────────────────────────────────────────────────────────────────────
    rag_context_text = "No relevant knowledge found." if (rag_result.get("score", 0) < 0.3 or not rag_result.get("context")) else f"Retrieved Knowledge (relevance {rag_result['score']:.2f}):\n{rag_result['context']}"
    rag_task = Task(
        description=f"""RAG context prepared for question: {question}\n{rag_context_text}\n{language_instruction}""",
        agent=agents["rag"],
        expected_output="RAG context acknowledged"
    )
    
    # ────────────────────────────────────────────────────────────────────────
    # Task 2: Research and Analysis
    # ────────────────────────────────────────────────────────────────────────
    research_task = Task(
        description=f"""Answer comprehensively: {question}\n\nUse provided RAG context if relevance is high (>=0.3). Otherwise rely on general mathematical knowledge. Perform calculations when needed. Provide step-by-step derivations where applicable. {language_instruction}{feedback_notes}""",
        agent=agents["research"],
        expected_output="Detailed mathematical explanation with examples and optional derivations",
        context=[rag_task]
    )
    
    # ────────────────────────────────────────────────────────────────────────
    # Task 3: Quality Review and Reflection
    # ────────────────────────────────────────────────────────────────────────
    reflection_task = Task(
        description=f"""Evaluate the research answer for:\n1. Accuracy of mathematical content\n2. Clarity of explanation\n3. Completeness of coverage\n4. Pedagogical effectiveness\nProvide specific improvement suggestions. {language_instruction}{feedback_notes}""",
        agent=agents["reflection"],
        expected_output="Quality evaluation with improvement suggestions",
        context=[research_task]
    )
    
    # ────────────────────────────────────────────────────────────────────────
    # Task 4: Final Synthesis and Summarization
    # ────────────────────────────────────────────────────────────────────────
    summary_task = Task(
        description=f"""Create a final, polished answer that:\n1. Incorporates the reflection feedback\n2. Is clear and well-structured\n3. Provides complete information\n4. Is accessible to the target audience\nOutput language requirement: {language_instruction}{feedback_notes}""",
        agent=agents["summarization"],
        expected_output="Final polished answer",
        context=[research_task, reflection_task]
    )
    
    return [rag_task, research_task, reflection_task, summary_task]

# ========== MAIN UI ==========
# User interface for question input, result display, and feedback collection

st.markdown("---")

# Initialize session state variables to persist results across reruns
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_question" not in st.session_state:
    st.session_state.last_question = None

main_col, side_col = st.columns([2, 1])

# Prefill state for the question box and quick presets
if "question_input" not in st.session_state:
    st.session_state.question_input = "Explain detailed What is the smallest number between 2, 5, and 8"

with main_col:
    st.markdown("#### 🚀 Ask or pick a quick preset")
    preset_cols = st.columns(3)
    presets = [
        "Explain the Pythagorean theorem in simple terms.",
        "What is a matrix inverse and when does it exist?",
        "How does the chain rule work?"
    ]
    for col, preset in zip(preset_cols, presets):
        if col.button(preset):
            st.session_state.question_input = preset
            st.rerun()

    question_text = st.text_area(
        "Enter your mathematical research question:",
        value=st.session_state.question_input,
        key="question_input",
        height=120
    )
    lang_code, lang_name = detect_language_info(question_text)
    if _LANGDETECT_AVAILABLE:
        st.caption(f"Detected language: {lang_name} ({lang_code})")
    else:
        st.caption("Language detection library not installed; defaulting to English.")

with side_col:
    st.markdown("### 📊 RAG Performance Metrics")
    st.markdown("""
    **Measures Used:**
    - Retrieval Precision
    - Context Relevance
    - Answer Completeness
    - Response Time
    """)
    st.markdown("### 🧠 Memory Preferences")
    # Display user's saved preferences from previous sessions
    try:
        mem_path = os.path.join("db", "memory.json")
        if os.path.exists(mem_path):
            import json
            with open(mem_path, "r", encoding="utf-8") as f:
                mem = json.load(f)
            prefs = mem.get("preferences", {})
            st.caption(
                ", ".join([f"{k}: {v}" for k, v in prefs.items()]) or "No preferences saved yet."
            )
        else:
            st.caption("No preferences saved yet.")
    except Exception:
        st.caption("Memory unavailable.")
    
    # Show history of user feedback from past interactions
    with st.expander("📜 Recent Feedback"):
        try:
            import json as _json
            fb_path = os.path.join("db", "feedback.jsonl")
            if os.path.exists(fb_path):
                with open(fb_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()[-10:]
                if lines:
                    for line in lines:
                        try:
                            obj = _json.loads(line)
                            rating_emoji = "👍" if obj.get("rating", 0) >= 4 else "👎"
                            comment = obj.get("comments", "").strip() or "(no comment)"
                            st.markdown(f"{rating_emoji} {obj.get('timestamp', '')[:19]} | {comment}")
                        except Exception:
                            pass
                else:
                    st.caption("No feedback yet.")
            else:
                st.caption("No feedback yet.")
        except Exception:
            st.caption("Unable to load feedback.")

# ────────────────────────────────────────────────────────────────────────────
# RESEARCH EXECUTION WORKFLOW
# ────────────────────────────────────────────────────────────────────────────
if st.button("🚀 Start Research", type="primary"):
    # Step 1: Initialize the agent team
    with st.spinner("🤖 Initializing multi-agent system..."):
        agents = build_agents(api_key)
    
    # Step 2: Prepare tasks with RAG context and user preferences
    with st.spinner("📋 Creating tasks..."):
        # Execute RAG query to assess knowledge base relevance
        rag_result = run_rag_query(question_text)
        
        # Load user preferences and feedback from memory
        def load_memory_notes():
            try:
                import json
                os.makedirs("db", exist_ok=True)
                mem_path = os.path.join("db", "memory.json")
                feedback_path = os.path.join("db", "feedback.jsonl")
                prefs_note = ""
                prefs = {}
                if os.path.exists(mem_path):
                    with open(mem_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    prefs = data.get("preferences", {})
                    if prefs:
                        prefs_note = "\n\nUser preferences: " + "; ".join([f"{k}={v}" for k, v in prefs.items()])
                    # Include style and tone directives for agents
                    style = prefs.get("style", "balanced")
                    tone = prefs.get("tone", "neutral")
                    prefs_note += f"\n\nAnswer style: {style}. Tone: {tone}."
                # Include recent feedback comments for continuous improvement
                if os.path.exists(feedback_path):
                    recent_comments = []
                    with open(feedback_path, "r", encoding="utf-8") as f:
                        lines = f.readlines()[-5:]
                    import json as _json
                    for line in lines:
                        try:
                            obj = _json.loads(line)
                            c = (obj.get("comments") or "").strip()
                            if c:
                                recent_comments.append(c)
                        except Exception:
                            pass
                    if recent_comments:
                        prefs_note += "\n\nRecent feedback: " + "; ".join(recent_comments)
                return prefs_note
            except Exception:
                return ""

        tasks = build_tasks(question_text, agents, lang_code, lang_name, rag_result, load_memory_notes())
    
    # Step 3: Execute the multi-agent workflow
    with st.spinner("🔄 Agents working (this may take 1-2 minutes)..."):
        # Create crew with hierarchical process (Manager delegates to Workers)
        crew = Crew(
            agents=list(agents.values()),
            tasks=tasks,
            process=Process.hierarchical,
            manager_llm=ChatOpenAI(model="gpt-3.5-turbo", api_key=api_key),
            verbose=True
        )
        
        # Start crew execution and wait for completion
        result = crew.kickoff()
    
    # Convert crew output to string format for storage
    result_str = str(result)
    
    # Save results to session state for feedback collection
    st.session_state.last_result = result_str
    st.session_state.last_question = question_text

    # Step 4: Generate fallback answer if RAG confidence is insufficient
    # When RAG score < 0.3, use direct GPT call for better answer quality
    try:
        if rag_result.get("score", 0) < 0.3:
            client = OpenAI(api_key=api_key)
            # Apply user's style and tone preferences to fallback response
            style_pref = "balanced"
            tone_pref = "neutral"
            try:
                import json
                mem_path = os.path.join("db", "memory.json")
                if os.path.exists(mem_path):
                    with open(mem_path, "r", encoding="utf-8") as f:
                        mem = json.load(f)
                    style_pref = mem.get("preferences", {}).get("style", "balanced")
                    tone_pref = mem.get("preferences", {}).get("tone", "neutral")
            except Exception:
                pass
            prompt = (
                f"Question: {question_text}\n\n"
                f"RAG context (may be low relevance):\n{rag_result.get('context','')}\n\n"
                f"Provide a clear, accurate mathematical explanation with derivations and examples.\n"
                f"Use a {style_pref} style and {tone_pref} tone."
            )
            completion = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            fallback_answer = completion.choices[0].message.content
            # Replace crew result with higher-quality fallback answer
            result_str = fallback_answer.strip() + "\n\n---\n(Enhanced with fallback LLM due to low RAG confidence)"
            st.session_state.last_result = result_str
    except Exception:
        pass
    
    # Notify user of successful completion
    st.success("✅ Research Complete!")

# ────────────────────────────────────────────────────────────────────────────
# RESULT DISPLAY SECTION
# ────────────────────────────────────────────────────────────────────────────
# Display the final answer when available
if st.session_state.last_result:
    st.markdown("---")
    st.markdown("### 📝 Final Answer")
    st.markdown(st.session_state.last_result)
    
    # Show detailed agent execution flow for transparency
    with st.expander("🔍 View Agent Workflow Details"):
        st.markdown("#### Agent Execution Flow:")
        st.markdown("""
        1. **Context Scout** → Retrieves knowledge from ChromaDB
        2. **Deep Dive Analyst** → Analyzes and drafts the answer
        3. **Quality Coach** → Evaluates accuracy and clarity
        4. **Voice & Clarity Editor** → Polishes the final response
        5. **Research Conductor** → Coordinates the entire workflow
        """)

# ────────────────────────────────────────────────────────────────────────────
# FEEDBACK COLLECTION SECTION
# ────────────────────────────────────────────────────────────────────────────
# Collect user feedback and preferences for continuous system improvement
if st.session_state.last_result:
    st.markdown("---")
    st.markdown("### 💬 Provide Feedback")
    
    # Preference controls for future answer generation
    st.markdown("#### 🧩 Preferred Answer Style")
    colp1, colp2 = st.columns(2)
    with colp1:
        style = st.radio("Style for future answers:", ["concise", "balanced", "detailed"], index=1, key="style_pref")
    with colp2:
        tone = st.radio("Tone:", ["neutral", "friendly", "academic"], index=0, key="tone_pref")
    
    colf1, colf2, colf3 = st.columns([1,1,2])
    with colf1:
        helpful = st.button("👍 Helpful")
    with colf2:
        not_helpful = st.button("👎 Not Helpful")
    with colf3:
        comments = st.text_input("Optional comments or preferences", "", key="feedback_comments")
    
    if helpful or not_helpful:
        try:
            import json
            from datetime import datetime
            os.makedirs("db", exist_ok=True)
            entry = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "question": st.session_state.last_question,
                "answer": st.session_state.last_result,
                "rating": 5 if helpful else 1,
                "comments": comments,
                "preferred_style": style,
                "preferred_tone": tone,
            }
            with open(os.path.join("db", "feedback.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            
            # Update the preference memory store with user selections
            mem_path = os.path.join("db", "memory.json")
            memory = {"preferences": {}}
            if os.path.exists(mem_path):
                with open(mem_path, "r", encoding="utf-8") as f:
                    try:
                        memory = json.load(f) or {"preferences": {}}
                    except Exception:
                        memory = {"preferences": {}}
            prefs = memory.setdefault("preferences", {})
            
            # Track feedback trends with simple counters
            prefs["likes_detail"] = int(prefs.get("likes_detail", 0)) + (1 if helpful else 0)
            prefs["wants_more_clarity"] = int(prefs.get("wants_more_clarity", 0)) + (1 if not_helpful else 0)
            if comments:
                prefs["last_comment"] = comments
            
            # Store style and tone preferences to influence future responses
            prefs["style"] = style
            prefs["tone"] = tone
            with open(mem_path, "w", encoding="utf-8") as f:
                json.dump(memory, f, ensure_ascii=False, indent=2)
            
            # Display confirmation message to user
            feedback_type = "👍 Helpful" if helpful else "👎 Not Helpful"
            st.success(f"✅ Feedback '{feedback_type}' saved! Memory updated with your preferences (style: {style}, tone: {tone}).")
            st.info("🔄 Next time you ask a question, the system will adapt based on your feedback.")
            
            # Refresh the page to show updated preferences in sidebar
            st.rerun()
        except Exception as e:
            st.error(f"Failed to save feedback: {e}")

# ========== FOOTER ==========
# System documentation and architecture overview

st.markdown("---")
st.markdown("""
### 🏗️ System Architecture
**Crew:** Research Conductor, Context Scout, Deep Dive Analyst, Quality Coach, Voice & Clarity Editor
**Stack:** Streamlit UI · CrewAI orchestration · LangChain RAG · ChromaDB + HuggingFace embeddings
**Reflection:** Built-in quality check before the final polish
**Data location:** Local knowledge in `knowledge/`, vector DB in `math_db/`, feedback in `db/`
**Creator:** Ebru Kara
""")
