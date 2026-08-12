"""
agent.py — Multi-Agent Orchestration System for CineInsight AI
Features: Memory, Agent Trace, RAG Integration, ML Agent Node, Token Tracking
"""
import os
import json
import time
from typing import TypedDict, List, Any, Optional
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

load_dotenv()


# ─── LLM Factory ─────────────────────────────────────────────────────────────

def get_llm(temperature=0.0):
    """Returns the appropriate LLM based on available API keys."""
    if os.getenv("GOOGLE_API_KEY"):
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=temperature
        )
    elif os.getenv("OPENAI_API_KEY") and ChatOpenAI:
        return ChatOpenAI(
            temperature=temperature,
            model="gpt-3.5-turbo"
        )
    else:
        raise ValueError("No valid API key found. Please set GOOGLE_API_KEY or OPENAI_API_KEY in your .env file.")


# ─── Agent State ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    df: Any
    chat_history: List[dict]            # Conversation memory
    active_specialists: List[str]
    agent_trace: List[dict]             # Trace logs for UI display
    trend_analysis: str
    region_analysis: str
    genre_analysis: str
    ml_analysis: str                    # ML model outputs
    recommendations: str
    visualization: str
    viz_data: dict                      # Actual chart data for auto-viz
    token_usage: dict                   # Token/cost tracking
    final_output: str


# ─── Utility Functions ────────────────────────────────────────────────────────

def _add_trace(state, agent_name, status, reason, detail="", duration=0):
    """Appends a trace entry to the agent state."""
    trace = state.get("agent_trace", [])
    trace.append({
        "agent": agent_name,
        "status": status,
        "reason": reason,
        "detail": detail[:500],
        "duration_ms": int(duration * 1000),
        "timestamp": time.strftime("%H:%M:%S")
    })
    return trace


def _format_chat_history(chat_history):
    """Formats chat history for LLM context."""
    if not chat_history:
        return "No previous conversation."
    
    lines = ["Previous conversation context:"]
    for msg in chat_history[-6:]:  # Last 3 Q&A pairs
        role = msg.get("role", "unknown")
        content = msg.get("content", "")[:300]
        lines.append(f"  {role}: {content}")
    return "\n".join(lines)


def _count_tokens_estimate(text):
    """Rough token estimate (4 chars per token on average)."""
    return max(1, len(str(text)) // 4)


def build_specialist(name, role_prompt, df):
    """Creates a Pandas DataFrame agent with a specific role."""
    llm = get_llm(temperature=0.0)
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=False,
        prefix=role_prompt,
        agent_type="openai-tools" if os.getenv("OPENAI_API_KEY") else "zero-shot-react-description",
        allow_dangerous_code=True
    )
    return agent


# ─── Node Definitions ────────────────────────────────────────────────────────

def orchestrator(state: AgentState):
    """
    CineInsight AI Orchestrator — Routes queries to the right specialist agents.
    Uses conversation history for context-aware routing.
    """
    start = time.time()
    llm = get_llm(temperature=0.0)
    
    history_context = _format_chat_history(state.get('chat_history', []))
    
    router_prompt = f"""You are the CineInsight AI Orchestrator.
Analyze the user query: "{state['query']}"

{history_context}

Decide which specialist agents need to analyze the data. You must return a valid JSON object matching this schema:
{{
  "call_trendscout": boolean,
  "call_regionscope": boolean,
  "call_genreprofiler": boolean,
  "call_mlanalyst": boolean,
  "routing_reason": "brief explanation of why these agents were selected"
}}

Guidelines:
- call_trendscout: if query involves time/trends/years/growth/decline
- call_regionscope: if query involves country/region/market/geography
- call_genreprofiler: if query involves genre/type/categories/content-type
- call_mlanalyst: if query involves prediction/clustering/anomalies/ML/patterns/personas/segments
- For general questions, set the most relevant 2-3 to true
- For follow-up questions (based on chat history), focus on what's being asked now

Return ONLY the JSON object.
"""
    
    response = llm.invoke([SystemMessage(content=router_prompt)])
    
    try:
        content = response.content.strip().strip("```json").strip("```").strip()
        decision = json.loads(content)
    except Exception:
        decision = {
            "call_trendscout": True,
            "call_regionscope": True,
            "call_genreprofiler": True,
            "call_mlanalyst": False,
            "routing_reason": "Fallback: routing to all core specialists"
        }
    
    active = []
    if decision.get("call_trendscout"): active.append("TrendScout")
    if decision.get("call_regionscope"): active.append("RegionScope")
    if decision.get("call_genreprofiler"): active.append("GenreProfiler")
    if decision.get("call_mlanalyst"): active.append("MLAnalyst")
    
    if not active:
        active = ["TrendScout", "RegionScope", "GenreProfiler"]
    
    duration = time.time() - start
    routing_reason = decision.get("routing_reason", "Based on query content")
    
    trace = _add_trace(
        state, "Orchestrator", "✅ Routed",
        routing_reason,
        f"Activated: {', '.join(active)}",
        duration
    )
    
    tokens_in = _count_tokens_estimate(router_prompt)
    tokens_out = _count_tokens_estimate(response.content)
    
    return {
        "active_specialists": active,
        "agent_trace": trace,
        "token_usage": {
            "orchestrator": {"in": tokens_in, "out": tokens_out}
        }
    }


def trendscout_node(state: AgentState):
    """TrendScout — Detects temporal patterns and trends."""
    if "TrendScout" not in state.get("active_specialists", []):
        trace = _add_trace(state, "TrendScout", "⏭️ Skipped", "Not activated by orchestrator")
        return {"trend_analysis": "Not activated.", "agent_trace": trace}
    
    start = time.time()
    
    prompt = """You are TrendScout, a data-trend specialist agent. Your job is to detect patterns over time in the Netflix dataset — spikes/drops in content released by year, shifting genre popularity, and changes in ratings distribution. Report only statistically noticeable trends (not noise), and state the time range and magnitude of each trend clearly.
Output: bullet list of trends, each with year range + % change."""
    
    agent = build_specialist("TrendScout", prompt, state["df"])
    try:
        out = agent.invoke(state["query"])
        result = out.get("output", "No trend analysis generated.")
        duration = time.time() - start
        trace = _add_trace(state, "TrendScout", "✅ Complete", "Analyzed temporal patterns", result[:200], duration)
        tokens = _count_tokens_estimate(result)
        
        usage = state.get("token_usage", {})
        usage["trendscout"] = {"in": 500, "out": tokens}
        
        return {"trend_analysis": result, "agent_trace": trace, "token_usage": usage}
    except Exception as e:
        duration = time.time() - start
        trace = _add_trace(state, "TrendScout", "❌ Error", str(e)[:200], "", duration)
        return {"trend_analysis": f"Error during analysis: {str(e)}", "agent_trace": trace}


def regionscope_node(state: AgentState):
    """RegionScope — Analyzes geographic content distribution."""
    if "RegionScope" not in state.get("active_specialists", []):
        trace = _add_trace(state, "RegionScope", "⏭️ Skipped", "Not activated by orchestrator")
        return {"region_analysis": "Not activated.", "agent_trace": trace}
    
    start = time.time()
    
    prompt = """You are RegionScope, a geographic content-distribution analyst. Analyze Netflix content by country/region — where content is produced, which regions are under-represented, and which genres dominate specific markets. Highlight expansion opportunities in low-supply, high-demand regions if the data suggests any.
Output: region-by-region summary + 1 expansion recommendation."""
    
    agent = build_specialist("RegionScope", prompt, state["df"])
    try:
        out = agent.invoke(state["query"])
        result = out.get("output", "No region analysis generated.")
        duration = time.time() - start
        trace = _add_trace(state, "RegionScope", "✅ Complete", "Analyzed geographic distribution", result[:200], duration)
        
        usage = state.get("token_usage", {})
        usage["regionscope"] = {"in": 500, "out": _count_tokens_estimate(result)}
        
        return {"region_analysis": result, "agent_trace": trace, "token_usage": usage}
    except Exception as e:
        duration = time.time() - start
        trace = _add_trace(state, "RegionScope", "❌ Error", str(e)[:200], "", duration)
        return {"region_analysis": f"Error during analysis: {str(e)}", "agent_trace": trace}


def genreprofiler_node(state: AgentState):
    """GenreProfiler — Genre and content-type specialist."""
    if "GenreProfiler" not in state.get("active_specialists", []):
        trace = _add_trace(state, "GenreProfiler", "⏭️ Skipped", "Not activated by orchestrator")
        return {"genre_analysis": "Not activated.", "agent_trace": trace}
    
    start = time.time()
    
    prompt = """You are GenreProfiler, an agent focused on genre and content-type composition (Movies vs TV Shows, listed_in categories). Break down proportions, identify oversaturated vs underrepresented genres, and flag genre combinations that appear frequently together.
Output: genre breakdown table (in words) + gap analysis."""
    
    agent = build_specialist("GenreProfiler", prompt, state["df"])
    try:
        out = agent.invoke(state["query"])
        result = out.get("output", "No genre analysis generated.")
        duration = time.time() - start
        trace = _add_trace(state, "GenreProfiler", "✅ Complete", "Analyzed genre composition", result[:200], duration)
        
        usage = state.get("token_usage", {})
        usage["genreprofiler"] = {"in": 500, "out": _count_tokens_estimate(result)}
        
        return {"genre_analysis": result, "agent_trace": trace, "token_usage": usage}
    except Exception as e:
        duration = time.time() - start
        trace = _add_trace(state, "GenreProfiler", "❌ Error", str(e)[:200], "", duration)
        return {"genre_analysis": f"Error during analysis: {str(e)}", "agent_trace": trace}


def mlanalyst_node(state: AgentState):
    """MLAnalyst — Runs real ML models (clustering, prediction, anomaly detection)."""
    if "MLAnalyst" not in state.get("active_specialists", []):
        trace = _add_trace(state, "MLAnalyst", "⏭️ Skipped", "Not activated by orchestrator")
        return {"ml_analysis": "Not activated.", "agent_trace": trace}
    
    start = time.time()
    
    try:
        from ml_models import train_rating_predictor, discover_content_personas, detect_anomalies
        
        query_lower = state["query"].lower()
        results = []
        
        # Determine which ML tasks to run based on query
        if any(kw in query_lower for kw in ["predict", "rating", "classify"]):
            pred_result = train_rating_predictor(state["df"])
            results.append(f"**Rating Prediction Model:**\n- Accuracy: {pred_result['accuracy']:.1%}\n- Top features: {', '.join(pred_result['feature_importances'].head(5).index.tolist())}")
        
        if any(kw in query_lower for kw in ["cluster", "persona", "segment", "group", "archetype"]):
            cluster_result = discover_content_personas(state["df"])
            persona_lines = [f"**Content Personas (K-Means, Silhouette: {cluster_result['silhouette_score']}):**"]
            for p in cluster_result['personas']:
                persona_lines.append(f"- {p['name']}: {p['size']} titles (typical rating: {p['top_rating']})")
            results.append("\n".join(persona_lines))
        
        if any(kw in query_lower for kw in ["anomal", "outlier", "unusual", "spike", "dip", "break"]):
            anomaly_result = detect_anomalies(state["df"])
            anomaly_lines = [f"**Anomaly Detection ({anomaly_result['total_found']} anomalies found):**"]
            for a in anomaly_result['anomalies'][:5]:
                anomaly_lines.append(f"- [{a['severity'].upper()}] {a['description']}")
            results.append("\n".join(anomaly_lines))
        
        # If no specific ML task matched, run all
        if not results:
            pred_result = train_rating_predictor(state["df"])
            cluster_result = discover_content_personas(state["df"])
            anomaly_result = detect_anomalies(state["df"])
            
            results.append(f"**Rating Predictor:** {pred_result['accuracy']:.1%} accuracy")
            results.append(f"**Content Personas:** {len(cluster_result['personas'])} clusters found (silhouette: {cluster_result['silhouette_score']})")
            results.append(f"**Anomalies:** {anomaly_result['total_found']} anomalies detected")
        
        ml_output = "\n\n".join(results)
        duration = time.time() - start
        trace = _add_trace(state, "MLAnalyst", "✅ Complete", "Ran ML models on dataset", ml_output[:200], duration)
        
        usage = state.get("token_usage", {})
        usage["mlanalyst"] = {"in": 0, "out": 0}  # No LLM tokens — pure ML
        
        return {"ml_analysis": ml_output, "agent_trace": trace, "token_usage": usage}
    
    except Exception as e:
        duration = time.time() - start
        trace = _add_trace(state, "MLAnalyst", "❌ Error", str(e)[:200], "", duration)
        return {"ml_analysis": f"ML analysis error: {str(e)}", "agent_trace": trace}


def recommend_node(state: AgentState):
    """RecommendEngine — Synthesizes findings into strategic recommendations."""
    start = time.time()
    llm = get_llm(temperature=0.2)
    
    history_context = _format_chat_history(state.get('chat_history', []))
    
    prompt = f"""You are RecommendEngine, a business strategy agent.
You have received the following summaries from specialist agents regarding the user query: "{state['query']}"

{history_context}

TrendScout Findings: {state.get('trend_analysis', 'N/A')}
RegionScope Findings: {state.get('region_analysis', 'N/A')}
GenreProfiler Findings: {state.get('genre_analysis', 'N/A')}
ML Analysis Findings: {state.get('ml_analysis', 'N/A')}

Turn these findings into 3-5 concrete, prioritized content-strategy recommendations for a streaming platform's leadership team. Each recommendation must reference the data point that supports it.
Output: numbered recommendations, each 1-2 sentences, data-backed.
"""
    
    res = llm.invoke([SystemMessage(content=prompt)])
    duration = time.time() - start
    
    trace = _add_trace(state, "RecommendEngine", "✅ Complete", "Synthesized strategic recommendations", res.content[:200], duration)
    
    usage = state.get("token_usage", {})
    usage["recommend"] = {"in": _count_tokens_estimate(prompt), "out": _count_tokens_estimate(res.content)}
    
    return {"recommendations": res.content, "agent_trace": trace, "token_usage": usage}


def vizplanner_node(state: AgentState):
    """VizPlanner — Suggests visualizations and prepares chart data."""
    start = time.time()
    llm = get_llm(temperature=0.0)
    
    prompt = f"""You are VizPlanner, a data visualization specialist.
Based on the user query: "{state['query']}" and the recommendations:
{state.get('recommendations', '')[:500]}

Decide the single best chart type to represent the most important insight. Return a JSON object:
{{
  "chart_type": "bar|line|pie|heatmap|scatter",
  "title": "Chart title",
  "x_axis": "column or field name for x-axis",
  "y_axis": "column or field name for y-axis/values",
  "reasoning": "one-line explanation of why this chart type"
}}

Return ONLY the JSON object.
"""
    
    res = llm.invoke([SystemMessage(content=prompt)])
    duration = time.time() - start
    
    # Parse viz suggestion
    try:
        content = res.content.strip().strip("```json").strip("```").strip()
        viz_data = json.loads(content)
    except Exception:
        viz_data = {
            "chart_type": "bar",
            "title": "Content Distribution",
            "x_axis": "category",
            "y_axis": "count",
            "reasoning": "Default bar chart for overview"
        }
    
    trace = _add_trace(state, "VizPlanner", "✅ Complete", f"Suggested: {viz_data.get('chart_type', 'bar')} chart", res.content[:200], duration)
    
    usage = state.get("token_usage", {})
    usage["vizplanner"] = {"in": _count_tokens_estimate(prompt), "out": _count_tokens_estimate(res.content)}
    
    return {
        "visualization": res.content,
        "viz_data": viz_data,
        "agent_trace": trace,
        "token_usage": usage
    }


# ─── Graph Construction ──────────────────────────────────────────────────────

def build_multi_agent_graph():
    """Builds and compiles the LangGraph state graph with all agent nodes."""
    workflow = StateGraph(AgentState)
    
    workflow.add_node("Orchestrator", orchestrator)
    workflow.add_node("TrendScout", trendscout_node)
    workflow.add_node("RegionScope", regionscope_node)
    workflow.add_node("GenreProfiler", genreprofiler_node)
    workflow.add_node("MLAnalyst", mlanalyst_node)
    workflow.add_node("RecommendEngine", recommend_node)
    workflow.add_node("VizPlanner", vizplanner_node)
    
    workflow.set_entry_point("Orchestrator")
    
    # Fan out to all specialists (each checks activation internally)
    workflow.add_edge("Orchestrator", "TrendScout")
    workflow.add_edge("Orchestrator", "RegionScope")
    workflow.add_edge("Orchestrator", "GenreProfiler")
    workflow.add_edge("Orchestrator", "MLAnalyst")
    
    # Fan in to RecommendEngine
    workflow.add_edge("TrendScout", "RecommendEngine")
    workflow.add_edge("RegionScope", "RecommendEngine")
    workflow.add_edge("GenreProfiler", "RecommendEngine")
    workflow.add_edge("MLAnalyst", "RecommendEngine")
    
    workflow.add_edge("RecommendEngine", "VizPlanner")
    workflow.add_edge("VizPlanner", END)
    
    return workflow.compile()


# ─── Main Entry Point ────────────────────────────────────────────────────────

def analyze_query(agent_graph, df, query, chat_history=None):
    """
    Executes the multi-agent graph with the given query and dataframe.
    Returns the formatted final report and metadata.
    """
    if chat_history is None:
        chat_history = []
    
    inputs = {
        "query": query,
        "df": df,
        "chat_history": chat_history,
        "agent_trace": [],
        "token_usage": {}
    }
    
    # Invoke graph execution
    result = agent_graph.invoke(inputs)
    
    # Format the final report
    active = result.get("active_specialists", [])
    output = f"### 🎬 CineInsight AI Report\n\n"
    
    if "TrendScout" in active and result.get('trend_analysis') != "Not activated.":
        output += f"**📈 TrendScout Findings:**\n{result.get('trend_analysis')}\n\n"
    if "RegionScope" in active and result.get('region_analysis') != "Not activated.":
        output += f"**🌍 RegionScope Findings:**\n{result.get('region_analysis')}\n\n"
    if "GenreProfiler" in active and result.get('genre_analysis') != "Not activated.":
        output += f"**🎭 GenreProfiler Findings:**\n{result.get('genre_analysis')}\n\n"
    if "MLAnalyst" in active and result.get('ml_analysis') != "Not activated.":
        output += f"**🧠 ML Analysis:**\n{result.get('ml_analysis')}\n\n"
    
    output += f"### 💡 Strategic Recommendations\n{result.get('recommendations')}\n\n"
    output += f"### 📊 Visualization Plan\n{result.get('visualization')}\n"
    
    return {
        "output": output,
        "agent_trace": result.get("agent_trace", []),
        "token_usage": result.get("token_usage", {}),
        "viz_data": result.get("viz_data", {}),
        "active_specialists": active
    }
