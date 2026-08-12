import os
import json
from typing import TypedDict, List, Any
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

class AgentState(TypedDict):
    query: str
    df: Any
    active_specialists: List[str]
    trend_analysis: str
    region_analysis: str
    genre_analysis: str
    recommendations: str
    visualization: str
    final_output: str

def build_specialist(name, role_prompt, df):
    llm = get_llm(temperature=0.0)
    agent = create_pandas_dataframe_agent(
        llm, 
        df, 
        verbose=True, 
        prefix=role_prompt,
        agent_type="openai-tools" if os.getenv("OPENAI_API_KEY") else "zero-shot-react-description",
        allow_dangerous_code=True
    )
    return agent

# --- Node Definitions ---

def orchestrator(state: AgentState):
    llm = get_llm(temperature=0.0)
    router_prompt = f"""You are the CineInsight AI Orchestrator. 
Analyze the user query: "{state['query']}"
Decide which specialist agents need to analyze the data. You must return a valid JSON object matching this schema:
{{
  "call_trendscout": boolean,
  "call_regionscope": boolean,
  "call_genreprofiler": boolean
}}
Return ONLY JSON. If the query asks a general question, set all to true.
"""
    response = llm.invoke([SystemMessage(content=router_prompt)])
    try:
        content = response.content.strip().strip("```json").strip("```").strip()
        decision = json.loads(content)
    except Exception as e:
        # Fallback
        decision = {"call_trendscout": True, "call_regionscope": True, "call_genreprofiler": True}
    
    active = []
    if decision.get("call_trendscout"): active.append("TrendScout")
    if decision.get("call_regionscope"): active.append("RegionScope")
    if decision.get("call_genreprofiler"): active.append("GenreProfiler")
    
    if not active:
        active = ["TrendScout", "RegionScope", "GenreProfiler"]
        
    return {"active_specialists": active}

def trendscout_node(state: AgentState):
    if "TrendScout" not in state.get("active_specialists", []):
        return {"trend_analysis": "Not activated."}
    
    prompt = """You are TrendScout, a data-trend specialist agent. Your job is to detect patterns over time in the Netflix dataset — spikes/drops in content released by year, shifting genre popularity, and changes in ratings distribution. Report only statistically noticeable trends (not noise), and state the time range and magnitude of each trend clearly.
Output: bullet list of trends, each with year range + % change."""
    
    agent = build_specialist("TrendScout", prompt, state["df"])
    try:
        out = agent.invoke(state["query"])
        return {"trend_analysis": out.get("output", "No trend analysis generated.")}
    except Exception as e:
        return {"trend_analysis": f"Error during analysis: {str(e)}"}

def regionscope_node(state: AgentState):
    if "RegionScope" not in state.get("active_specialists", []):
        return {"region_analysis": "Not activated."}
        
    prompt = """You are RegionScope, a geographic content-distribution analyst. Analyze Netflix content by country/region — where content is produced, which regions are under-represented, and which genres dominate specific markets. Highlight expansion opportunities in low-supply, high-demand regions if the data suggests any.
Output: region-by-region summary + 1 expansion recommendation."""

    agent = build_specialist("RegionScope", prompt, state["df"])
    try:
        out = agent.invoke(state["query"])
        return {"region_analysis": out.get("output", "No region analysis generated.")}
    except Exception as e:
        return {"region_analysis": f"Error during analysis: {str(e)}"}

def genreprofiler_node(state: AgentState):
    if "GenreProfiler" not in state.get("active_specialists", []):
        return {"genre_analysis": "Not activated."}
        
    prompt = """You are GenreProfiler, an agent focused on genre and content-type composition (Movies vs TV Shows, listed_in categories). Break down proportions, identify oversaturated vs underrepresented genres, and flag genre combinations that appear frequently together.
Output: genre breakdown table (in words) + gap analysis."""

    agent = build_specialist("GenreProfiler", prompt, state["df"])
    try:
        out = agent.invoke(state["query"])
        return {"genre_analysis": out.get("output", "No genre analysis generated.")}
    except Exception as e:
        return {"genre_analysis": f"Error during analysis: {str(e)}"}

def recommend_node(state: AgentState):
    llm = get_llm(temperature=0.2)
    prompt = f"""You are RecommendEngine, a business strategy agent.
You have received the following summaries from specialist agents regarding the user query: "{state['query']}"

TrendScout Findings: {state.get('trend_analysis', 'N/A')}
RegionScope Findings: {state.get('region_analysis', 'N/A')}
GenreProfiler Findings: {state.get('genre_analysis', 'N/A')}

Turn these findings into 3-5 concrete, prioritized content-strategy recommendations for a streaming platform's leadership team. Each recommendation must reference the data point that supports it.
Output: numbered recommendations, each 1-2 sentences, data-backed.
"""
    res = llm.invoke([SystemMessage(content=prompt)])
    return {"recommendations": res.content}

def vizplanner_node(state: AgentState):
    llm = get_llm(temperature=0.0)
    prompt = f"""You are VizPlanner, a data visualization specialist.
Based on the user query: "{state['query']}" and the recommendations:
{state.get('recommendations', '')}

Decide the single best chart type (bar, line, pie, heatmap, choropleth map) to represent the most important insight, and specify exact axes/fields to plot. You do not analyze data — you only recommend how to visualize it.
Output: chart type, x-axis, y-axis/values, and one-line reasoning.
"""
    res = llm.invoke([SystemMessage(content=prompt)])
    return {"visualization": res.content}


# --- Graph Construction ---

def build_multi_agent_graph():
    """Builds and compiles the LangGraph state graph."""
    workflow = StateGraph(AgentState)
    
    workflow.add_node("Orchestrator", orchestrator)
    workflow.add_node("TrendScout", trendscout_node)
    workflow.add_node("RegionScope", regionscope_node)
    workflow.add_node("GenreProfiler", genreprofiler_node)
    workflow.add_node("RecommendEngine", recommend_node)
    workflow.add_node("VizPlanner", vizplanner_node)
    
    workflow.set_entry_point("Orchestrator")
    
    # Fan out to specialists
    workflow.add_edge("Orchestrator", "TrendScout")
    workflow.add_edge("Orchestrator", "RegionScope")
    workflow.add_edge("Orchestrator", "GenreProfiler")
    
    # Fan in to RecommendEngine
    workflow.add_edge("TrendScout", "RecommendEngine")
    workflow.add_edge("RegionScope", "RecommendEngine")
    workflow.add_edge("GenreProfiler", "RecommendEngine")
    
    workflow.add_edge("RecommendEngine", "VizPlanner")
    workflow.add_edge("VizPlanner", END)
    
    return workflow.compile()

# --- Main Entry Point for the App ---

def analyze_query(agent_graph, df, query):
    """Executes the multi-agent graph with the given query and dataframe."""
    inputs = {"query": query, "df": df}
    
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
        
    output += f"### 💡 Strategic Recommendations\n{result.get('recommendations')}\n\n"
    output += f"### 📊 Visualization Plan\n{result.get('visualization')}\n"
    
    return output
