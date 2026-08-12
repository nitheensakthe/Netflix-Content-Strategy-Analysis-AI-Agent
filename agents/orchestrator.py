import json
from typing import TypedDict, List, Any
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, END
from agents.specialists import (
    trendscout_node, regionscope_node, genreprofiler_node, 
    recommend_node, vizplanner_node, get_llm
)
from data.rag_engine import build_or_load_index, retrieve_relevant_rows

class AgentState(TypedDict):
    query: str
    df: Any
    active_specialists: List[str]
    rag_context: str
    trend_analysis: str
    region_analysis: str
    genre_analysis: str
    recommendations: str
    visualization: str
    final_output: str

# Lazy loading of FAISS to avoid blocking startup
_rag_index = None
_rag_model = None

def get_rag_components(df):
    global _rag_index, _rag_model
    if _rag_index is None:
        _rag_index, _rag_model = build_or_load_index(df)
    return _rag_index, _rag_model

def orchestrator(state: AgentState):
    llm = get_llm(temperature=0.0)
    router_prompt = f"""You are the CineInsight AI Orchestrator. 
Analyze the user query: "{state['query']}"
Decide which specialist agents need to analyze the data. You must return a valid JSON object matching this schema:
{{
  "call_trendscout": boolean,
  "call_regionscope": boolean,
  "call_genreprofiler": boolean,
  "needs_rag": boolean
}}
Return ONLY JSON. If the query asks a general question, set all to true. If the query asks about themes, descriptions, or specific show plots, set needs_rag to true.
"""
    response = llm.invoke([SystemMessage(content=router_prompt)])
    try:
        content = response.content.strip().strip("```json").strip("```").strip()
        decision = json.loads(content)
    except Exception as e:
        decision = {"call_trendscout": True, "call_regionscope": True, "call_genreprofiler": True, "needs_rag": False}
    
    active = []
    if decision.get("call_trendscout"): active.append("TrendScout")
    if decision.get("call_regionscope"): active.append("RegionScope")
    if decision.get("call_genreprofiler"): active.append("GenreProfiler")
    
    if not active:
        active = ["TrendScout", "RegionScope", "GenreProfiler"]
        
    rag_context = ""
    if decision.get("needs_rag", False):
        try:
            index, model = get_rag_components(state["df"])
            rows = retrieve_relevant_rows(state["query"], state["df"], index, model)
            rag_context = "\\n".join([f"- {r['title']} ({r['type']}): {r['description']}" for r in rows])
        except Exception as e:
            rag_context = f"Failed to retrieve RAG context: {e}"
            
    return {"active_specialists": active, "rag_context": rag_context}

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
