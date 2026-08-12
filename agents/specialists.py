import os
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

def get_llm(temperature=0.0):
    """Returns the appropriate LLM based on available API keys."""
    if os.getenv("GOOGLE_API_KEY") and os.getenv("GOOGLE_API_KEY") != "your-api-key-here":
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=temperature
        )
    elif os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_API_KEY") != "your-api-key-here" and ChatOpenAI:
        return ChatOpenAI(
            temperature=temperature,
            model="gpt-3.5-turbo"
        )
    else:
        raise ValueError("No valid API key found. Please set GOOGLE_API_KEY or OPENAI_API_KEY in your .env file.")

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

def trendscout_node(state):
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

def regionscope_node(state):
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

def genreprofiler_node(state):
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

def recommend_node(state):
    llm = get_llm(temperature=0.2)
    prompt = f"""You are RecommendEngine, a business strategy agent.
You have received the following summaries from specialist agents regarding the user query: "{state['query']}"

TrendScout Findings: {state.get('trend_analysis', 'N/A')}
RegionScope Findings: {state.get('region_analysis', 'N/A')}
GenreProfiler Findings: {state.get('genre_analysis', 'N/A')}

Context from RAG (if any):
{state.get('rag_context', 'N/A')}

Turn these findings into 3-5 concrete, prioritized content-strategy recommendations for a streaming platform's leadership team. Each recommendation must reference the data point that supports it.
Output: numbered recommendations, each 1-2 sentences, data-backed.
"""
    res = llm.invoke([SystemMessage(content=prompt)])
    return {"recommendations": res.content}

def vizplanner_node(state):
    llm = get_llm(temperature=0.0)
    prompt = f"""You are VizPlanner, a data visualization specialist.
Based on the user query: "{state['query']}" and the recommendations:
{state.get('recommendations', '')}

Decide the single best chart type (bar, line, pie, heatmap) to represent the most important insight. 
IMPORTANT: Output your decision strictly as a JSON object with this exact structure:
{{
  "chart_type": "bar" | "line" | "pie",
  "x_axis_field": "name of field for x axis",
  "y_axis_field": "name of field for y axis",
  "reasoning": "one-line reasoning"
}}
"""
    res = llm.invoke([SystemMessage(content=prompt)])
    return {"visualization": res.content}
