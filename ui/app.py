import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as plt_sns
import os
import json
from dotenv import load_dotenv

# Ensure we can import from parent directory
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_loader import load_data
from agents.orchestrator import build_multi_agent_graph
from data.rag_engine import build_or_load_index

# Load environment variables
load_dotenv()

st.set_page_config(page_title="CineInsight AI", page_icon="🎬", layout="wide")

st.title("🎬 CineInsight AI")
st.markdown("""
This multi-agent AI system analyzes Netflix datasets to uncover trends, formulate content strategy, and answer complex business questions using LLMs and FAISS-based RAG.
""")

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Google Gemini API Key:", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
    if api_key and api_key != "your-api-key-here":
        os.environ["GOOGLE_API_KEY"] = api_key
    elif not api_key:
        st.warning("Please enter an API key to use the AI Agent.")
    
    st.markdown("---")
    st.header("📊 Dataset Overview")
    
    # Load Data
    try:
        df = load_data("netflix_titles.csv")
        st.success(f"Dataset loaded! ({df.shape[0]} rows)")
        
        st.metric("Total Titles", len(df))
        st.metric("Movies", len(df[df['type'] == 'Movie']))
        st.metric("TV Shows", len(df[df['type'] == 'TV Show']))
        
        if st.button("Rebuild RAG Index"):
            with st.spinner("Building FAISS index..."):
                build_or_load_index(df, force_rebuild=True)
                st.success("RAG Index Built!")
                
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        df = None

# --- Main App Content ---
if df is not None:
    tab1, tab2 = st.tabs(["💬 AI Strategist (Chat)", "📈 Quick Dashboard"])
    
    # TAB 1: AI Chat
    with tab1:
        st.subheader("Chat with CineInsight AI")
        
        # Example queries as chips
        st.markdown("**Try asking:**")
        cols = st.columns(3)
        if cols[0].button("Are movies or TV shows growing faster?"):
            st.session_state.current_prompt = "Are movies or TV shows growing faster in recent years?"
        if cols[1].button("Recommend a strategy for documentaries."):
            st.session_state.current_prompt = "Recommend a strategy for documentaries based on current supply."
        if cols[2].button("What are common themes in Sci-Fi?"):
            st.session_state.current_prompt = "What are common themes in Sci-Fi movies based on their descriptions?"
            
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = [
                {"role": "assistant", "content": "Hello! I'm CineInsight AI. What would you like to know about our catalog today?"}
            ]

        # Display chat messages from history on app rerun
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "chart" in message:
                    st.pyplot(message["chart"])
                if "trace" in message:
                    with st.expander("🕵️ Agent Trace"):
                        st.json(message["trace"])

        # Accept user input
        prompt = st.chat_input("Ask a strategic question...")
        if prompt or getattr(st.session_state, 'current_prompt', None):
            prompt = prompt if prompt else st.session_state.current_prompt
            st.session_state.current_prompt = None # Clear it
            
            if not os.getenv("GOOGLE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
                st.error("Missing API Key. Please provide one in the sidebar.")
            else:
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Agents are analyzing..."):
                        try:
                            # Contextual memory
                            chat_history = "\\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages[-3:]])
                            full_query = f"Conversation History:\\n{chat_history}\\n\\nCurrent Query: {prompt}"
                            
                            agent_graph = build_multi_agent_graph()
                            result = agent_graph.invoke({"query": full_query, "df": df})
                            
                            # Build response text
                            active = result.get("active_specialists", [])
                            output_text = f"### 💡 Strategic Recommendations\\n{result.get('recommendations', 'No recommendations generated.')}\\n"
                            
                            st.markdown(output_text)
                            
                            # Trace Info
                            trace_info = {
                                "Active Specialists": active,
                                "RAG Activated": bool(result.get("rag_context")),
                                "Trend Analysis": result.get("trend_analysis")[:200] + "..." if result.get("trend_analysis") != "Not activated." else "Skipped",
                                "Region Analysis": result.get("region_analysis")[:200] + "..." if result.get("region_analysis") != "Not activated." else "Skipped",
                                "Genre Analysis": result.get("genre_analysis")[:200] + "..." if result.get("genre_analysis") != "Not activated." else "Skipped",
                            }
                            with st.expander("🕵️ Agent Trace"):
                                st.json(trace_info)
                                
                            # Chart Rendering
                            fig = None
                            viz_json = result.get("visualization", "")
                            try:
                                # Try to parse json from output
                                viz_data = json.loads(viz_json.strip().strip("```json").strip("```").strip())
                                if viz_data.get("chart_type"):
                                    st.info(f"📊 **VizPlanner Suggests:** {viz_data.get('reasoning')}")
                                    fig, ax = plt.subplots(figsize=(8, 4))
                                    
                                    # Very basic auto-charting logic
                                    chart_type = viz_data.get("chart_type")
                                    x_axis = viz_data.get("x_axis_field")
                                    
                                    if chart_type == "bar" and x_axis in df.columns:
                                        df[x_axis].value_counts().head(10).plot(kind='bar', ax=ax, color='#E50914')
                                        st.pyplot(fig)
                                    elif chart_type == "pie" and x_axis in df.columns:
                                        df[x_axis].value_counts().head(5).plot(kind='pie', ax=ax, autopct='%1.1f%%')
                                        st.pyplot(fig)
                            except Exception as parse_e:
                                pass
                                
                            # Save to memory
                            st.session_state.messages.append({
                                "role": "assistant", 
                                "content": output_text,
                                "trace": trace_info,
                                "chart": fig
                            })
                            
                        except Exception as e:
                            st.error(f"Agent failed: {e}")
                            
    # TAB 2: Quick Dashboard
    with tab2:
        st.subheader("Content Overview Visualizations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Distribution of Types
            fig, ax = plt.subplots(figsize=(6, 4))
            df['type'].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax, colors=['#E50914', '#221F1F'])
            ax.set_ylabel('')
            ax.set_title('Movies vs TV Shows')
            st.pyplot(fig)
            
        with col2:
            # Top Ratings
            fig, ax = plt.subplots(figsize=(6, 4))
            top_ratings = df['rating'].value_counts().head(5)
            plt_sns.barplot(x=top_ratings.index, y=top_ratings.values, ax=ax, palette="Reds_r")
            ax.set_title('Top 5 Content Ratings')
            st.pyplot(fig)
