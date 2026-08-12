import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as plt_sns
import os
from dotenv import load_dotenv

from data_loader import load_data
from agent import build_multi_agent_graph, analyze_query

# Load environment variables
load_dotenv()

st.set_page_config(page_title="CineInsight AI", page_icon="🎬", layout="wide")

st.title("🎬 CineInsight AI")
st.markdown("""
This AI agent analyzes Netflix datasets to help you uncover trends, formulate content strategy, and answer ad-hoc business questions.
""")

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Google Gemini API Key:", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    else:
        st.warning("Please enter an API key to use the AI Agent.")
    
    st.markdown("---")
    st.header("📊 Dataset Overview")
    
    # Load Data
    try:
        df = load_data()
        st.success(f"Dataset loaded successfully! ({df.shape[0]} rows)")
        
        st.metric("Total Titles", len(df))
        st.metric("Movies", len(df[df['type'] == 'Movie']))
        st.metric("TV Shows", len(df[df['type'] == 'TV Show']))
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        df = None

# --- Main App Content ---
if df is not None:
    tab1, tab2, tab3 = st.tabs(["💬 AI Strategist (Chat)", "📈 Quick Dashboard", "🗄️ Raw Data"])
    
    # TAB 1: AI Chat
    with tab1:
        st.subheader("Chat with CineInsight AI")
        st.markdown("Ask natural language questions about the dataset. The AI will write Pandas code to analyze the data and provide strategic insights.")
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = [
                {"role": "assistant", "content": "Hello! I'm CineInsight AI, your intelligent Netflix Content Strategy Analysis Agent. What would you like to know about our catalog today? (e.g., 'What are the top 3 most common genres?', 'Are movies or TV shows growing faster in recent years?')"}
            ]

        # Display chat messages from history on app rerun
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Accept user input
        if prompt := st.chat_input("Ask a strategic question..."):
            if not os.getenv("GOOGLE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
                st.error("Missing API Key. Please provide one in the sidebar.")
            else:
                # Add user message to chat history
                st.session_state.messages.append({"role": "user", "content": prompt})
                # Display user message in chat message container
                with st.chat_message("user"):
                    st.markdown(prompt)

                # Display assistant response in chat message container
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing data..."):
                        try:
                            # Create agent on the fly (or you could cache it)
                            agent_graph = build_multi_agent_graph()
                            response = analyze_query(agent_graph, df, prompt)
                            st.markdown(response)
                            # Add assistant response to chat history
                            st.session_state.messages.append({"role": "assistant", "content": response})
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
            
        st.markdown("### Content Added Over Time")
        # Extract year added if possible
        df['year_added'] = pd.to_datetime(df['date_added'], errors='coerce').dt.year
        yearly_counts = df.groupby(['year_added', 'type']).size().unstack().fillna(0)
        
        fig, ax = plt.subplots(figsize=(10, 4))
        yearly_counts.plot(kind='line', ax=ax, marker='o', color=['#E50914', '#221F1F'])
        ax.set_title('Content Added to Netflix Over Time')
        ax.set_xlabel('Year')
        ax.set_ylabel('Number of Titles')
        st.pyplot(fig)

    # TAB 3: Raw Data
    with tab3:
        st.subheader("Raw Dataset")
        st.dataframe(df)
