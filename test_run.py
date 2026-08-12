import os
from data_loader import load_data
from agent import build_multi_agent_graph, analyze_query

def main():
    print("Loading synthetic data...")
    df = load_data()
    
    print("\nBuilding multi-agent graph...")
    agent_graph = build_multi_agent_graph()
    
    query = "What are the most common genres in the dataset, and what are the recommendations?"
    print(f"\nSubmitting query: '{query}'")
    
    try:
        result = analyze_query(agent_graph, df, query)
        print("\n--- FINAL OUTPUT ---")
        print(result)
    except Exception as e:
        print("\n--- ERROR ---")
        print(e)

if __name__ == "__main__":
    main()
