import pandas as pd
import numpy as np
import os
import random
from datetime import datetime, timedelta

def generate_synthetic_netflix_data(filepath="netflix_titles.csv", num_records=1000):
    """Generates a synthetic Netflix dataset if it doesn't exist."""
    # Note: Using absolute paths or relying on cwd is risky. We'll ensure it resolves to the root project dir.
    # We will assume this is run with cwd as the root project directory.
    if os.path.exists(filepath):
        print(f"Dataset already exists at {filepath}. Loading existing data.")
        return pd.read_csv(filepath)

    print(f"Generating synthetic dataset with {num_records} records...")
    
    types = ["Movie", "TV Show"]
    genres = [
        "Action & Adventure", "Comedies", "Dramas", "Horror Movies", 
        "Sci-Fi & Fantasy", "Thrillers", "Documentaries", "Stand-Up Comedy",
        "Kids' TV", "Anime Series", "International TV Shows", "Crime TV Shows"
    ]
    countries = ["United States", "India", "United Kingdom", "Japan", "South Korea", "Canada", "Spain", "France"]
    ratings = ["TV-MA", "TV-14", "R", "PG-13", "TV-PG", "PG", "TV-Y", "TV-Y7", "NR"]
    
    data = []
    start_date = datetime(2015, 1, 1)
    
    for i in range(num_records):
        show_type = random.choices(types, weights=[0.65, 0.35])[0]
        
        # Determine duration format based on type
        if show_type == "Movie":
            duration = f"{random.randint(60, 180)} min"
        else:
            seasons = random.randint(1, 9)
            duration = f"{seasons} Season{'s' if seasons > 1 else ''}"
            
        date_added = start_date + timedelta(days=random.randint(0, 365*8))
        release_year = date_added.year - random.randint(0, 20)
        
        record = {
            "show_id": f"s{i+1}",
            "type": show_type,
            "title": f"Synthetic Title {i+1}",
            "director": f"Director {random.randint(1, 200)}" if random.random() > 0.3 else np.nan,
            "cast": ", ".join([f"Actor {random.randint(1, 1000)}" for _ in range(random.randint(2, 8))]) if random.random() > 0.1 else np.nan,
            "country": random.choice(countries) if random.random() > 0.1 else np.nan,
            "date_added": date_added.strftime("%B %d, %Y"),
            "release_year": release_year,
            "rating": random.choice(ratings),
            "duration": duration,
            "listed_in": ", ".join(random.sample(genres, k=random.randint(1, 3))),
            "description": f"This is a synthetic description for title {i+1}. It features exciting plot twists and memorable characters."
        }
        data.append(record)
        
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False)
    print(f"Synthetic dataset saved to {filepath}")
    return df

def load_data(filepath="netflix_titles.csv"):
    """Loads the dataset, ensuring it exists first."""
    return generate_synthetic_netflix_data(filepath)

# --- Helper functions for agents to query the dataset ---

def get_trend_by_year(df):
    """Returns content added per year broken down by type."""
    df['year_added'] = pd.to_datetime(df['date_added'], errors='coerce').dt.year
    return df.groupby(['year_added', 'type']).size().unstack().fillna(0).to_dict()

def get_region_stats(df):
    """Returns top 5 countries producing content."""
    return df['country'].value_counts().head(5).to_dict()

def get_genre_breakdown(df):
    """Returns counts of individual genres."""
    # Split genres and count
    genres = df['listed_in'].str.split(', ').explode()
    return genres.value_counts().head(10).to_dict()
