import pandas as pd
import numpy as np
import os
import random
from datetime import datetime, timedelta

def generate_synthetic_netflix_data(filepath="netflix_titles.csv", num_records=1000):
    """Generates a synthetic Netflix dataset if it doesn't exist."""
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
    
    description_templates = [
        "A gripping {adj} {noun} that explores themes of {theme} in a {setting} setting.",
        "When {character} discovers {discovery}, they must navigate a world of {theme} and {conflict}.",
        "Set in {setting}, this {adj} {noun} follows characters dealing with {theme}.",
        "An {adj} tale of {theme} and {conflict}, featuring unforgettable performances.",
        "This {noun} takes viewers on a {adj} journey through {setting}, exploring {theme}.",
        "A {adj} exploration of {theme} that challenges conventional {noun} storytelling.",
        "In this {adj} {noun}, a group of unlikely heroes face {conflict} in {setting}.",
        "A heartfelt {noun} about {theme}, set against the backdrop of {setting}.",
    ]
    adjectives = ["gripping", "heartwarming", "dark", "thrilling", "lighthearted", "intense", "quirky", "suspenseful", "emotional", "action-packed"]
    nouns = ["drama", "comedy", "thriller", "documentary", "adventure", "mystery", "story", "saga"]
    themes = ["love and loss", "family bonds", "survival", "identity", "justice", "redemption", "friendship", "power and corruption", "coming of age", "betrayal"]
    settings = ["modern-day Tokyo", "1920s New York", "rural India", "dystopian future", "small-town America", "war-torn Europe", "coastal Spain", "urban London"]
    characters = ["a young detective", "an aging professor", "a rebellious teenager", "a retired spy", "a struggling artist", "a tech entrepreneur"]
    discoveries = ["a hidden truth", "a family secret", "a mysterious artifact", "an ancient conspiracy", "a coded message"]
    conflicts = ["deception", "rivalry", "survival against odds", "moral dilemmas", "societal pressure"]

    data = []
    start_date = datetime(2015, 1, 1)
    
    for i in range(num_records):
        show_type = random.choices(types, weights=[0.65, 0.35])[0]
        
        if show_type == "Movie":
            duration = f"{random.randint(60, 180)} min"
        else:
            seasons = random.randint(1, 9)
            duration = f"{seasons} Season{'s' if seasons > 1 else ''}"
            
        date_added = start_date + timedelta(days=random.randint(0, 365*8))
        release_year = date_added.year - random.randint(0, 20)
        
        # Generate varied descriptions
        template = random.choice(description_templates)
        desc = template.format(
            adj=random.choice(adjectives),
            noun=random.choice(nouns),
            theme=random.choice(themes),
            setting=random.choice(settings),
            character=random.choice(characters),
            discovery=random.choice(discoveries),
            conflict=random.choice(conflicts)
        )
        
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
            "description": desc
        }
        data.append(record)
        
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False)
    print(f"Synthetic dataset saved to {filepath}")
    return df


def load_data(filepath="netflix_titles.csv"):
    """Loads the dataset, ensuring it exists first."""
    return generate_synthetic_netflix_data(filepath)


def prepare_features(df):
    """
    Prepares the DataFrame with additional computed columns for ML and analysis.
    Returns the enhanced DataFrame (does not modify the original).
    """
    df = df.copy()
    
    # Parse date_added into datetime
    df['date_added_parsed'] = pd.to_datetime(df['date_added'], errors='coerce')
    df['year_added'] = df['date_added_parsed'].dt.year
    df['month_added'] = df['date_added_parsed'].dt.month
    
    # Parse duration into numeric
    df['duration_numeric'] = df['duration'].apply(_parse_duration)
    
    # Explode genres into a list column
    df['genre_list'] = df['listed_in'].apply(lambda x: [g.strip() for g in str(x).split(',')] if pd.notna(x) else [])
    
    # Fill missing countries
    df['country_clean'] = df['country'].fillna('Unknown')
    
    return df


def _parse_duration(val):
    """Converts duration string to numeric (minutes for movies, seasons for TV)."""
    if pd.isna(val):
        return 0
    val = str(val).strip()
    if 'min' in val:
        try:
            return int(val.replace('min', '').strip())
        except ValueError:
            return 0
    elif 'Season' in val:
        try:
            return int(val.split()[0])
        except (ValueError, IndexError):
            return 0
    return 0


def get_ml_encoded_features(df):
    """
    Creates a fully encoded feature matrix for ML models.
    Returns: feature_df (encoded), label_series (ratings)
    """
    df = prepare_features(df)
    
    # Features: type, duration_numeric, country_clean, each genre as binary
    all_genres = set()
    for gl in df['genre_list']:
        all_genres.update(gl)
    all_genres = sorted(all_genres)
    
    # Binary genre columns
    for genre in all_genres:
        df[f'genre_{genre}'] = df['genre_list'].apply(lambda x: 1 if genre in x else 0)
    
    # Encode type
    df['type_encoded'] = (df['type'] == 'Movie').astype(int)
    
    # Encode country (top 8 + Other)
    top_countries = df['country_clean'].value_counts().head(8).index.tolist()
    for c in top_countries:
        df[f'country_{c}'] = (df['country_clean'] == c).astype(int)
    
    # Build feature matrix
    feature_cols = ['type_encoded', 'duration_numeric', 'release_year']
    feature_cols += [f'genre_{g}' for g in all_genres]
    feature_cols += [f'country_{c}' for c in top_countries]
    
    feature_df = df[feature_cols].fillna(0)
    labels = df['rating']
    
    return feature_df, labels, df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(f"Data shape: {df.shape}")
    
    df_prep = prepare_features(df)
    print(f"\nPrepared columns: {df_prep.columns.tolist()}")
    
    features, labels, _ = get_ml_encoded_features(df)
    print(f"\nML features shape: {features.shape}")
    print(f"Labels distribution:\n{labels.value_counts()}")
