"""
theme_analyzer.py — Sentiment & Theme Analysis for CineInsight AI
Tags each title's description with themes using keyword classification.
"""
import pandas as pd
import re
from collections import Counter


# Theme keyword mappings
THEME_KEYWORDS = {
    "romantic": [
        "love", "romance", "romantic", "heart", "passion", "relationship",
        "wedding", "couple", "affair", "dating", "soulmate", "heartwarming"
    ],
    "dark/thriller": [
        "dark", "thriller", "suspense", "murder", "kill", "death", "sinister",
        "twisted", "crime", "danger", "fear", "terror", "haunting", "menacing",
        "gritty", "noir", "corruption", "betrayal", "conspiracy"
    ],
    "family-friendly": [
        "family", "kids", "children", "friendly", "fun", "adventure",
        "animated", "cartoon", "magical", "friendship", "school", "young",
        "lighthearted", "wholesome", "heartfelt"
    ],
    "action-packed": [
        "action", "fight", "battle", "war", "hero", "explosion",
        "chase", "mission", "combat", "warrior", "survival", "intense",
        "adrenaline", "power", "strength"
    ],
    "documentary/educational": [
        "documentary", "real", "true story", "based on", "history",
        "educational", "science", "nature", "investigat", "exploration",
        "society", "culture", "political"
    ],
    "comedy/lighthearted": [
        "comedy", "funny", "laugh", "humor", "hilarious", "quirky",
        "witty", "satire", "parody", "comic", "amusing", "lighthearted",
        "playful"
    ]
}


def analyze_themes(df):
    """
    Analyzes description text and assigns theme tags to each title.
    Falls back to genre-based classification if descriptions are synthetic/identical.
    
    Args:
        df: DataFrame with 'description' and 'listed_in' columns
    Returns:
        DataFrame with added 'themes' column (list of theme strings)
    """
    df = df.copy()
    
    # Check if descriptions are varied enough for text analysis
    unique_descs = df['description'].nunique()
    total_rows = len(df)
    desc_variety = unique_descs / total_rows if total_rows > 0 else 0
    
    if desc_variety < 0.5:
        # Descriptions are too similar (e.g., synthetic) — use genre-based fallback
        df['themes'] = df.apply(_genre_based_themes, axis=1)
        df['theme_source'] = 'genre-based'
    else:
        # Use keyword-based classification on descriptions
        df['themes'] = df['description'].apply(_classify_text)
        df['theme_source'] = 'description-based'
    
    # Ensure every row has at least one theme
    df['themes'] = df['themes'].apply(lambda x: x if x else ['uncategorized'])
    
    return df


def _classify_text(text):
    """Classifies text into themes based on keyword matching."""
    if pd.isna(text) or len(str(text).strip()) < 10:
        return ['uncategorized']
    
    text_lower = str(text).lower()
    matched_themes = []
    
    for theme, keywords in THEME_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score >= 2:  # Require at least 2 keyword matches
            matched_themes.append(theme)
    
    return matched_themes if matched_themes else ['uncategorized']


def _genre_based_themes(row):
    """Fallback: infer themes from genre/listed_in column."""
    genres = str(row.get('listed_in', '')).lower()
    rating = str(row.get('rating', '')).upper()
    themes = []
    
    if any(g in genres for g in ['horror', 'thriller', 'crime']):
        themes.append('dark/thriller')
    if any(g in genres for g in ['comedy', 'stand-up']):
        themes.append('comedy/lighthearted')
    if any(g in genres for g in ['action', 'adventure']):
        themes.append('action-packed')
    if any(g in genres for g in ['documentary', 'docuseries']):
        themes.append('documentary/educational')
    if any(g in genres for g in ['drama', 'romantic']):
        themes.append('romantic')
    if any(g in genres for g in ['kids', 'anime', 'family']):
        themes.append('family-friendly')
    if rating in ['TV-Y', 'TV-Y7', 'TV-G', 'G', 'PG']:
        if 'family-friendly' not in themes:
            themes.append('family-friendly')
    
    return themes


def get_theme_distribution(df):
    """
    Returns theme distribution across the dataset.
    
    Returns:
        dict with theme counts and percentages
    """
    df_themed = analyze_themes(df)
    
    all_themes = []
    for theme_list in df_themed['themes']:
        all_themes.extend(theme_list)
    
    counts = Counter(all_themes)
    total = len(df_themed)
    
    distribution = {
        theme: {
            "count": count,
            "percentage": round(count / total * 100, 1)
        }
        for theme, count in counts.most_common()
    }
    
    return distribution


def get_theme_by_genre(df):
    """
    Cross-tabulates themes against genres.
    
    Returns:
        DataFrame with genres as rows and themes as columns (counts)
    """
    df_themed = analyze_themes(df)
    
    # Explode genres
    rows = []
    for _, row in df_themed.iterrows():
        genres = [g.strip() for g in str(row['listed_in']).split(',')]
        for genre in genres:
            for theme in row['themes']:
                rows.append({'genre': genre, 'theme': theme})
    
    if not rows:
        return pd.DataFrame()
    
    cross_tab = pd.DataFrame(rows).groupby(['genre', 'theme']).size().unstack(fill_value=0)
    return cross_tab


def get_theme_by_year(df):
    """
    Returns theme counts by year.
    
    Returns:
        DataFrame with years as rows and themes as columns
    """
    df_themed = analyze_themes(df)
    df_themed['year_added'] = pd.to_datetime(df_themed['date_added'], errors='coerce').dt.year
    
    rows = []
    for _, row in df_themed.iterrows():
        if pd.notna(row.get('year_added')):
            for theme in row['themes']:
                rows.append({'year': int(row['year_added']), 'theme': theme})
    
    if not rows:
        return pd.DataFrame()
    
    cross_tab = pd.DataFrame(rows).groupby(['year', 'theme']).size().unstack(fill_value=0)
    return cross_tab.sort_index()


if __name__ == "__main__":
    from data_loader import load_data
    
    df = load_data()
    
    print("=" * 50)
    print("THEME DISTRIBUTION")
    print("=" * 50)
    dist = get_theme_distribution(df)
    for theme, info in dist.items():
        print(f"  {theme}: {info['count']} ({info['percentage']}%)")
    
    print("\n" + "=" * 50)
    print("THEME × GENRE CROSS-TAB (top 5)")
    print("=" * 50)
    cross = get_theme_by_genre(df)
    if not cross.empty:
        print(cross.head(8).to_string())
    
    print("\n" + "=" * 50)
    print("THEME × YEAR")
    print("=" * 50)
    by_year = get_theme_by_year(df)
    if not by_year.empty:
        print(by_year.tail(5).to_string())
