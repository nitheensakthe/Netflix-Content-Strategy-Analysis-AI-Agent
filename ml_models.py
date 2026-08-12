"""
ml_models.py — Real ML Intelligence for CineInsight AI
Provides: Rating Prediction, Content Persona Clustering, Anomaly Detection
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from data_loader import prepare_features, get_ml_encoded_features


# ─── Rating Predictor ────────────────────────────────────────────────────────

def train_rating_predictor(df):
    """
    Trains a Random Forest to predict content rating from genre + duration + country.
    Returns dict with model, accuracy, report, feature importances.
    """
    features, labels, _ = get_ml_encoded_features(df)
    
    # Filter to ratings with enough samples (at least 20)
    rating_counts = labels.value_counts()
    valid_ratings = rating_counts[rating_counts >= 20].index.tolist()
    mask = labels.isin(valid_ratings)
    features = features[mask]
    labels = labels[mask]
    
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, random_state=42, stratify=labels
    )
    
    model = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, y_pred, zero_division=0)
    
    # Feature importances
    importances = pd.Series(
        model.feature_importances_, index=features.columns
    ).sort_values(ascending=False).head(15)
    
    return {
        "model": model,
        "accuracy": acc,
        "report": report,
        "report_text": report_text,
        "feature_importances": importances,
        "classes": valid_ratings,
        "feature_columns": features.columns.tolist()
    }


def predict_rating(model_result, type_val, duration, country, genres):
    """
    Predict rating for a hypothetical new title.
    
    Args:
        model_result: output of train_rating_predictor()
        type_val: 'Movie' or 'TV Show'
        duration: int (minutes for movie, seasons for TV)
        country: str
        genres: list of genre strings
    Returns:
        dict with predicted_rating, probabilities
    """
    model = model_result["model"]
    cols = model_result["feature_columns"]
    
    row = pd.DataFrame([{c: 0 for c in cols}])
    row['type_encoded'] = 1 if type_val == 'Movie' else 0
    row['duration_numeric'] = duration
    row['release_year'] = 2023
    
    for g in genres:
        col = f'genre_{g}'
        if col in cols:
            row[col] = 1
    
    country_col = f'country_{country}'
    if country_col in cols:
        row[country_col] = 1
    
    pred = model.predict(row[cols])[0]
    proba = model.predict_proba(row[cols])[0]
    classes = model.classes_
    
    return {
        "predicted_rating": pred,
        "probabilities": dict(zip(classes, [round(p, 3) for p in proba]))
    }


# ─── Content Persona Clustering ──────────────────────────────────────────────

def discover_content_personas(df, n_clusters=5):
    """
    Uses K-Means on encoded features to discover content archetypes.
    Returns cluster labels, descriptions, and PCA-reduced coordinates for plotting.
    """
    features, labels, df_enhanced = get_ml_encoded_features(df)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)
    
    # K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    sil_score = silhouette_score(X_scaled, cluster_labels)
    
    # PCA for visualization (reduce to 2D)
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(X_scaled)
    
    # Build persona descriptions
    df_enhanced = df_enhanced.copy()
    df_enhanced['cluster'] = cluster_labels
    
    personas = []
    for cid in range(n_clusters):
        cluster_df = df_enhanced[df_enhanced['cluster'] == cid]
        
        top_type = cluster_df['type'].mode().iloc[0] if len(cluster_df) > 0 else 'Unknown'
        avg_duration = cluster_df['duration_numeric'].mean()
        top_country = cluster_df['country_clean'].mode().iloc[0] if len(cluster_df) > 0 else 'Unknown'
        
        # Top genres in this cluster
        all_genres_in_cluster = []
        for gl in cluster_df['genre_list']:
            all_genres_in_cluster.extend(gl)
        if all_genres_in_cluster:
            genre_counts = pd.Series(all_genres_in_cluster).value_counts()
            top_genres = genre_counts.head(3).index.tolist()
        else:
            top_genres = ['Unknown']
        
        top_rating = cluster_df['rating'].mode().iloc[0] if len(cluster_df) > 0 else 'Unknown'
        
        # Build descriptive name
        duration_desc = f"{int(avg_duration)}min" if top_type == 'Movie' else f"{int(avg_duration)}-season"
        name = f"{top_country} {', '.join(top_genres[:2])} ({duration_desc} {top_type}s)"
        
        personas.append({
            "cluster_id": cid,
            "name": name,
            "size": len(cluster_df),
            "top_type": top_type,
            "avg_duration": round(avg_duration, 1),
            "top_country": top_country,
            "top_genres": top_genres,
            "top_rating": top_rating
        })
    
    return {
        "personas": personas,
        "cluster_labels": cluster_labels,
        "coordinates_2d": coords_2d,
        "silhouette_score": round(sil_score, 3),
        "n_clusters": n_clusters,
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "titles": df_enhanced['title'].tolist(),
        "types": df_enhanced['type'].tolist()
    }


# ─── Anomaly Detection ───────────────────────────────────────────────────────

def detect_anomalies(df):
    """
    Flags years/genres where Netflix's output sharply broke from trend.
    Uses IQR on yearly counts and z-score on year-over-year changes.
    Returns list of anomaly events.
    """
    df = prepare_features(df)
    df = df.dropna(subset=['year_added'])
    
    anomalies = []
    
    # --- 1. Overall yearly anomalies ---
    yearly = df.groupby('year_added').size()
    yearly = yearly.sort_index()
    
    if len(yearly) >= 4:
        q1 = yearly.quantile(0.25)
        q3 = yearly.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        
        for year, count in yearly.items():
            if count < lower:
                anomalies.append({
                    "type": "low_output",
                    "year": int(year),
                    "genre": "All Content",
                    "value": int(count),
                    "expected_range": f"{int(lower)}-{int(upper)}",
                    "severity": "high" if count < (q1 - 3 * iqr) else "medium",
                    "description": f"Content output dropped to {int(count)} titles in {int(year)}, below expected range ({int(lower)}-{int(upper)})"
                })
            elif count > upper:
                anomalies.append({
                    "type": "high_output",
                    "year": int(year),
                    "genre": "All Content",
                    "value": int(count),
                    "expected_range": f"{int(lower)}-{int(upper)}",
                    "severity": "high" if count > (q3 + 3 * iqr) else "medium",
                    "description": f"Content output surged to {int(count)} titles in {int(year)}, above expected range ({int(lower)}-{int(upper)})"
                })
    
    # --- 2. Year-over-year % change anomalies ---
    if len(yearly) >= 3:
        yoy_change = yearly.pct_change().dropna()
        mean_change = yoy_change.mean()
        std_change = yoy_change.std()
        
        if std_change > 0:
            for year, change in yoy_change.items():
                z_score = (change - mean_change) / std_change
                if abs(z_score) > 2:
                    direction = "spike" if change > 0 else "drop"
                    anomalies.append({
                        "type": f"yoy_{direction}",
                        "year": int(year),
                        "genre": "All Content",
                        "value": round(change * 100, 1),
                        "z_score": round(z_score, 2),
                        "severity": "high" if abs(z_score) > 3 else "medium",
                        "description": f"Year-over-year {direction} of {abs(round(change * 100, 1))}% in {int(year)} (z-score: {round(z_score, 2)})"
                    })
    
    # --- 3. Genre-specific anomalies ---
    all_genres = set()
    for gl in df['genre_list']:
        all_genres.update(gl)
    
    for genre in all_genres:
        genre_mask = df['genre_list'].apply(lambda x: genre in x)
        genre_yearly = df[genre_mask].groupby('year_added').size()
        
        if len(genre_yearly) >= 4:
            q1 = genre_yearly.quantile(0.25)
            q3 = genre_yearly.quantile(0.75)
            iqr = q3 - q1
            
            if iqr > 0:
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                
                for year, count in genre_yearly.items():
                    if count < lower or count > upper:
                        direction = "surge" if count > upper else "dip"
                        anomalies.append({
                            "type": f"genre_{direction}",
                            "year": int(year),
                            "genre": genre,
                            "value": int(count),
                            "expected_range": f"{int(lower)}-{int(upper)}",
                            "severity": "medium",
                            "description": f"{genre}: {direction} to {int(count)} titles in {int(year)} (expected {int(lower)}-{int(upper)})"
                        })
    
    # Sort by year descending, severity
    severity_order = {"high": 0, "medium": 1}
    anomalies.sort(key=lambda x: (severity_order.get(x['severity'], 2), -x['year']))
    
    return {
        "anomalies": anomalies,
        "total_found": len(anomalies),
        "yearly_counts": yearly.to_dict() if len(yearly) > 0 else {}
    }


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    
    print("=" * 60)
    print("RATING PREDICTOR")
    print("=" * 60)
    result = train_rating_predictor(df)
    print(f"Accuracy: {result['accuracy']:.2%}")
    print(f"Top features:\n{result['feature_importances'].head(10)}")
    
    print("\n" + "=" * 60)
    print("CONTENT PERSONAS")
    print("=" * 60)
    personas = discover_content_personas(df)
    print(f"Silhouette Score: {personas['silhouette_score']}")
    for p in personas['personas']:
        print(f"  Cluster {p['cluster_id']}: {p['name']} ({p['size']} titles)")
    
    print("\n" + "=" * 60)
    print("ANOMALY DETECTION")
    print("=" * 60)
    anomalies = detect_anomalies(df)
    print(f"Total anomalies found: {anomalies['total_found']}")
    for a in anomalies['anomalies'][:5]:
        print(f"  [{a['severity'].upper()}] {a['description']}")
