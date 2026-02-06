#!/usr/bin/env python
import sys
import os
import warnings

warnings.filterwarnings('ignore')

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Starting test import...")
sys.stdout.flush()

try:
    print("Importing Flask...")
    sys.stdout.flush()
    from flask import Flask
    print("Flask imported successfully")
    sys.stdout.flush()
    
    print("Importing app modules...")
    sys.stdout.flush()
    from src.data_preprocessing import preprocess_data
    from src.feature_extraction import extract_features
    from src.similarity_model import compute_similarity
    from src.clustering import cluster_movies
    from src.recommender import recommend_movies
    print("All modules imported successfully")
    sys.stdout.flush()
    
    print("Loading data...")
    sys.stdout.flush()
    movies = preprocess_data(
        "data/raw/movies.csv",
        "data/processed/movies_cleaned.csv"
    )
    print(f"Data loaded: {len(movies)} movies")
    sys.stdout.flush()
    
    print("Extracting features...")
    sys.stdout.flush()
    tfidf_matrix = extract_features(
        movies,
        "models/tfidf_vectorizer.pkl"
    )
    print("Features extracted successfully")
    sys.stdout.flush()
    
    print("Computing similarity...")
    sys.stdout.flush()
    similarity_matrix = compute_similarity(
        tfidf_matrix,
        "models/cosine_similarity.npy"
    )
    print("Similarity computed successfully")
    sys.stdout.flush()
    
    print("All initialization successful! You can now run the app.")
    
except Exception as e:
    import traceback
    print(f"ERROR: {type(e).__name__}: {e}")
    sys.stdout.flush()
    traceback.print_exc()
    sys.stdout.flush()
    sys.exit(1)
