import numpy as np
import pandas as pd
import pickle
import difflib
import os
import sys

class MovieRecommender:
    """Movie recommendation system"""
    
    def __init__(self, model_dir='models'):
        """
        Initialize movie recommender
        
        Parameters:
        model_dir (str): Directory containing saved model files
        """
        self.model_dir = model_dir
        self.movies_data = None
        self.similarity_matrix = None
        self.vectorizer = None
        self.metadata = None
        
    def load_model(self):
        """Load trained model components"""
        try:
            # Load similarity matrix
            similarity_path = os.path.join(self.model_dir, 'similarity_matrix.pkl')
            with open(similarity_path, 'rb') as f:
                self.similarity_matrix = pickle.load(f)
            print(f"✓ Loaded similarity matrix: {self.similarity_matrix.shape}")
            
            # Load vectorizer
            vectorizer_path = os.path.join(self.model_dir, 'tfidf_vectorizer.pkl')
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            print(f"✓ Loaded TF-IDF vectorizer")
            
            # Load movie data
            movies_path = os.path.join(self.model_dir, 'movies_data.pkl')
            with open(movies_path, 'rb') as f:
                self.movies_data = pickle.load(f)
            print(f"✓ Loaded {len(self.movies_data)} movies")
            
            # Load metadata
            metadata_path = os.path.join(self.model_dir, 'model_metadata.pkl')
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"✓ Loaded model metadata")
            
            return True
            
        except FileNotFoundError as e:
            print(f"✗ Error loading model: {e}")
            print("\nPlease run 'python train_movie_model.py' first to train the model.")
            return False
    
    def find_movie_index(self, movie_name):
        """
        Find movie index by name with fuzzy matching
        
        Parameters:
        movie_name (str): Name of the movie
        
        Returns:
        tuple: (index, exact_match, matched_title)
        """
        list_of_all_titles = self.movies_data['title'].tolist()
        
        # Try exact match first
        if movie_name in list_of_all_titles:
            index = self.movies_data[self.movies_data.title == movie_name]['index'].values[0]
            return index, True, movie_name
        
        # Try fuzzy matching
        find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles, n=1)
        
        if find_close_match:
            close_match = find_close_match[0]
            index = self.movies_data[self.movies_data.title == close_match]['index'].values[0]
            return index, False, close_match
        
        return None, False, None
    
    def get_movie_details(self, index):
        """
        Get details for a specific movie
        
        Parameters:
        index (int): Movie index
        
        Returns:
        dict: Movie details
        """
        movie_row = self.movies_data[self.movies_data.index == index].iloc[0]
        
        details = {
            'title': movie_row['title'],
            'genres': movie_row['genres'] if 'genres' in movie_row else 'N/A',
            'director': movie_row['director'] if 'director' in movie_row else 'N/A',
            'cast': movie_row['cast'] if 'cast' in movie_row else 'N/A',
            'tagline': movie_row['tagline'] if 'tagline' in movie_row else 'N/A'
        }
        
        return details
    
    def recommend(self, movie_name, n_recommendations=10):
        """
        Get movie recommendations
        
        Parameters:
        movie_name (str): Name of the movie
        n_recommendations (int): Number of recommendations to return
        
        Returns:
        tuple: (recommendations, input_movie_details, matched_title)
        """
        # Find the movie
        movie_index, exact_match, matched_title = self.find_movie_index(movie_name)
        
        if movie_index is None:
            return None, None, None
        
        # Get input movie details
        input_movie_details = self.get_movie_details(movie_index)
        
        # Get similarity scores
        similarity_scores = list(enumerate(self.similarity_matrix[movie_index]))
        
        # Sort by similarity score
        sorted_similar_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Get recommendations (skip the first one as it's the input movie itself)
        recommendations = []
        for i, (index, score) in enumerate(sorted_similar_movies[1:n_recommendations + 1], 1):
            movie_details = self.get_movie_details(index)
            movie_details['similarity_score'] = score
            movie_details['rank'] = i
            recommendations.append(movie_details)
        
        return recommendations, input_movie_details, matched_title
    
    def search_movies(self, query, n_results=20):
        """
        Search movies by title
        
        Parameters:
        query (str): Search query
        n_results (int): Maximum number of results
        
        Returns:
        list: Matching movies
        """
        list_of_all_titles = self.movies_data['title'].tolist()
        
        # Find close matches
        matches = difflib.get_close_matches(query, list_of_all_titles, n=n_results, cutoff=0.1)
        
        results = []
        for match in matches:
            index = self.movies_data[self.movies_data.title == match]['index'].values[0]
            movie_details = self.get_movie_details(index)
            results.append(movie_details)
        
        return results

def display_movie_details(movie):
    """Display movie details in formatted way"""
    print(f"\n{'='*60}")
    print(f"Title: {movie['title']}")
    if 'similarity_score' in movie:
        print(f"Similarity Score: {movie['similarity_score']:.4f}")
    if movie.get('genres') and movie['genres'] != 'N/A':
        print(f"Genres: {movie['genres'][:100]}...")
    if movie.get('director') and movie['director'] != 'N/A':
        print(f"Director: {movie['director'][:100]}...")
    if movie.get('tagline') and movie['tagline'] != 'N/A':
        print(f"Tagline: {movie['tagline']}")
    print('-'*60)

def main():
    """Main command-line interface"""
    print("="*70)
    print("Movie Recommendation System - Command Line Interface")
    print("="*70)
    
    # Initialize recommender
    recommender = MovieRecommender()
    
    # Load model
    if not recommender.load_model():
        sys.exit(1)
    
    print(f"\nLoaded {len(recommender.movies_data)} movies")
    print("Type 'exit' to quit, 'search' to search movies, or enter a movie name")
    print("-"*70)
    
    while True:
        # Get user input
        user_input = input("\nEnter a movie name: ").strip()
        
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break
        
        elif user_input.lower() == 'search':
            search_query = input("Enter search query: ").strip()
            if search_query.lower() == 'exit':
                continue
            
            print(f"\nSearching for: '{search_query}'")
            results = recommender.search_movies(search_query, n_results=10)
            
            if results:
                print(f"\nFound {len(results)} movies:")
                for i, movie in enumerate(results, 1):
                    print(f"{i:2}. {movie['title']}")
            else:
                print("No movies found.")
            continue
        
        elif not user_input:
            continue
        
        # Get recommendations
        print(f"\nGetting recommendations for: '{user_input}'")
        recommendations, input_movie_details, matched_title = recommender.recommend(user_input, n_recommendations=10)
        
        if recommendations is None:
            print(f"✗ Movie '{user_input}' not found in database.")
            print("  Try using the exact title or use 'search' command to find movies.")
            continue
        
        # Display input movie
        if matched_title != user_input:
            print(f"✓ Found close match: '{matched_title}'")
        
        print(f"\n{'='*70}")
        print(f"INPUT MOVIE:")
        display_movie_details(input_movie_details)
        
        # Display recommendations
        print(f"\nTOP 10 RECOMMENDATIONS:")
        for i, movie in enumerate(recommendations, 1):
            print(f"\n{i:2}. {movie['title']}")
            print(f"   Similarity: {movie['similarity_score']:.4f}")
            if movie.get('genres') and movie['genres'] != 'N/A':
                genres_display = movie['genres'][:80] + ('...' if len(movie['genres']) > 80 else '')
                print(f"   Genres: {genres_display}")
        
        print(f"\n{'='*70}")

def batch_recommendation_mode():
    """Batch recommendation mode"""
    print("\n" + "="*70)
    print("Batch Recommendation Mode")
    print("="*70)
    
    recommender = MovieRecommender()
    
    if not recommender.load_model():
        return
    
    print("\nEnter multiple movie names (one per line)")
    print("Enter 'done' when finished")
    
    movies = []
    while True:
        movie_name = input("\nMovie name (or 'done'): ").strip()
        
        if movie_name.lower() == 'done':
            break
        
        if movie_name:
            movies.append(movie_name)
    
    if not movies:
        print("No movies provided.")
        return
    
    print(f"\nProcessing {len(movies)} movies...")
    print("-"*70)
    
    all_recommendations = {}
    
    for movie_name in movies:
        recommendations, _, matched_title = recommender.recommend(movie_name, n_recommendations=5)
        
        if recommendations:
            all_recommendations[movie_name] = {
                'matched_title': matched_title,
                'recommendations': [rec['title'] for rec in recommendations]
            }
    
    # Display results
    for movie_name, data in all_recommendations.items():
        print(f"\n{movie_name}:")
        if data['matched_title'] != movie_name:
            print(f"  Matched as: {data['matched_title']}")
        print("  Top recommendations:")
        for i, rec in enumerate(data['recommendations'], 1):
            print(f"    {i}. {rec}")

if __name__ == "__main__":
    print("Select mode:")
    print("1. Interactive mode")
    print("2. Batch recommendation mode")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == '2':
        batch_recommendation_mode()
    else:
        main()