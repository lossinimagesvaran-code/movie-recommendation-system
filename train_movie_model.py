import numpy as np
import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MovieModelTrainer:
    """Train and save movie recommendation model"""
    
    def __init__(self, data_path='data/movies.csv'):
        """
        Initialize the movie model trainer
        
        Parameters:
        data_path (str): Path to movies CSV file
        """
        self.data_path = data_path
        self.movies_data = None
        self.selected_features = ['genres', 'keywords', 'tagline', 'cast', 'director']
        self.vectorizer = None
        self.feature_vectors = None
        self.similarity_matrix = None
        
    def load_data(self):
        """Load movie data from CSV file"""
        try:
            self.movies_data = pd.read_csv(self.data_path)
            print(f"✓ Dataset loaded successfully: {self.movies_data.shape[0]} movies")
            return True
        except FileNotFoundError:
            print(f"✗ Error: File not found at {self.data_path}")
            print("\nPlease download the movies.csv dataset from:")
            print("https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
            print("\nAnd place it in the 'data' folder")
            return False
    
    def explore_data(self):
        """Explore and display dataset information"""
        print("\n" + "="*70)
        print("Dataset Exploration")
        print("="*70)
        
        print(f"\nDataset shape: {self.movies_data.shape}")
        print(f"Number of movies: {len(self.movies_data)}")
        
        print("\nFirst 5 movies:")
        print(self.movies_data[['title', 'genres', 'release_date']].head())
        
        print("\nDataset columns:")
        print(self.movies_data.columns.tolist())
        
        print(f"\nSelected features for recommendation: {self.selected_features}")
        
        # Check for required columns
        missing_cols = [col for col in self.selected_features if col not in self.movies_data.columns]
        if missing_cols:
            print(f"\n⚠️  Missing required columns: {missing_cols}")
            return False
        
        return True
    
    def preprocess_data(self):
        """Preprocess the movie data"""
        print("\n" + "="*70)
        print("Data Preprocessing")
        print("="*70)
        
        # Fill NaN values with empty string
        for feature in self.selected_features:
            if feature in self.movies_data.columns:
                self.movies_data[feature] = self.movies_data[feature].fillna('')
                null_count = self.movies_data[feature].isnull().sum()
                print(f"  {feature}: {null_count} null values filled")
            else:
                print(f"  ⚠️  {feature}: Column not found in dataset")
        
        # Ensure there's an index column
        if 'index' not in self.movies_data.columns:
            self.movies_data['index'] = self.movies_data.reset_index().index
            print("  Created 'index' column")
        
        # Combine selected features
        print("\nCombining features...")
        combined_features = ''
        for feature in self.selected_features:
            if feature in self.movies_data.columns:
                combined_features += self.movies_data[feature] + ' '
        
        self.movies_data['combined_features'] = combined_features.str.strip()
        
        print(f"  Combined features length: {len(combined_features)} characters")
        print("\nSample combined features (first movie):")
        print(self.movies_data['combined_features'].iloc[0][:200] + "...")
        
        return True
    
    def extract_features(self):
        """Extract features using TF-IDF vectorizer"""
        print("\n" + "="*70)
        print("Feature Extraction (TF-IDF)")
        print("="*70)
        
        # Initialize TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        print("Fitting TF-IDF vectorizer...")
        self.feature_vectors = self.vectorizer.fit_transform(self.movies_data['combined_features'])
        
        print(f"  Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        print(f"  Feature vectors shape: {self.feature_vectors.shape}")
        
        # Show sample features
        feature_names = self.vectorizer.get_feature_names_out()
        print(f"\nSample feature names (first 20):")
        print(feature_names[:20])
        
        return True
    
    def compute_similarity(self):
        """Compute cosine similarity matrix"""
        print("\n" + "="*70)
        print("Computing Cosine Similarity")
        print("="*70)
        
        print("Calculating similarity matrix...")
        self.similarity_matrix = cosine_similarity(self.feature_vectors)
        
        print(f"  Similarity matrix shape: {self.similarity_matrix.shape}")
        print(f"  Memory usage: {self.similarity_matrix.nbytes / (1024**2):.2f} MB")
        
        # Sample similarity scores
        print("\nSample similarity scores for first movie:")
        sample_scores = self.similarity_matrix[0][:10]
        for i, score in enumerate(sample_scores):
            movie_title = self.movies_data.iloc[i]['title']
            print(f"  {movie_title[:30]:30} : {score:.4f}")
        
        return True
    
    def save_model(self, output_dir='models'):
        """Save trained model and data"""
        print("\n" + "="*70)
        print("Saving Model")
        print("="*70)
        
        # Create models directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created '{output_dir}' directory")
        
        # Save similarity matrix
        similarity_path = os.path.join(output_dir, 'similarity_matrix.pkl')
        with open(similarity_path, 'wb') as f:
            pickle.dump(self.similarity_matrix, f)
        print(f"✓ Similarity matrix saved: {similarity_path}")
        
        # Save vectorizer
        vectorizer_path = os.path.join(output_dir, 'tfidf_vectorizer.pkl')
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print(f"✓ TF-IDF vectorizer saved: {vectorizer_path}")
        
        # Save movie data (minimal version)
        movie_data_save = self.movies_data[['index', 'title', 'genres', 'keywords', 
                                           'tagline', 'cast', 'director']].copy()
        movies_path = os.path.join(output_dir, 'movies_data.pkl')
        with open(movies_path, 'wb') as f:
            pickle.dump(movie_data_save, f)
        print(f"✓ Movie data saved: {movies_path}")
        
        # Save metadata
        metadata = {
            'selected_features': self.selected_features,
            'num_movies': len(self.movies_data),
            'feature_shape': self.feature_vectors.shape
        }
        metadata_path = os.path.join(output_dir, 'model_metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        print(f"✓ Model metadata saved: {metadata_path}")
        
        return True
    
    def test_recommendations(self):
        """Test the recommendation system with sample movies"""
        print("\n" + "="*70)
        print("Testing Recommendations")
        print("="*70)
        
        test_movies = ['The Dark Knight', 'Toy Story', 'The Godfather', 'Avatar']
        
        for movie_name in test_movies:
            print(f"\nTesting: '{movie_name}'")
            
            # Find close match
            list_of_all_titles = self.movies_data['title'].tolist()
            import difflib
            find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles, n=1)
            
            if find_close_match:
                close_match = find_close_match[0]
                index_of_movie = self.movies_data[self.movies_data.title == close_match]['index'].values[0]
                
                # Get similarity scores
                similarity_scores = list(enumerate(self.similarity_matrix[index_of_movie]))
                sorted_similar_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
                
                # Display top 3 recommendations
                print(f"  Closest match: '{close_match}'")
                print("  Top 3 recommendations:")
                for i, (index, score) in enumerate(sorted_similar_movies[1:4], 1):
                    title = self.movies_data.iloc[index]['title']
                    print(f"    {i}. {title} (score: {score:.4f})")
            else:
                print(f"  No close match found for '{movie_name}'")
    
    def train(self):
        """Main training pipeline"""
        print("="*70)
        print("Movie Recommendation System - Model Training")
        print("="*70)
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: Explore data
        if not self.explore_data():
            return False
        
        # Step 3: Preprocess data
        if not self.preprocess_data():
            return False
        
        # Step 4: Extract features
        if not self.extract_features():
            return False
        
        # Step 5: Compute similarity
        if not self.compute_similarity():
            return False
        
        # Step 6: Save model
        if not self.save_model():
            return False
        
        # Step 7: Test recommendations
        self.test_recommendations()
        
        print("\n" + "="*70)
        print("Training Completed Successfully!")
        print("="*70)
        print("\nNext steps:")
        print("1. Run 'python movie_recommender.py' for command-line recommendations")
        print("2. Run 'streamlit run streamlit_app.py' for web interface")
        
        return True

def main():
    """Main function"""
    trainer = MovieModelTrainer()
    trainer.train()

if __name__ == "__main__":
    main()