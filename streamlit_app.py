import streamlit as st
import pandas as pd
import numpy as np
import pickle
import difflib
import os
from typing import List, Dict, Optional
import base64

# Set page configuration
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
def load_css():
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #374151;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .movie-card {
        background-color: #F3F4F6;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 4px solid #3B82F6;
    }
    .similarity-badge {
        background-color: #10B981;
        color: white;
        padding: 0.25rem 0.5rem;
        border-radius: 5px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .input-movie {
        background-color: #E0F2FE;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        border: 2px solid #0EA5E9;
    }
    .stButton>button {
        background-color: #3B82F6;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 0.5rem 2rem;
    }
    .stButton>button:hover {
        background-color: #2563EB;
    }
    .feature-column {
        background-color: #FEF3C7;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

class MovieRecommenderStreamlit:
    """Movie recommender for Streamlit app"""
    
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.movies_data = None
        self.similarity_matrix = None
        self.vectorizer = None
        self.metadata = None
        
    def load_model(self):
        """Load trained model components"""
        try:
            # Load similarity matrix
            with open(os.path.join(self.model_dir, 'similarity_matrix.pkl'), 'rb') as f:
                self.similarity_matrix = pickle.load(f)
            
            # Load movie data
            with open(os.path.join(self.model_dir, 'movies_data.pkl'), 'rb') as f:
                self.movies_data = pickle.load(f)
            
            return True
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            st.info("Please run 'python train_movie_model.py' first to train the model.")
            return False
    
    def get_all_movie_titles(self):
        """Get list of all movie titles for autocomplete"""
        return self.movies_data['title'].tolist()
    
    def find_movie_index(self, movie_name: str):
        """Find movie index with fuzzy matching"""
        list_of_all_titles = self.movies_data['title'].tolist()
        
        # Try exact match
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
    
    def get_movie_details(self, index: int):
        """Get detailed information about a movie"""
        movie_row = self.movies_data[self.movies_data.index == index].iloc[0]
        
        details = {
            'title': movie_row['title'],
            'genres': movie_row.get('genres', 'N/A'),
            'keywords': movie_row.get('keywords', 'N/A'),
            'tagline': movie_row.get('tagline', 'N/A'),
            'cast': movie_row.get('cast', 'N/A'),
            'director': movie_row.get('director', 'N/A')
        }
        
        # Truncate long text
        for key in ['genres', 'keywords', 'cast']:
            if details[key] != 'N/A' and len(details[key]) > 200:
                details[key] = details[key][:200] + '...'
        
        return details
    
    def recommend(self, movie_name: str, n_recommendations: int = 20):
        """Get movie recommendations"""
        movie_index, exact_match, matched_title = self.find_movie_index(movie_name)
        
        if movie_index is None:
            return None, None, None
        
        # Get input movie details
        input_movie_details = self.get_movie_details(movie_index)
        
        # Get similarity scores
        similarity_scores = list(enumerate(self.similarity_matrix[movie_index]))
        
        # Sort by similarity score
        sorted_similar_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Get recommendations
        recommendations = []
        for i, (index, score) in enumerate(sorted_similar_movies[1:n_recommendations + 1], 1):
            movie_details = self.get_movie_details(index)
            movie_details['similarity_score'] = score
            movie_details['rank'] = i
            recommendations.append(movie_details)
        
        return recommendations, input_movie_details, matched_title

def main():
    """Main Streamlit application"""
    load_css()
    
    # Header
    st.markdown('<h1 class="main-header">🎬 Movie Recommendation System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎯 About")
        st.markdown("""
        This system recommends movies based on content similarity.
        
        **How it works:**
        1. Analyzes movie features (genres, cast, director, etc.)
        2. Uses machine learning to find similar movies
        3. Recommends based on content similarity
        
        **Features analyzed:**
        - Genres
        - Keywords
        - Tagline
        - Cast
        - Director
        """)
        
        st.markdown("---")
        
        st.markdown("### ⚙️ Settings")
        n_recommendations = st.slider(
            "Number of recommendations",
            min_value=5,
            max_value=30,
            value=15,
            help="How many movie recommendations to show"
        )
        
        st.markdown("---")
        
        st.markdown("### ℹ️ Info")
        st.markdown("""
        **Dataset:** TMDB 5000 Movie Dataset  
        **Algorithm:** Content-based filtering  
        **Similarity:** Cosine similarity on TF-IDF features
        """)
    
    # Initialize recommender
    recommender = MovieRecommenderStreamlit()
    
    # Load model
    with st.spinner("Loading movie database..."):
        if not recommender.load_model():
            st.stop()
    
    # Get all movie titles for autocomplete
    all_titles = recommender.get_all_movie_titles()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">🔍 Find Movie Recommendations</h2>', unsafe_allow_html=True)
        
        # Movie search input with autocomplete
        movie_input = st.selectbox(
            "Enter your favorite movie:",
            options=[""] + all_titles,
            format_func=lambda x: "Type or select a movie..." if x == "" else x,
            help="Start typing to see suggestions"
        )
    
    with col2:
        st.markdown('<h2 class="sub-header">🎲 Quick Picks</h2>', unsafe_allow_html=True)
        
        # Popular movies for quick selection
        popular_movies = [
            "The Dark Knight",
            "Inception",
            "The Godfather",
            "Pulp Fiction",
            "Forrest Gump",
            "The Matrix",
            "Avatar",
            "Titanic",
            "Star Wars",
            "The Shawshank Redemption"
        ]
        
        selected_quick = st.selectbox(
            "Try these popular movies:",
            [""] + popular_movies
        )
    
    # Determine which movie to use
    movie_to_recommend = ""
    if movie_input:
        movie_to_recommend = movie_input
    elif selected_quick:
        movie_to_recommend = selected_quick
    
    # Get recommendations when a movie is selected
    if movie_to_recommend:
        with st.spinner(f"Finding movies similar to '{movie_to_recommend}'..."):
            recommendations, input_movie_details, matched_title = recommender.recommend(
                movie_to_recommend, 
                n_recommendations=n_recommendations
            )
        
        if recommendations:
            # Display input movie
            st.markdown('<div class="input-movie">', unsafe_allow_html=True)
            st.markdown(f"### 🎥 Your Movie: **{matched_title}**")
            
            if matched_title != movie_to_recommend:
                st.info(f"*Note: Matched '{movie_to_recommend}' to '{matched_title}'*")
            
            # Show input movie details in expander
            with st.expander("Show movie details"):
                col1, col2 = st.columns(2)
                with col1:
                    if input_movie_details.get('genres') != 'N/A':
                        st.markdown("**🎭 Genres:**")
                        st.write(input_movie_details['genres'])
                    
                    if input_movie_details.get('director') != 'N/A':
                        st.markdown("**🎬 Director:**")
                        st.write(input_movie_details['director'])
                
                with col2:
                    if input_movie_details.get('cast') != 'N/A':
                        st.markdown("**🌟 Cast:**")
                        st.write(input_movie_details['cast'])
                    
                    if input_movie_details.get('tagline') != 'N/A':
                        st.markdown("**💬 Tagline:**")
                        st.write(input_movie_details['tagline'])
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Display recommendations
            st.markdown(f'<h2 class="sub-header">🎯 Top {len(recommendations)} Recommendations</h2>', unsafe_allow_html=True)
            
            # Display as grid
            cols = st.columns(3)
            for idx, movie in enumerate(recommendations):
                with cols[idx % 3]:
                    with st.container():
                        st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                        
                        # Movie title with similarity badge
                        col_title, col_score = st.columns([3, 1])
                        with col_title:
                            st.markdown(f"**{movie['rank']}. {movie['title']}**")
                        with col_score:
                            st.markdown(f'<span class="similarity-badge">{movie["similarity_score"]:.3f}</span>', 
                                       unsafe_allow_html=True)
                        
                        # Movie details in expander
                        with st.expander("Details"):
                            if movie.get('genres') != 'N/A':
                                st.markdown("**Genres:**")
                                st.write(movie['genres'])
                            
                            if movie.get('director') != 'N/A':
                                st.markdown("**Director:**")
                                st.write(movie['director'])
                            
                            if movie.get('cast') != 'N/A':
                                st.markdown("**Cast:**")
                                st.write(movie['cast'])
                        
                        st.markdown('</div>', unsafe_allow_html=True)
            
            # Download recommendations as CSV
            st.markdown("---")
            st.markdown("### 📊 Export Recommendations")
            
            # Create downloadable DataFrame
            df_recommendations = pd.DataFrame([
                {
                    'Rank': rec['rank'],
                    'Title': rec['title'],
                    'Similarity Score': rec['similarity_score'],
                    'Genres': rec.get('genres', ''),
                    'Director': rec.get('director', '')
                }
                for rec in recommendations
            ])
            
            csv = df_recommendations.to_csv(index=False)
            b64 = base64.b64encode(csv.encode()).decode()
            href = f'<a href="data:file/csv;base64,{b64}" download="movie_recommendations.csv">📥 Download as CSV</a>'
            st.markdown(href, unsafe_allow_html=True)
            
        else:
            st.error(f"Could not find recommendations for '{movie_to_recommend}'.")
            st.info("Try searching for a different movie or check the spelling.")
    
    else:
        # Show welcome message when no movie is selected
        st.markdown("""
        <div style='text-align: center; padding: 4rem; background-color: #F0F9FF; border-radius: 10px;'>
            <h3 style='color: #0369A1;'>🎬 Welcome to Movie Recommender!</h3>
            <p style='font-size: 1.1rem; color: #475569;'>
                Enter a movie you like above to get personalized recommendations.<br>
                Or try one of our quick picks from the sidebar!
            </p>
            <div style='margin-top: 2rem;'>
                <p><strong>💡 Tips:</strong></p>
                <ul style='text-align: left; display: inline-block;'>
                    <li>Type the full movie name for best results</li>
                    <li>Use the search feature if you're unsure</li>
                    <li>Adjust the number of recommendations in the sidebar</li>
                    <li>Try different movies to see how recommendations change</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Show some statistics
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Movies", len(all_titles))
        
        with col2:
            st.metric("Popular Genre", "Drama", help="Most common genre in dataset")
        
        with col3:
            st.metric("Recommendation Method", "Content-Based", help="Uses movie features for recommendations")

if __name__ == "__main__":
    main()