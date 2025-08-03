import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# Download necessary NLTK data (only needed once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# 1. Data Preparation (Synthetic Data)
articles = pd.DataFrame({
    'article_id': [1, 2, 3, 4, 5],
    'title': ['Tech breakthrough in AI', 'New cooking recipe', 'Sports: Football match results', 'AI ethics debate', 'Healthy lifestyle tips'],
    'content': [
        'A new artificial intelligence model has achieved state-of-the-art performance on image recognition tasks.',
        'This delicious recipe is easy to make and perfect for a quick weeknight dinner.',
        'The local football team won their match last night in a thrilling game.',
        'The ethical implications of artificial intelligence are becoming increasingly important.',
        'Maintaining a healthy lifestyle is crucial for overall well-being.  Eat healthy and exercise.'
    ],
    'category': ['Technology', 'Food', 'Sports', 'Technology', 'Health']
})

user_history = pd.DataFrame({
    'user_id': [1, 1, 1, 2, 2],
    'article_id': [1, 3, 5, 2, 4],
    'rating': [5, 2, 4, 3, 1] # Example ratings (1-5)
})

user_preferences = {
    1: ['artificial intelligence', 'technology'],
    2: ['cooking', 'food']
}

# 2. Text Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if not w in stop_words and w.isalnum()]
    return ' '.join(tokens)

articles['processed_content'] = articles['content'].apply(preprocess_text)

# 3. Interest Vectorization (TF-IDF)
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(articles['processed_content'])

# 4. User Interest Profile
def create_user_profile(user_id, history_df, articles_df, tfidf_matrix, vectorizer):
    user_articles = history_df[history_df['user_id'] == user_id]['article_id'].tolist()
    if not user_articles:
        # If no history, use explicit preferences
        if user_id in user_preferences:
            preference_text = ' '.join(user_preferences[user_id])
            user_vector = vectorizer.transform([preference_text]).toarray().flatten()
            return user_vector
        else:
            return np.zeros(tfidf_matrix.shape[1]) # Return a zero vector if no history and no preferences

    article_indices = [articles_df[articles_df['article_id'] == article_id].index[0] for article_id in user_articles]
    user_profile = tfidf_matrix[article_indices].mean(axis=0)
    return np.array(user_profile).flatten()

user_profiles = {}
for user_id in user_history['user_id'].unique():
    user_profiles[user_id] = create_user_profile(user_id, user_history, articles, tfidf_matrix, vectorizer)

# 5. Recommendation
def recommend_articles(user_id, user_profiles, articles_df, tfidf_matrix, top_n=3):
    if user_id not in user_profiles:
        print(f"No profile found for user {user_id}")
        return []

    user_vector = user_profiles[user_id]
    similarities = cosine_similarity(user_vector.reshape(1, -1), tfidf_matrix).flatten()
    article_ids = articles_df['article_id'].tolist()
    article_similarity_pairs = list(zip(article_ids, similarities))
    article_similarity_pairs.sort(key=lambda x: x[1], reverse=True)

    recommended_articles = []
    for article_id, similarity in article_similarity_pairs:
        if article_id not in user_history[user_history['user_id'] == user_id]['article_id'].values:
            recommended_articles.append((article_id, similarity))
            if len(recommended_articles) == top_n:
                break

    return recommended_articles

# 6. Example Usage
user_id_to_recommend = 1
recommendations = recommend_articles(user_id_to_recommend, user_profiles, articles, tfidf_matrix)

print(f"Recommended articles for user {user_id_to_recommend}:")
for article_id, similarity in recommendations:
    article_title = articles[articles['article_id'] == article_id]['title'].values[0]
    print(f"- Article ID: {article_id}, Title: {article_title}, Similarity: {similarity:.4f}")

user_id_to_recommend = 2
recommendations = recommend_articles(user_id_to_recommend, user_profiles, articles, tfidf_matrix)

print(f"Recommended articles for user {user_id_to_recommend}:")
for article_id, similarity in recommendations:
    article_title = articles[articles['article_id'] == article_id]['title'].values[0]
    print(f"- Article ID: {article_id}, Title: {article_title}, Similarity: {similarity:.4f}")