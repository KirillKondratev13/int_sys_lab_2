import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset
df = pd.read_csv('Netflix Dataset.csv')

# Select relevant columns: Title and Description for content-based similarity
df = df[['Title', 'Description']].dropna()

# Create TF-IDF matrix from descriptions
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['Description'])

# Compute cosine similarity between titles based on descriptions
similarity_matrix = cosine_similarity(tfidf_matrix)

# Get list of titles
titles = df['Title'].tolist()

# Choose a target title for recommendation
target_title = "3%"

# Find the index of the target title
if target_title in titles:
    target_index = titles.index(target_title)

    # Get similarity scores for the target title
    similarity = similarity_matrix[target_index]

    # Set self-similarity to -1 to exclude itself
    similarity[target_index] = -1

    # Get top 10 similar titles
    top_indices = similarity.argsort()[-10:][::-1]
    top_titles = [titles[i] for i in top_indices]

    print(f"Similar shows to '{target_title}':")
    for i, t in enumerate(top_titles):
        print(f"{i+1}. {t} (similarity {similarity[top_indices[i]]:.3f})")
else:
    print(f"Target title '{target_title}' not found in the dataset.")