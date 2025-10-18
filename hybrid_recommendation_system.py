import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

# Load the dataset
df = pd.read_csv('Netflix Dataset.csv')

# For hybrid system, we need to combine content-based and matrix factorization approaches
# Since we don't have user ratings, we'll adapt this to work with our genre-based matrix factorization
# and content-based similarity

# First, create the genre-show matrix for matrix factorization part
genres = df['Type'].str.split(', ').explode().unique()
shows = df['Title'].unique()

genre_to_id = {genre: i for i, genre in enumerate(genres)}
show_to_id = {show: i for i, show in enumerate(shows)}

user_item_data = []
user_ids = []
item_ids = []

for _, row in df.iterrows():
    show = row['Title']
    show_genres = str(row['Type']).split(', ')

    for genre in show_genres:
        if genre in genre_to_id:
            user_ids.append(genre_to_id[genre])
            item_ids.append(show_to_id[show])
            user_item_data.append(1)

user_item = csr_matrix((user_item_data, (user_ids, item_ids)),
                      shape=(len(genres), len(shows)))

shows_array = np.array(list(show_to_id.keys()))

# Choose target show
target_show = "Stranger Things"
if target_show not in show_to_id:
    print(f"Target show '{target_show}' not found.")
    exit()

show_index = show_to_id[target_show]

# Content-based similarity (using TF-IDF on descriptions)
from sklearn.feature_extraction.text import TfidfVectorizer

df_content = df[['Title', 'Description', 'Type']].dropna()
df_content['combined'] = df_content['Description'] + ' ' + df_content['Type']

tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=1, max_df=0.8)
tfidf_matrix = tfidf.fit_transform(df_content['combined'])

content_similarity = cosine_similarity(tfidf_matrix)

# Get content similarity for target show
content_titles = df_content['Title'].tolist()
if target_show in content_titles:
    content_index = content_titles.index(target_show)
    similarity_content = content_similarity[content_index].copy()
    similarity_content[content_index] = -1
else:
    print(f"Target show '{target_show}' not found in content data.")
    similarity_content = np.zeros(len(shows))

# Matrix factorization similarity
n_components = min(40, len(genres) - 1)
svd = TruncatedSVD(n_components=n_components, random_state=42)

item_factors = svd.fit_transform(user_item.T)
item_factors = normalize(item_factors)

target_vector = item_factors[show_index]
similarity_svd = item_factors @ target_vector
similarity_svd[show_index] = -1

# Align the similarity arrays (they might have different lengths due to different preprocessing)
# Create aligned similarity arrays
aligned_content = np.zeros(len(shows))
aligned_svd = np.zeros(len(shows))

# Map content similarity to show indices
for i, title in enumerate(shows_array):
    if title in content_titles:
        content_idx = content_titles.index(title)
        aligned_content[i] = similarity_content[content_idx]
    else:
        aligned_content[i] = 0

aligned_svd = similarity_svd.copy()

# Hybrid similarity: average of content-based and SVD similarities
similarity_hybrid = (aligned_content + aligned_svd) / 2

# Exclude self and related shows
similarity_hybrid[show_index] = -1
if "Beyond Stranger Things" in shows_array:
    beyond_idx = np.where(shows_array == "Beyond Stranger Things")[0][0]
    similarity_hybrid[beyond_idx] = -1

# Get top 10 recommendations
top_indices = similarity_hybrid.argsort()[-10:][::-1]
top_shows = shows_array[top_indices]

print(f"Similar shows to '{target_show}' (hybrid system):")
for i, show in enumerate(top_shows):
    sim_score = similarity_hybrid[top_indices[i]]
    print(f"{i+1}. {show} (similarity {sim_score:.3f})")