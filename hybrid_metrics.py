import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix

# Load the dataset
df = pd.read_csv('Netflix Dataset.csv')

# Hybrid system metrics calculation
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
show_index = show_to_id[target_show]

# Content-based similarity
df_content = df[['Title', 'Description', 'Type']].dropna()
df_content['combined'] = df_content['Description'] + ' ' + df_content['Type']

tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=1, max_df=0.8)
tfidf_matrix = tfidf.fit_transform(df_content['combined'])

content_similarity = cosine_similarity(tfidf_matrix)
content_titles = df_content['Title'].tolist()
content_index = content_titles.index(target_show)
similarity_content = content_similarity[content_index].copy()
similarity_content[content_index] = -1

# Matrix factorization similarity
n_components = min(40, len(genres) - 1)
svd = TruncatedSVD(n_components=n_components, random_state=42)

item_factors = svd.fit_transform(user_item.T)
item_factors = normalize(item_factors)

target_vector = item_factors[show_index]
similarity_svd = item_factors @ target_vector
similarity_svd[show_index] = -1

# Align similarities
aligned_content = np.zeros(len(shows))
for i, title in enumerate(shows_array):
    if title in content_titles:
        content_idx = content_titles.index(title)
        aligned_content[i] = similarity_content[content_idx]

aligned_svd = similarity_svd.copy()

# Hybrid similarity
similarity_hybrid = (aligned_content + aligned_svd) / 2
similarity_hybrid[show_index] = -1

if "Beyond Stranger Things" in shows_array:
    beyond_idx = np.where(shows_array == "Beyond Stranger Things")[0][0]
    similarity_hybrid[beyond_idx] = -1

# Ground truth for hybrid system
ground_truth = ["The OA", "Chilling Adventures of Sabrina", "American Horror Story", "Hannibal", "Hemlock Grove"]

# Get top 10
top_indices = similarity_hybrid.argsort()[-10:][::-1]
top_shows = shows_array[top_indices]

print(f"Similar shows to '{target_show}' (hybrid system):")
for i, show in enumerate(top_shows):
    sim_score = similarity_hybrid[top_indices[i]]
    print(f"{i+1}. {show} (similarity {sim_score:.3f})")

# Calculate metrics
hit_rate = 1 if any(gt in top_shows for gt in ground_truth) else 0

mrr = 0
for i, show in enumerate(top_shows):
    if show in ground_truth:
        mrr = 1 / (i + 1)
        break

precision_at_10 = sum(1 for show in top_shows if show in ground_truth) / 10
recall_at_10 = sum(1 for show in top_shows if show in ground_truth) / len(ground_truth)

print("\nMetrics for Hybrid:")
print(f"Hit Rate: {hit_rate}")
print(f"MRR: {mrr:.2f}")
print(f"Precision@10: {precision_at_10:.1f}")
print(f"Recall@10: {recall_at_10:.1f}")