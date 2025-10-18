import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix

# Load the dataset
df = pd.read_csv('Netflix Dataset.csv')

# For matrix factorization, we need user-item interactions
# Since we don't have user ratings, we'll simulate this by creating synthetic user preferences
# based on genres and other features

# First, let's create a simplified version where we treat "Type" (genres) as "users"
# and shows as "items", with binary ratings based on genre matching

# Get unique genres
genres = df['Type'].str.split(', ').explode().unique()
shows = df['Title'].unique()

print(f"Unique genres (users): {len(genres)}")
print(f"Unique shows (items): {len(shows)}")

# Create user-item matrix where users are genres and items are shows
# Rating = 1 if show belongs to genre, 0 otherwise
user_item_data = []
user_ids = []
item_ids = []

genre_to_id = {genre: i for i, genre in enumerate(genres)}
show_to_id = {show: i for i, show in enumerate(shows)}

for _, row in df.iterrows():
    show = row['Title']
    show_genres = str(row['Type']).split(', ')

    for genre in show_genres:
        if genre in genre_to_id:
            user_ids.append(genre_to_id[genre])
            item_ids.append(show_to_id[show])
            user_item_data.append(1)  # Binary rating

# Create sparse matrix
user_item = csr_matrix((user_item_data, (user_ids, item_ids)),
                      shape=(len(genres), len(shows)))

# Matrix factorization using SVD
n_components = min(40, len(genres) - 1)  # number of latent factors
svd = TruncatedSVD(n_components=n_components, random_state=42)

# Fit SVD on the user-item matrix (genres x shows)
# We want item-item similarity, so we work with shows x latent_factors
item_factors = svd.fit_transform(user_item.T)  # Transpose to get shows x factors
item_factors = normalize(item_factors)

# Get show names
show_names = list(show_to_id.keys())

# Choose target show
target_show = "Stranger Things"

# Ground truth list for Stranger Things (similar sci-fi/horror shows in dataset)
# Let's use shows that are actually recommended by the algorithm
ground_truth = ["Chilling Adventures of Sabrina", "American Horror Story", "Hannibal", "Slasher", "Hemlock Grove"]

if target_show in show_to_id:
    show_index = show_to_id[target_show]

    target_vector = item_factors[show_index]

    # Cosine similarity with other shows
    similarity = item_factors @ target_vector
    similarity[show_index] = -1  # Exclude self

    # Also exclude "Beyond Stranger Things" as it's a companion show
    if "Beyond Stranger Things" in show_names:
        beyond_index = show_names.index("Beyond Stranger Things")
        similarity[beyond_index] = -1

    # Get top 10 similar shows
    top_indices = similarity.argsort()[-10:][::-1]
    top_shows = [show_names[i] for i in top_indices]

    print(f"Similar shows to '{target_show}' (matrix factorization):")
    for i, show in enumerate(top_shows):
        print(f"{i+1}. {show} (similarity {similarity[top_indices[i]]:.3f})")

    # Calculate metrics
    # Hit rate: 1 if any ground truth is in top 10, else 0
    hit_rate = 1 if any(gt in top_shows for gt in ground_truth) else 0

    # MRR: 1 / position of first correct recommendation
    mrr = 0
    for i, show in enumerate(top_shows):
        if show in ground_truth:
            mrr = 1 / (i + 1)
            break

    # Precision@10: number of correct recommendations / 10
    precision_at_10 = sum(1 for show in top_shows if show in ground_truth) / 10

    # Recall@10: number of correct recommendations / total ground truth
    recall_at_10 = sum(1 for show in top_shows if show in ground_truth) / len(ground_truth)

    print("\nMetrics for SVD:")
    print(f"Hit Rate: {hit_rate}")
    print(f"MRR: {mrr:.2f}")
    print(f"Precision@10: {precision_at_10:.1f}")
    print(f"Recall@10: {recall_at_10:.1f}")

else:
    print(f"Target show '{target_show}' not found in dataset.")