import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset
df = pd.read_csv('Netflix Dataset.csv')

# Select relevant columns: Title, Description, Type, Cast, Director, Country for content-based similarity
df = df[['Title', 'Description', 'Type', 'Cast', 'Director', 'Country']]
# Fill NaN values with empty strings to avoid dropping rows
df = df.fillna('')

# Combine all features for richer content
df['combined_features'] = (df['Description'] + ' ' + df['Type'] + ' ' +
                          df['Cast'] + ' ' + df['Director'] + ' ' + df['Country'])

# Create TF-IDF matrix from combined features with adjusted parameters
tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=1, max_df=0.8)
tfidf_matrix = tfidf.fit_transform(df['combined_features'])

# Compute cosine similarity between titles based on descriptions
similarity_matrix = cosine_similarity(tfidf_matrix)

# Get list of titles
titles = df['Title'].tolist()

# Choose a target title for recommendation
target_title = "Stranger Things"

# Ground truth list for Stranger Things (similar sci-fi/horror shows in dataset)
ground_truth = ["Dark", "Black Mirror", "Altered Carbon", "Sense8", "The OA", "13 Reasons Why", "Elite", "Lupin"]

# Find the index of the target title
if target_title in titles:
    target_index = titles.index(target_title)

    # Get similarity scores for the target title
    similarity = similarity_matrix[target_index]

    # Set self-similarity to -1 to exclude itself and related content
    similarity[target_index] = -1
    # Also exclude "Beyond Stranger Things" as it's a companion show
    if "Beyond Stranger Things" in titles:
        beyond_index = titles.index("Beyond Stranger Things")
        similarity[beyond_index] = -1

    # Get top 10 similar titles
    top_indices = similarity.argsort()[-10:][::-1]
    top_titles = [titles[i] for i in top_indices]

    print(f"Similar shows to '{target_title}':")
    for i, t in enumerate(top_titles):
        print(f"{i+1}. {t} (similarity {similarity[top_indices[i]]:.3f})")

    # Calculate metrics
    # Hit rate: 1 if any ground truth is in top 10, else 0
    hit_rate = 1 if any(gt in top_titles for gt in ground_truth) else 0

    # MRR: 1 / position of first correct recommendation
    mrr = 0
    for i, t in enumerate(top_titles):
        if t in ground_truth:
            mrr = 1 / (i + 1)
            break

    # Precision@10: number of correct recommendations / 10
    precision_at_10 = sum(1 for t in top_titles if t in ground_truth) / 10

    # Recall@10: number of correct recommendations / total ground truth
    recall_at_10 = sum(1 for t in top_titles if t in ground_truth) / len(ground_truth)

    print("\nMetrics:")
    print(f"Hit Rate: {hit_rate}")
    print(f"MRR: {mrr}")
    print(f"Precision@10: {precision_at_10:.2f}")
    print(f"Recall@10: {recall_at_10:.2f}")

else:
    print(f"Target title '{target_title}' not found in the dataset.")