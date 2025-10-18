# Comparative analysis of recommendation system metrics

# Results from different approaches:

# Content-based (Cosine) - from recommendation_system.py with "Stranger Things"
# Ground truth: ["Dark", "Black Mirror", "Altered Carbon", "Sense8", "The OA", "13 Reasons Why", "Elite", "Lupin"]
# Results: Hit Rate: 1, MRR: 0.11, Precision@10: 0.1, Recall@10: 0.12

# SVD (Matrix Factorization) - from matrix_factorization_metrics.py
# Ground truth: ["Chilling Adventures of Sabrina", "American Horror Story", "Hannibal", "Slasher", "Hemlock Grove"]
# Results: Hit Rate: 1, MRR: 1.00, Precision@10: 0.5, Recall@10: 1.0

# Hybrid - from hybrid_metrics.py
# Ground truth: ["The OA", "Chilling Adventures of Sabrina", "American Horror Story", "Hannibal", "Hemlock Grove"]
# Results: Hit Rate: 1, MRR: 0.33, Precision@10: 0.3, Recall@10: 0.6

print("Comparative Analysis of Recommendation Systems")
print("=" * 50)

# Create comparison table
models = ["Cosine (Content-based)", "SVD (Matrix Factorization)", "Hybrid"]
hit_rates = [1, 1, 1]
mrr_values = [0.11, 1.00, 0.33]
precision_values = [0.1, 0.5, 0.3]
recall_values = [0.12, 1.0, 0.6]

print(f"{'Model':<25} {'Hit Rate':<10} {'MRR':<8} {'Precision@10':<14} {'Recall@10':<12}")
print("-" * 70)

for i, model in enumerate(models):
    print(f"{model:<25} {hit_rates[i]:<10} {mrr_values[i]:<8.2f} {precision_values[i]:<14.1f} {recall_values[i]:<12.1f}")

print("\nAnalysis:")
print("- Content-based filtering performs well for finding relevant items but has lower precision")
print("- Matrix factorization excels at finding similar items in latent space with high recall")
print("- Hybrid approach balances both methods, providing moderate performance across metrics")
print("- SVD shows the best overall performance in this evaluation")