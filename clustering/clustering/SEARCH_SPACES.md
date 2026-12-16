# Clustering: search spaces and optimisation criteria

Input for all: data/processed/h2_clustering_stage5_frequency.csv (52,817 x 12). Seed 42. No IsCanceled / ADR in any choice.
Common validity rules (chosen by the team): smallest cluster >= 2% of rows; not a copy of one input column
(ARI < 0.9 and NMI < 0.5 against every column, month included); stability ARI >= 0.8 where stated.
Selection metric: Silhouette on one fixed 10k-row sample (DBSCAN noise counted as its own group).

| Algorithm | Search space | Selection | Best configuration |
|---|---|---|---|
| K-Means | k = 2..10 x init {k-means++, random} x n_init {10, 20} = 36 configs | highest silhouette among valid configs; stability ARI >= 0.8 over 5 seeds | k=5, k-means++, n_init=10 |
| Agglomerative | k = 2..10 x (linkage, metric) in {(ward, euclidean), (average, euclidean), (average, cosine), (complete, euclidean), (complete, cosine)} = 45 configs; fitted on a 10k sample, other rows assigned by 5-nearest-neighbour | top-5 silhouette among valid configs, then stability ARI >= 0.8 over 3 subsamples | average, cosine, k=6 |
| DBSCAN | eps {0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5} x min_samples {15, 25, 50, 100, 150} = 40 configs | valid = noise <= 25%, 2..10 clusters, smallest >= 2%, not a single-column copy; if none valid, the near-miss with lowest NMI is reported with a WARNING | eps=2.0, min_samples=150 (near-miss, NMI 0.52 with Meal) |
| GMM | k = 2..12 x covariance {full, tied, diag, spherical} x reg_covar {1e-6, 1e-4, 1e-2, 1e-1} | BIC picks the covariance structure per k; top-6 by silhouette refitted (n_init=10) and tested for stability ARI >= 0.8 over 5 seeds | k=5, spherical, reg_covar=1e-4 |

Full result tables: kmeans/tuned/outputs/grid.csv, agglomerative/tuned/outputs/tuning_grid.csv,
dbscan/tuned/outputs/search_table.csv, gmm/tuned/outputs/clustering_gmm_tuning_search.csv.
