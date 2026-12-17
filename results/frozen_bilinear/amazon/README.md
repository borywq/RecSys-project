# Frozen bilinear recommendation on Amazon purchase categories

We repeated the [Gowalla experiment](../README.md) on Amazon purchases from 2018–2022, treating categories as items and purchases as implicit feedback. The training matrix contained 527,416 distinct user–category pairs across 4,988 users and 1,745 categories. [Amazon purchase dataset](https://doi.org/10.7910/DVN/YGLYDY)

## Method

The rank-32 raw SVD and five least-squares heads use the same binary interaction matrix and frozen SVD user factors. The heads differ only in category factors, using SVD, temporal SVD, or unit-normalized Gaussian draws with seeds 42, 43 and 44. Amazon timestamps have day resolution, so the temporal model uses successive seven-day bins with the same log-count normalization and SVD scaling as the Gowalla experiment.

The catalog comes from the first 40% of the time span, models use the first 80%, and testing uses each eligible user's last in-catalog purchase basket in the final 10%. The new-category evaluation excludes previously purchased categories from both targets and candidates.

## Results

| Model | All NDCG@10 (4,646 users) | New NDCG@10 (2,505 users) |
|---|---:|---:|
| Raw SVD | 0.10168 | 0.04983 |
| Frozen SVD | 0.10408 | 0.05158 |
| Frozen time | 0.09601 | 0.05156 |
| Random 42 | 0.09676 | 0.05208 |
| Random 43 | 0.09708 | 0.05061 |
| Random 44 | 0.09669 | 0.05197 |

The temporal head scored below all three random heads on all-category NDCG@10 and within their range on new categories. All six paired 95% user-bootstrap intervals for temporal versus random NDCG@10 included zero. This single split provides no clear evidence that weekly category embeddings improve ranking beyond random embeddings. Gowalla used hourly weekly cycles and Amazon uses successive weeks, so the two runs test temporal profiles at different resolutions.

[All-category chart](all_categories.png) · [New-category chart](new_categories.png) · [Full metrics](metrics.csv) · [Paired contrasts](contrasts.csv)

Run `python3 -m src.frozen_bilinear --dataset amazon` from the repository root with the purchase CSV at `data/raw/amazon/amazon-purchases.csv` or `data/Amazon1.0/amazon-purchases.csv`.
