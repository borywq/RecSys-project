# Do temporal place embeddings help a frozen bilinear recommender?

We chose Gowalla because hour-of-week profiles previously improved new-place ranking in this repository. Check-ins are implicit interactions. Each distinct training user–place pair has label 1 and every unobserved pair has label 0. [Gowalla check-ins, Stanford SNAP](https://snap.stanford.edu/data/loc-Gowalla.html)

## Experiment

- Fit rank-32 truncated SVD to the sparse binary interaction matrix. Split the singular values evenly between the user and place factors so their dot product gives the raw SVD score.
- Freeze the SVD user factors and fit five heads with score $u^\top W i+b_u+b_i$. Use SVD place factors, temporal place factors, or three independent unit-normalized Gaussian draws with seeds 42, 43 and 44. Every head uses the same full-matrix least-squares objective. The fit solves for $W$ and both biases exactly, without materializing the dense interaction matrix.
- Build the temporal factors from 168 UTC hour-of-week counts per place, using the earlier Gowalla method of log counts, row normalization, rank-32 SVD with square-root singular-value scaling, and final row normalization.
- Use the repository's chronological Gowalla split. Select the 20,000 most frequent places in the first 40% of events, fit everything on the first 80%, and evaluate one final in-catalog timestamp per eligible user in the last 10%. Prior events inform the seen-place mask. Candidates span the full catalog for the all-place evaluation. The new-place evaluation removes previously seen places from both targets and candidates.

## Results

[All-place chart](all_places.png) · [New-place chart](new_places.png) · [Metrics](metrics.csv) · [Paired NDCG contrasts](contrasts.csv)

| Model | All NDCG@10 | New NDCG@10 |
|---|---:|---:|
| Raw SVD | 0.05751 | 0.04239 |
| Frozen SVD | 0.05739 | 0.04055 |
| Frozen time | 0.02022 | 0.01749 |
| Random 42 | 0.01942 | 0.01681 |
| Random 43 | 0.01924 | 0.01669 |
| Random 44 | 0.01925 | 0.01675 |

The time head beat all three random heads on NDCG, Recall and MRR in both cohorts. For new places, its NDCG advantage was 0.00068–0.00080. Each paired 95% user-bootstrap interval excluded zero. The frozen SVD head stayed close to raw SVD and scored more than twice as high as the time head on new places.

The result measures a small temporal signal beyond random place features with matched dimensions and fitted biases. The same item-bias mechanism gives all three random models access to training popularity. The experiment covers one dataset and one time split. The intervals condition on the fitted models and use no multiple-comparison adjustment.

## Cross-SVD extension

[Seven-model comparison on a shared target half](cross_svd/README.md).

## Reproduce

From the repository root, place the SNAP archive at `data/raw/gowalla/loc-gowalla_totalCheckins.txt.gz` and run `python3 -m src.frozen_bilinear` in the project environment.
