# Gowalla frozen cross-SVD

We randomly assigned the 20,000 catalog places to two equal groups with seed 42. We fit independent rank-32 SVDs to the two training submatrices. The cross-SVD head uses user factors from the source half and place factors from the target half. It fits the same least-squares alignment matrix and biases as the other frozen heads, using target-half training interactions for users with source-half history.

All seven models rank only target-half places, using the same held-out users and filtered baskets. Users must have source-half training history and at least one target-half place in their held-out basket. The other six models keep their original full-catalog training. The new-place evaluation also removes previously seen places from candidates and targets.

[All-place chart](all_places.png) · [New-place chart](new_places.png) · [Full metrics](metrics.csv)

Frozen cross-SVD scored **0.06836** NDCG@10 across 4,496 users and **0.05636** on new places across 2,176 users. Frozen SVD scored 0.07886 and 0.05878 on the same cohorts. The cross-SVD head ranked third on NDCG@10 in both cohorts, ahead of the temporal head and all three random controls. Results use one random partition in the source-to-target direction.

These results use the earlier split from commit `0221cb4`. The current protocol is in [H4](../../../H4.ipynb).
