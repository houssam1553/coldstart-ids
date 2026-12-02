# Pilot decision: **GO (not BH-significant)**

Rule: some non-oracle strategy beats dedup-random by >= 0.02 in the primary metric at a budget <= 50 on either dataset.

## nf_ton_iot_v3  (recall_at_1pct_fpr) - GO

Oracle's best gap over dedup-random at <= budget: +0.2380  -> headroom for selection exists
dedup-random single-class labelled sets, by budget: 10: 5%, 20: 0%, 50: 0%, 100: 0%, 200: 0%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| margin | xgb | 50 | 0.0541 | 0.2517 | +0.1976 | [+0.0670, +0.3341] | 6 | 0.225 |
| kmeans_centroids | xgb | 50 | 0.0541 | 0.2009 | +0.1468 | [+0.0020, +0.2958] | 4 | 0.326 |
| typiclust | xgb | 50 | 0.0541 | 0.1872 | +0.1332 | [-0.0649, +0.3089] | 5 | 0.691 |
| kmeans_centroids | rf | 10 | 0.4174 | 0.5473 | +0.1298 | [+0.0258, +0.2508] | 8 | 0.225 |
| typiclust | rf | 10 | 0.4174 | 0.5322 | +0.1148 | [-0.0063, +0.2499] | 7 | 0.551 |

### Secondary metric: roc_auc (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | xgb | 20 | 0.8469 | 0.9545 | +0.1075 | [+0.0171, +0.2174] | 9 | 0.0901 |
| kmeans_centroids | xgb | 20 | 0.8469 | 0.9505 | +0.1036 | [+0.0112, +0.2187] | 6 | 0.327 |
| kmeans_centroids | xgb | 50 | 0.8788 | 0.9639 | +0.0851 | [+0.0263, +0.1831] | 9 | 0.0469 |
| typiclust | xgb | 50 | 0.8788 | 0.9581 | +0.0793 | [+0.0252, +0.1751] | 10 | 0.0293 |
| margin | xgb | 50 | 0.8788 | 0.9546 | +0.0758 | [+0.0178, +0.1666] | 9 | 0.082 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kmeans_centroids | xgb | 20 | 0.6117 | 0.7961 | +0.1844 | [+0.0317, +0.3608] | 8 | 0.184 |
| kmeans_centroids | xgb | 50 | 0.7094 | 0.8768 | +0.1674 | [+0.0548, +0.3180] | 9 | 0.103 |
| typiclust | xgb | 50 | 0.7094 | 0.8577 | +0.1483 | [+0.0475, +0.2977] | 9 | 0.0703 |
| typiclust | xgb | 20 | 0.6117 | 0.7590 | +0.1473 | [+0.0129, +0.3042] | 7 | 0.414 |
| margin | xgb | 50 | 0.7094 | 0.8564 | +0.1470 | [+0.0385, +0.2871] | 7 | 0.159 |

## nf_unsw_nb15_v3  (recall_at_1pct_fpr) - GO

Oracle's best gap over dedup-random at <= budget: +0.5154  -> headroom for selection exists
dedup-random single-class labelled sets, by budget: 10: 65%, 20: 30%, 50: 20%, 100: 15%, 200: 0%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | xgb | 10 | 0.1000 | 0.7012 | +0.6012 | [+0.3681, +0.7675] | 9 | 0.0586 |
| kmeans_centroids | xgb | 20 | 0.1844 | 0.7675 | +0.5831 | [+0.3500, +0.7593] | 9 | 0.0703 |
| typiclust | xgb | 20 | 0.1844 | 0.7344 | +0.5499 | [+0.2970, +0.7637] | 8 | 0.0781 |
| kmeans_centroids | xgb | 10 | 0.1000 | 0.5169 | +0.4169 | [+0.2170, +0.5773] | 9 | 0.0586 |
| typiclust | rf | 10 | 0.4381 | 0.7432 | +0.3051 | [+0.0751, +0.5363] | 6 | 0.352 |

### Secondary metric: roc_auc (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 10 | 0.7452 | 0.9841 | +0.2389 | [+0.0939, +0.3837] | 6 | 0.187 |
| kmeans_centroids | rf | 10 | 0.7452 | 0.9790 | +0.2338 | [+0.0841, +0.3838] | 6 | 0.317 |
| typiclust | xgb | 10 | 0.6313 | 0.8506 | +0.2192 | [+0.1096, +0.3074] | 9 | 0.0502 |
| kmeans_centroids | xgb | 20 | 0.6717 | 0.8837 | +0.2120 | [+0.0907, +0.3271] | 9 | 0.0513 |
| typiclust | xgb | 20 | 0.6717 | 0.8671 | +0.1954 | [+0.0839, +0.3030] | 8 | 0.0513 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | xgb | 10 | 0.1969 | 0.7213 | +0.5245 | [+0.3263, +0.6536] | 9 | 0.032 |
| kmeans_centroids | xgb | 20 | 0.2903 | 0.7819 | +0.4916 | [+0.2804, +0.6662] | 9 | 0.032 |
| typiclust | xgb | 20 | 0.2903 | 0.7516 | +0.4613 | [+0.2424, +0.6423] | 8 | 0.0391 |
| typiclust | rf | 10 | 0.4901 | 0.8698 | +0.3797 | [+0.1438, +0.6142] | 6 | 0.194 |
| kmeans_centroids | rf | 10 | 0.4901 | 0.8538 | +0.3637 | [+0.0919, +0.6367] | 6 | 0.363 |
