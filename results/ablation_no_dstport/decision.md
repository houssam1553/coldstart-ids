# Pilot decision: **STRONG GO**

Rule: some non-oracle strategy beats dedup-random by >= 0.02 in the primary metric at a budget <= 50 on either dataset.

## nf_ton_iot_v3  (roc_auc) - GO (BH-significant)

Oracle's best gap over dedup-random at <= budget: +0.0134  -> little headroom: the dataset may be saturated for selection
dedup-random single-class labelled sets, by budget: 10: 5%, 20: 0%, 50: 0%, 100: 0%, 200: 0%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 50 | 0.9427 | 0.9667 | +0.0241 | [+0.0169, +0.0335] | 10 | 0.00977 |
| typiclust | rf | 20 | 0.9445 | 0.9625 | +0.0180 | [+0.0084, +0.0282] | 9 | 0.0326 |
| typiclust | rf | 10 | 0.9367 | 0.9546 | +0.0179 | [+0.0081, +0.0293] | 10 | 0.00977 |
| kmeans_centroids | rf | 50 | 0.9427 | 0.9575 | +0.0148 | [+0.0036, +0.0268] | 8 | 0.101 |
| margin | rf | 20 | 0.9445 | 0.9504 | +0.0059 | [-0.0021, +0.0145] | 6 | 0.604 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 10 | 0.8051 | 0.8468 | +0.0417 | [+0.0022, +0.0874] | 6 | 0.341 |
| kmeans_centroids | rf | 10 | 0.8051 | 0.8415 | +0.0364 | [+0.0104, +0.0684] | 8 | 0.0373 |
| typiclust | rf | 50 | 0.8516 | 0.8722 | +0.0206 | [+0.0040, +0.0387] | 7 | 0.194 |
| margin | rf | 10 | 0.8051 | 0.8250 | +0.0199 | [-0.0261, +0.0735] | 4 | 0.988 |
| kmeans_centroids | rf | 50 | 0.8516 | 0.8651 | +0.0135 | [-0.0067, +0.0348] | 6 | 0.509 |

### Secondary metric: recall_at_1pct_fpr (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 10 | 0.3551 | 0.4847 | +0.1297 | [+0.0357, +0.2317] | 7 | 0.176 |
| kmeans_centroids | rf | 10 | 0.3551 | 0.4214 | +0.0663 | [-0.0140, +0.1572] | 6 | 0.459 |
| margin | rf | 10 | 0.3551 | 0.3966 | +0.0415 | [-0.0798, +0.1630] | 5 | 0.696 |
| kmeans_centroids | rf | 50 | 0.4242 | 0.3941 | -0.0301 | [-0.1894, +0.0916] | 5 | 1 |
| kmeans_centroids | rf | 20 | 0.4606 | 0.4296 | -0.0309 | [-0.1287, +0.0339] | 6 | 0.954 |

## nf_unsw_nb15_v3  (roc_auc) - GO

Oracle's best gap over dedup-random at <= budget: +0.2433  -> headroom for selection exists
dedup-random single-class labelled sets, by budget: 10: 65%, 20: 30%, 50: 20%, 100: 15%, 200: 0%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kmeans_centroids | rf | 10 | 0.7430 | 0.9844 | +0.2415 | [+0.0957, +0.3873] | 7 | 0.0967 |
| typiclust | rf | 10 | 0.7430 | 0.9658 | +0.2229 | [+0.0765, +0.3693] | 6 | 0.209 |
| kmeans_centroids | rf | 20 | 0.8874 | 0.9909 | +0.1035 | [+0.0024, +0.2470] | 6 | 0.209 |
| typiclust | rf | 20 | 0.8874 | 0.9827 | +0.0953 | [-0.0081, +0.2415] | 5 | 0.642 |
| typiclust | rf | 50 | 0.9984 | 0.9995 | +0.0012 | [+0.0002, +0.0025] | 9 | 0.0451 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kmeans_centroids | rf | 10 | 0.4624 | 0.8912 | +0.4288 | [+0.1899, +0.6648] | 7 | 0.0483 |
| typiclust | rf | 10 | 0.4624 | 0.7760 | +0.3135 | [+0.0664, +0.5581] | 7 | 0.144 |
| kmeans_centroids | rf | 20 | 0.7104 | 0.9249 | +0.2145 | [+0.0254, +0.4422] | 7 | 0.12 |
| typiclust | rf | 20 | 0.7104 | 0.8588 | +0.1484 | [-0.0633, +0.3999] | 6 | 0.547 |
| typiclust | rf | 50 | 0.9794 | 0.9937 | +0.0142 | [+0.0043, +0.0262] | 7 | 0.0771 |

### Secondary metric: recall_at_1pct_fpr (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kmeans_centroids | rf | 10 | 0.3376 | 0.7970 | +0.4593 | [+0.2255, +0.6790] | 7 | 0.0746 |
| typiclust | rf | 10 | 0.3376 | 0.5791 | +0.2414 | [-0.0163, +0.4721] | 7 | 0.245 |
| kmeans_centroids | rf | 20 | 0.6062 | 0.8317 | +0.2256 | [+0.0187, +0.4617] | 7 | 0.283 |
| typiclust | rf | 20 | 0.6062 | 0.6809 | +0.0747 | [-0.1867, +0.3654] | 5 | 1 |
| kmeans_centroids | rf | 50 | 0.9568 | 0.9934 | +0.0366 | [+0.0065, +0.0724] | 6 | 0.219 |
