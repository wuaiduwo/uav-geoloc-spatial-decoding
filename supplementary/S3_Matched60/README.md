# S3. Matched 60-epoch OFF versus Difference Post evidence

Three paired seeds were evaluated on the same 3,344 queries and 36,784 tiles using fixed H0. Each normalized seed CSV contains one OFF and one Difference Post prediction for each tile (73,568 rows). Query IDs and satellite crop indices are normalized as described in S1.

The H0 seed-level summaries and the Difference Post minus OFF paired contrast with its 10,000-replicate hierarchical query/seed bootstrap interval are in analysis/. The small differences do not establish equivalence.

| Metric (%) | OFF mean ± SD | Difference Post mean ± SD | Difference [95% CI], pp |
|---|---:|---:|---:|
| RDS | 86.32879 ± 0.05644 | 86.33070 ± 0.05565 | +0.00191 [−0.00099, +0.00627] |
| MA@3m | 36.68987 ± 0.29275 | 36.69802 ± 0.28769 | +0.00816 [−0.00181, +0.02265] |
| MA@5m | 64.86606 ± 0.36757 | 64.86969 ± 0.36052 | +0.00362 [−0.00725, +0.01812] |
| MA@10m | 88.50497 ± 0.09659 | 88.50768 ± 0.09516 | +0.00272 [0.00000, +0.00906] |

The analysis method file records the query/seed resampling procedure and interval scope. The associated training checkpoints are not redistributed.
