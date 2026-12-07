---
title: "[04] Train/test split leaks entities across sets"
labels: bug,ml
---

## Problem

`split_pairs` splits rows at random. The same cluster appears in train and test, inflating metrics.

## Done when

`test_split_has_no_cluster_leakage` passes; metrics in `metadata.json` drop to honest values.

## Hint

<details><summary>Show</summary>

Read 'Identity rules' in opensanctions `contrib/matcher_training/DATA.md`: partition clusters, keep rows whose both sides fall in one partition, discard the rest.

</details>
