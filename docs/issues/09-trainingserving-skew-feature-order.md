---
title: "[09] Training/serving skew: feature order"
labels: bug,api,ml
---

## Problem

`Scorer.score_features` builds the matrix with `sorted(row)` instead of the training order. Query `examples/match.json`: IVANOV OMAR scores 0.003.

## Done when

`test_serving_matches_training` passes; add a guard that fails loudly on feature-name mismatch.
