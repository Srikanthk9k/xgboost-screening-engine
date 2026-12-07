---
title: "[06] Threshold is tuned on the test set"
labels: ml
---

## Problem

`train()` picks the F1-optimal threshold on the test set it then reports on.

## Done when

Separate validation split; test metrics are computed once with a frozen threshold.
