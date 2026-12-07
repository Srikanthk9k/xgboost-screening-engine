---
title: "[02] Partial birth dates are treated as contradictions"
labels: bug,features
---

## Problem

`dob_disjoint` compares dates with `==`, so `1975` vs `1975-03-12` counts as different people.

## Done when

`test_dob_disjoint_respects_date_precision` passes; retrain and compare `f1_human_only`.

## Hint

<details><summary>Show</summary>

`normalize.dates_compatible` already exists.

</details>
