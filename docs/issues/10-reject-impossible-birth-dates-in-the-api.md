---
title: "[10] Reject impossible birth dates in the API"
labels: bug,api
---

## Problem

The regex accepts `1975-13-45`.

## Done when

`test_match_rejects_invalid_queries[query5]` passes.

## Hint

<details><summary>Show</summary>

Reuse `normalize.parse_date`.

</details>
