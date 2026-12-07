---
title: "[11] Bound the threshold override"
labels: bug,api
---

## Problem

`threshold: 1.5` is accepted.

## Done when

`test_match_rejects_out_of_range_threshold` passes.

## Hint

<details><summary>Show</summary>

Pydantic `Field(ge=..., le=...)`.

</details>
