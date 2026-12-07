---
title: "[03] Empty token sets crash name_token_overlap"
labels: bug,features,api
---

## Problem

A name that normalises to nothing (a company alias of just `LLC`) raises `ZeroDivisionError`; the API returns 500.

## Done when

`test_token_overlap_when_a_name_normalises_to_nothing` and `test_match_company_named_only_by_legal_form` pass. Missing evidence should be NaN.
