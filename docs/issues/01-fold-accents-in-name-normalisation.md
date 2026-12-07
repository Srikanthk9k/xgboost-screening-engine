---
title: "[01] Fold accents in name normalisation"
labels: bug,features
---

## Problem

`ascii_text` keeps accents, so `José González` and `Jose Gonzalez` never compare equal and every name feature is weaker.

## Done when

`tests/unit/test_normalize.py::test_ascii_text_folds_diacritics` passes.

## Hint

<details><summary>Show</summary>

Look at the Unicode normalisation form and `unicodedata.combining`.

</details>
