---
title: "[07] Spark and Pandas pipelines disagree on labels"
labels: bug,spark
---

## Problem

Spark labels `judgement != negative` as 1, Pandas labels `judgement == positive` as 1.

## Done when

`test_spark_matches_pandas` passes in the spark Docker image; labelling lives in one function.
