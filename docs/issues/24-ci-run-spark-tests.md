---
title: "[24] CI: run Spark tests"
labels: ci,spark
---

## Problem

`-m spark` tests never run.

## Done when

A job with Java 17 runs `pytest -m spark`.
