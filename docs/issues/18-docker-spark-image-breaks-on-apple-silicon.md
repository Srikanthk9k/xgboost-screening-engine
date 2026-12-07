---
title: "[18] Docker: Spark image breaks on Apple Silicon"
labels: bug,devops,docker,spark
---

## Problem

`JAVA_HOME` is hard-coded to the amd64 path.

## Done when

`docker compose --profile spark run --rm spark-features` works on arm64 and amd64.
