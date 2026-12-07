---
title: "[15] Docker: cache dependency layers"
labels: devops,docker
---

## Problem

`COPY . .` precedes `pip install`.

## Done when

Code-only changes rebuild in seconds.
