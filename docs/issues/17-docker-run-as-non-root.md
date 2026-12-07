---
title: "[17] Docker: run as non-root"
labels: devops,docker,security
---

## Problem

The runtime image runs as root.

## Done when

`docker run screener:runtime id` shows a non-root user.
