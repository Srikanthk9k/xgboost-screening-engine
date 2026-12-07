---
title: "[16] Docker: tighten .dockerignore"
labels: devops,docker
---

## Problem

Only `.git` is ignored; `.venv`, `data`, `artifacts` are sent to the daemon.

## Done when

Build context is a few hundred KB.
