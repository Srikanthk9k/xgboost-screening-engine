---
title: "[12] /readyz always reports ready"
labels: bug,api,devops
---

## Problem

Readiness returns 200 even without a model.

## Done when

`test_readyz_without_model_is_not_ready` passes; compose uses it as healthcheck.
