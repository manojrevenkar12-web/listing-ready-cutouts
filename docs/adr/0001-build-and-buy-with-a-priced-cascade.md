# 1. Build and buy: a cascade with a priced escalation rule

Status: accepted

## Context
A premium cutout API rejects few listings but costs about two cents a photo; a small in-house model costs almost nothing
but loses thin parts and bleeds into backgrounds close to the product's colour.

## Decision
Run the fine-tuned in-house model on every photo; a quality estimator predicts from its probability map whether the
listing would be rejected; escalate to the premium API when that risk times the cost of a rejection the API would fix
exceeds the API price.

## Consequences
Held-out: 41% less processing than sending everything to the API and fewer rejected listings, at the cost of API latency
on the escalated half. Escalating the same share at random rejects two and a half times as many listings.
