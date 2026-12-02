# 2. Pretrain on generic shapes, fine-tune on products, weight the edges

Status: accepted

## Context
A model trained on generic shapes does not know a bag handle or a chain; marketplaces reject listings for a lost handle
or a halo of old background, which live on the edge.

## Decision
Pretrain the U-Net on generic shapes, fine-tune it on product photos, and add loss weight to pixels within one pixel of
the true edge.

## Consequences
Fine-tuning takes rejected listings from almost all to about a quarter; the edge weight keeps more thin parts
(86% vs 77%) and rejects fewer listings.
