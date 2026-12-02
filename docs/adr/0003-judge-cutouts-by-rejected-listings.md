# 3. Judge cutouts by rejected listings, not IoU alone

Status: accepted

## Context
IoU rewards large products and hides what sellers feel: a lost handle barely moves IoU but fails the listing.

## Decision
The headline metric is rejected listings per 1,000 photos, from a truth check that tolerates one-pixel edge shifts but
not missing parts, leftover background or a product that no longer fills the frame. Total cost per 1,000 photos
combines it with processing cost.

## Consequences
Designs that look close on IoU (premium API 0.958, cascade 0.963) differ on what sellers pay for.
