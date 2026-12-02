# SKILLS.md

Repeatable tasks in this repository.

## Evaluate a new external API
Add its price, latency and failure profile to `config/services.yaml` (or wire `CutoutClient` to it and record real
masks), add a `buy_<name>` design, run `cutouts dev`, and compare total cost per 1k, not IoU alone.

## Retrain the in-house model
Change `config/model.yaml` (or the photo generator), run `cutouts dev`: the training hash changes and the models retrain.
Check rejected listings per category before anything else; jewellery and low-contrast photos move first.

## Change what a rejected listing costs
Edit `rejected_listing_cost_eur` in `config/marketplace.yaml`. The escalation threshold follows; run `cutouts dev` to
see the new split between in-house and API.

## Refresh the README and dashboard after a held-out run
`cutouts report && cutouts snapshot`, then `cd ui && npm run build` and retake `docs/dashboard.png`.
