"""Writes the held-out results into the README between the results markers. Never edit that part by hand."""

from __future__ import annotations

import json
from typing import Any

from cutouts.core.settings import ROOT, settings

START, END = "<!-- results:start -->", "<!-- results:end -->"
LABEL = {
    "buy_premium": "Buy: premium API for every photo",
    "buy_budget": "Buy: budget API for every photo",
    "build_generic": "Build: in-house model, generic shapes only",
    "build_finetuned": "Build: in-house model fine-tuned on products",
    "cascade": "**Both: in-house model, hard photos to the premium API**",
    "cascade_random_escalation": "Both, but escalating the same share at random",
    "cascade_to_budget_api": "Both, escalating to the budget API",
    "finetuned_without_edge_loss": "Fine-tuned without the edge-weighted loss",
}
MAIN = ("buy_premium", "buy_budget", "build_generic", "build_finetuned", "cascade")


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def render(r: dict[str, Any]) -> str:
    d = r["designs"]
    reject = settings().marketplace["rejected_listing_cost_eur"]
    out = [
        f"Held-out seeds {', '.join(map(str, r['seeds']))}, run once (config `{r['config_hash']}`): **{r['photos']:,} simulated seller photos** of shoes, bottles, "
        f"bags, jewellery and apparel, the same photos and the same API luck for every design. In-house inference: {r['in_house_latency_ms']:.1f} ms per photo "
        f"on a CPU; the fine-tuned model trained in {r['training_seconds']['finetuned']:.0f} s.",
        "",
        "**Build, buy, or both**",
        "",
        "| Design | Listings rejected per 1k | Cutout IoU | Edge F1 | Thin parts kept | Sent to an API | Processing per 1k | Total per 1k, incl. rejections | p50 / p95 latency |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for i, k in enumerate(LABEL):
        if i == len(MAIN):
            out.append("| *Ablations* | | | | | | | | |")
        m = d[k]
        out.append(
            f"| {LABEL[k]} | {m['rejected_per_1k']:.0f} | {m['iou']:.3f} | {m['boundary_f1']:.3f} | {pct(m['thin_parts_kept'])} | {pct(m['sent_to_api'], 0)} | "
            f"€{m['processing_eur_per_1k']:.2f} | €{m['total_eur_per_1k']:.2f} | {m['p50_latency_ms']:,.0f} / {m['p95_latency_ms']:,.0f} ms |"
        )
    c, p = d["cascade"], d["buy_premium"]
    out += [
        "",
        f"Total cost counts processing plus €{reject:.2f} per rejected listing (a re-shoot or manual fix and a delayed sale; an assumption). Against sending "
        f"every photo to the premium API, the cascade spends {100 * (1 - c['processing_eur_per_1k'] / p['processing_eur_per_1k']):.0f}% less on processing and "
        f"rejects {p['rejected_per_1k'] - c['rejected_per_1k']:.0f} fewer listings per 1,000: the in-house model is better than the API on the easy photos it keeps. "
        f"It escalates when the estimated chance of rejection exceeds {r['escalation_threshold']:.1%}, the point where the API price is worth paying.",
        "",
        "**By product type** (listings rejected per 1k, and share of photos the cascade sent to the API)",
        "",
        "| Product | Fine-tuned model alone | Premium API | Cascade | Cascade sent to API |",
        "|---|--:|--:|--:|--:|",
    ]
    for cat in d["cascade"]["by_category"]:
        out.append(
            f"| {cat} | {d['build_finetuned']['by_category'][cat]['rejected_per_1k']:.0f} | {p['by_category'][cat]['rejected_per_1k']:.0f} | "
            f"{c['by_category'][cat]['rejected_per_1k']:.0f} | {pct(c['by_category'][cat]['sent_to_api'], 0)} |"
        )
    return "\n".join(out)


def write_readme() -> None:
    r = json.loads((ROOT / "results" / "heldout.json").read_text())
    path = ROOT / "README.md"
    s = path.read_text()
    a, b = s.index(START) + len(START), s.index(END)
    path.write_text(s[:a] + "\n" + render(r) + "\n" + s[b:])
