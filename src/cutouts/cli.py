"""cutouts dev | heldout | report | snapshot | serve"""

from __future__ import annotations

import argparse
import json
import sys

from cutouts.core.settings import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(prog="cutouts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dev", help="run every design on the dev seeds")
    sub.add_parser("heldout", help="run once on the held-out seeds")
    sub.add_parser("report", help="write the results into the README")
    sub.add_parser("snapshot", help="write ui/public/snapshot.json and sample images")
    s = sub.add_parser("serve", help="run the cutout API")
    s.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    if a.cmd in ("dev", "heldout"):
        if a.cmd == "heldout" and (ROOT / "results" / "heldout.lock.json").exists():
            sys.exit("held-out results are locked; tune on dev seeds")
        from cutouts.lab.experiments import write

        res = write(a.cmd)
        keys = ("iou", "thin_parts_kept", "rejected_per_1k", "sent_to_api", "processing_eur_per_1k", "total_eur_per_1k", "p95_latency_ms")
        print(json.dumps({n: {k: round(m[k], 4) for k in keys} for n, m in res["designs"].items()}, indent=1))
    elif a.cmd == "report":
        from cutouts.lab.report import write_readme

        write_readme()
    elif a.cmd == "snapshot":
        from cutouts.lab.snapshot import write_snapshot

        write_snapshot()
    elif a.cmd == "serve":
        import uvicorn

        uvicorn.run("cutouts.api.app:app", host="0.0.0.0", port=a.port)


if __name__ == "__main__":
    main()
