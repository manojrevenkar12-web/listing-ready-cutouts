import { Bars, type Bar } from "../../components/Bars";
import { EmptyState, Section } from "../../components/States";
import { DESIGN_LABEL, MAIN, eur, num, pct } from "../../lib/format";
import type { DesignMetrics } from "../../lib/types";
import styles from "./Designs.module.css";

export function Designs({ designs, rejectCost }: { designs: Record<string, DesignMetrics>; rejectCost: number }) {
  const keys = Object.keys(DESIGN_LABEL).filter((k) => designs[k]);
  const c = designs.cascade;
  const p = designs.buy_premium;
  if (!c || keys.length < 2) {
    return (
      <Section id="designs" title="Build, buy, or both">
        <EmptyState title="No designs in this run">Run <code>cutouts heldout</code> to score the designs.</EmptyState>
      </Section>
    );
  }
  const max = Math.max(...keys.map((k) => designs[k]!.total_eur_per_1k));
  const rows: Bar[] = keys.map((k) => ({
    key: k,
    label: DESIGN_LABEL[k] ?? k,
    note: MAIN.includes(k) ? undefined : "Ablation",
    value: designs[k]!.total_eur_per_1k,
    tone: k === "cascade" ? "model" : MAIN.includes(k) ? "status-quo" : "other",
    text: eur(designs[k]!.total_eur_per_1k),
  }));
  return (
    <Section
      id="designs"
      title="Build, buy, or both"
      lede={
        p ? (
          <>
            Total cost per 1,000 photos: what we pay to cut them out, plus €{rejectCost.toFixed(2)} for every listing the marketplace rejects. The cascade spends{" "}
            {pct(1 - c.processing_eur_per_1k / p.processing_eur_per_1k, 0)} less on processing than the premium API and rejects fewer listings.
          </>
        ) : undefined
      }
    >
      <Bars rows={rows} max={max * 1.02} caption="Processing plus rejected listings, per 1,000 held-out photos. Lower is better." />
      <div className={styles.scroll}>
        <table className={styles.table}>
          <caption className={styles.hidden}>Designs in numbers</caption>
          <thead>
            <tr>
              <th scope="col">Design</th>
              <th scope="col">Rejected per 1k</th>
              <th scope="col">IoU</th>
              <th scope="col">Edge F1</th>
              <th scope="col">Thin parts kept</th>
              <th scope="col">Sent to API</th>
              <th scope="col">Processing per 1k</th>
              <th scope="col">p50 / p95</th>
            </tr>
          </thead>
          <tbody>
            {keys.map((k) => {
              const d = designs[k]!;
              return (
                <tr key={k} className={k === "cascade" ? styles.pick : MAIN.includes(k) ? undefined : styles.ablation}>
                  <th scope="row">{DESIGN_LABEL[k]}</th>
                  <td>{num(d.rejected_per_1k)}</td>
                  <td>{d.iou.toFixed(3)}</td>
                  <td>{d.boundary_f1.toFixed(3)}</td>
                  <td>{pct(d.thin_parts_kept)}</td>
                  <td>{pct(d.sent_to_api, 0)}</td>
                  <td>{eur(d.processing_eur_per_1k)}</td>
                  <td>
                    {num(d.p50_latency_ms)} / {num(d.p95_latency_ms)} ms
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Section>
  );
}
