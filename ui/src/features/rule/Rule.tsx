import { Section } from "../../components/States";
import { eur, pct } from "../../lib/format";
import styles from "./Rule.module.css";

export function Rule({ threshold, rejectCost, latencyMs }: { threshold: number; rejectCost: number; latencyMs: number }) {
  return (
    <Section id="rule" title="When a photo goes to the API" lede="The in-house model runs on every photo. A quality estimator reads its own output and predicts whether the listing would be rejected.">
      <ol className={styles.steps}>
        <li>
          <b>Cut out in-house</b>
          <span>{latencyMs.toFixed(1)} ms on a CPU, a fraction of a cent per photo.</span>
        </li>
        <li>
          <b>Estimate the risk</b>
          <span>Uncertain pixels, edge-to-area ratio, stray blobs, thin parts and the product type the seller picked.</span>
        </li>
        <li>
          <b>Escalate above {pct(threshold)}</b>
          <span>
            API price ÷ ({eur(rejectCost)} per rejected listing × share of rejections the API fixes). Set from prices, not tuned on results.
          </span>
        </li>
      </ol>
    </Section>
  );
}
