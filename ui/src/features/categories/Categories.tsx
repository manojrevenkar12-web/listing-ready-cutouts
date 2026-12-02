import { EmptyState, Section } from "../../components/States";
import { CATEGORY_LABEL, num, pct } from "../../lib/format";
import type { DesignMetrics } from "../../lib/types";
import styles from "./Categories.module.css";

const SERIES = [
  { key: "build_finetuned", label: "In-house alone", cls: "own" },
  { key: "buy_premium", label: "Premium API", cls: "quo" },
  { key: "cascade", label: "Cascade", cls: "pick" },
] as const;

export function Categories({ designs }: { designs: Record<string, DesignMetrics> }) {
  const c = designs.cascade;
  const cats = c ? Object.keys(c.by_category) : [];
  if (!c || cats.length === 0) {
    return (
      <Section id="categories" title="Where the in-house model holds up">
        <EmptyState title="No product breakdown in this run">Run <code>cutouts heldout</code> to score each product type.</EmptyState>
      </Section>
    );
  }
  const max = Math.max(...cats.flatMap((k) => SERIES.map((s) => designs[s.key]?.by_category[k]?.rejected_per_1k ?? 0)));
  return (
    <Section
      id="categories"
      title="Where the in-house model holds up, and where it hands over"
      lede="Rejected listings per 1,000 photos by product type. The cascade keeps most shoes and apparel in-house and sends almost all jewellery to the API, where thin chains and rings are lost otherwise."
    >
      <div className={styles.key} aria-hidden="true">
        {SERIES.map((s) => (
          <span key={s.key}>
            <i className={styles[s.cls]} /> {s.label}
          </span>
        ))}
      </div>
      <ul className={styles.list}>
        {cats.map((k) => (
          <li key={k} className={styles.row}>
            <span className={styles.label}>
              <b>{CATEGORY_LABEL[k] ?? k}</b>
              <span>{pct(c.by_category[k]!.sent_to_api, 0)} sent to the API</span>
            </span>
            <span className={styles.strips}>
              {SERIES.map((s) => {
                const v = designs[s.key]?.by_category[k]?.rejected_per_1k ?? 0;
                return (
                  <span key={s.key} className={styles.strip} role="img" aria-label={`${s.label}: ${num(v)} rejected per 1,000`}>
                    <span className={`${styles.bar} ${styles[s.cls]}`} style={{ width: `${Math.max((v / max) * 100, 0.6)}%` }} />
                    <span className={styles.value}>{num(v)}</span>
                  </span>
                );
              })}
            </span>
          </li>
        ))}
      </ul>
    </Section>
  );
}
