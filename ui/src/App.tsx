import { ErrorState, Skeleton } from "./components/States";
import { Categories } from "./features/categories/Categories";
import { Designs } from "./features/designs/Designs";
import { Rule } from "./features/rule/Rule";
import { SampleWall } from "./features/wall/SampleWall";
import { num, pct } from "./lib/format";
import { useSnapshot } from "./lib/useSnapshot";
import styles from "./App.module.css";

export function App() {
  const load = useSnapshot();
  if (load.state === "loading") {
    return (
      <main className={styles.page}>
        <Skeleton lines={2} />
        <Skeleton tall />
        <Skeleton lines={4} />
      </main>
    );
  }
  if (load.state === "error") {
    return (
      <main className={styles.page}>
        <ErrorState message={load.message} onRetry={load.retry} />
      </main>
    );
  }
  const d = load.data;
  const c = d.designs.cascade;
  const p = d.designs.buy_premium;
  return (
    <main className={styles.page}>
      <header className={styles.hero}>
        <h1>Marketplace-ready product photos for less than the API bill</h1>
        <p className={styles.lede}>
          A small in-house model cuts out every seller photo; only the photos it is likely to get wrong go to an external API.
          {c && p
            ? ` Across ${num(d.photos)} held-out photos that spent ${pct(1 - c.processing_eur_per_1k / p.processing_eur_per_1k, 0)} less than sending everything to the premium API, and ${num(c.rejected_per_1k)} instead of ${num(p.rejected_per_1k)} listings per 1,000 were rejected.`
            : ""}
        </p>
        <SampleWall samples={d.samples ?? []} />
      </header>
      <Designs designs={d.designs} rejectCost={d.rejected_listing_cost_eur} />
      <Categories designs={d.designs} />
      <Rule threshold={d.escalation_threshold} rejectCost={d.rejected_listing_cost_eur} latencyMs={d.in_house_latency_ms} />
      <footer className={styles.footer}>
        Held-out seeds {d.seeds.join(", ")}, run once, config {d.config_hash}. Seller photos and external APIs are simulated so every design is scored against the true
        product mask; the model, its training, the quality estimator, the escalation rule and the marketplace checks are real code.
      </footer>
    </main>
  );
}
