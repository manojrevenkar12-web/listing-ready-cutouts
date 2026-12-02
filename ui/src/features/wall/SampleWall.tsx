import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import { EmptyState } from "../../components/States";
import { CATEGORY_LABEL, pct } from "../../lib/format";
import type { Sample } from "../../lib/types";
import styles from "./SampleWall.module.css";

const VIEWS = [
  { key: "photo", label: "Seller photo" },
  { key: "cutout", label: "Cutout" },
  { key: "listing", label: "Listing image" },
] as const;
type View = (typeof VIEWS)[number]["key"];

export function SampleWall({ samples }: { samples: Sample[] }) {
  const [view, setView] = useState<View>("photo");
  if (samples.length === 0) {
    return <EmptyState title="No sample photos in this run">Run <code>cutouts snapshot</code> to write before and after images.</EmptyState>;
  }
  return (
    <section className={styles.wrap} aria-label="Held-out seller photos, their cutouts and the listing images built from them">
      <div className={styles.toggle} role="radiogroup" aria-label="Show">
        {VIEWS.map((v) => (
          <button key={v.key} type="button" role="radio" aria-checked={view === v.key} className={view === v.key ? styles.on : undefined} onClick={() => setView(v.key)}>
            {v.label}
          </button>
        ))}
      </div>
      <ul className={styles.wall}>
        {samples.map((s) => (
          <li key={s.id} className={styles.card}>
            <div className={styles.plate}>
              <AnimatePresence initial={false} mode="popLayout">
                <motion.img
                  key={view}
                  src={s[view]}
                  alt={`${CATEGORY_LABEL[s.category] ?? s.category}: ${VIEWS.find((v) => v.key === view)!.label.toLowerCase()}`}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.18, ease: [0.2, 0, 0, 1] }}
                />
              </AnimatePresence>
            </div>
            <div className={styles.meta}>
              <span className={styles.cat}>{CATEGORY_LABEL[s.category] ?? s.category}</span>
              <span className={s.route === "api" ? styles.api : styles.inHouse}>
                {s.route === "api" ? `Sent to API, risk ${pct(s.reject_risk, 0)}` : `Kept in-house, risk ${pct(s.reject_risk, 0)}`}
              </span>
              <span className={styles.verdict}>
                {s.rejected ? "Listing rejected" : "Listing accepted"}
                {s.route === "api" && s.in_house_would_be_rejected ? "; in-house alone would have failed" : ""}
              </span>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
