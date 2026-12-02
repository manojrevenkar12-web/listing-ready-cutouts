import styles from "./Bars.module.css";

export type Bar = { key: string; label: string; value: number; tone: "model" | "status-quo" | "other"; text: string; note?: string };

/** Horizontal bars from a shared zero; values beyond `max` are clipped and marked. */
export function Bars({ rows, max, min = 0, caption }: { rows: Bar[]; max: number; min?: number; caption: string }) {
  const span = max - min;
  const zero = ((0 - min) / span) * 100;
  return (
    <figure className={styles.figure}>
      <ul className={styles.list} aria-label={caption}>
        {rows.map((r) => {
          const v = Math.max(min, Math.min(max, r.value));
          const left = Math.min(zero, ((v - min) / span) * 100);
          const width = Math.abs(((v - min) / span) * 100 - zero);
          const clipped = r.value > max || r.value < min;
          return (
            <li key={r.key} className={styles.row}>
              <span className={styles.label}>
                {r.label}
                {r.note ? <span className={styles.note}>{r.note}</span> : null}
              </span>
              <span className={styles.track}>
                <span className={styles.zero} style={{ left: `${zero}%` }} />
                <span
                  className={`${styles.bar} ${styles[r.tone]} ${clipped ? styles.clipped : ""}`}
                  style={{ left: `${left}%`, width: `${Math.max(width, 0.4)}%` }}
                />
              </span>
              <span className={styles.value}>{r.text}</span>
            </li>
          );
        })}
      </ul>
      <figcaption className={styles.caption}>{caption}</figcaption>
    </figure>
  );
}
