export type Category = { rejected_per_1k: number; iou: number; sent_to_api: number };
export type DesignMetrics = {
  rejected_per_1k: number;
  iou: number;
  boundary_f1: number;
  thin_parts_kept: number;
  sent_to_api: number;
  processing_eur_per_1k: number;
  total_eur_per_1k: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  by_category: Record<string, Category>;
};
export type Sample = {
  id: string;
  category: string;
  route: "in_house" | "api";
  reject_risk: number;
  in_house_would_be_rejected: boolean;
  rejected: boolean;
  photo: string;
  cutout: string;
  listing: string;
};
export type Snapshot = {
  seeds: number[];
  config_hash: string;
  photos: number;
  in_house_latency_ms: number;
  escalation_threshold: number;
  rejected_listing_cost_eur: number;
  designs: Record<string, DesignMetrics>;
  samples: Sample[];
};
