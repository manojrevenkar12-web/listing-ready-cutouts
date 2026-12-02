export const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;
export const num = (x: number, d = 0) => x.toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });
export const eur = (x: number) => `€${x.toFixed(2)}`;

export const DESIGN_LABEL: Record<string, string> = {
  buy_premium: "Premium API for every photo",
  buy_budget: "Budget API for every photo",
  build_generic: "In-house model, generic shapes only",
  build_finetuned: "In-house model, fine-tuned on products",
  cascade: "In-house model, hard photos to the API",
  cascade_random_escalation: "Same share escalated at random",
  cascade_to_budget_api: "Escalating to the budget API",
  finetuned_without_edge_loss: "Fine-tuned without the edge-weighted loss",
};
export const MAIN = ["buy_premium", "buy_budget", "build_generic", "build_finetuned", "cascade"];
export const CATEGORY_LABEL: Record<string, string> = { shoes: "Shoes", bottles: "Bottles", bags: "Bags", jewellery: "Jewellery", apparel: "Apparel" };
