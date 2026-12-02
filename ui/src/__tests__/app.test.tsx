import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { eur, pct } from "../lib/format";
import fixture from "./fixture.json";

afterEach(() => vi.restoreAllMocks());
const ok = (body: unknown = fixture) => new Response(JSON.stringify(body));

describe("dashboard", () => {
  it("shows a skeleton, then every section", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(ok());
    render(<App />);
    expect(screen.getAllByLabelText("Loading results").length).toBeGreaterThan(0);
    for (const h of [/less than the API bill/, /Build, buy, or both/, /where it hands over/, /When a photo goes to the API/]) {
      expect(await screen.findByRole("heading", { name: h })).toBeTruthy();
    }
  });

  it("switches every sample between photo, cutout and listing", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(ok());
    render(<App />);
    expect((await screen.findAllByRole("img", { name: /seller photo/ })).length).toBe(fixture.samples.length);
    fireEvent.click(screen.getByRole("radio", { name: "Listing image" }));
    await waitFor(() => expect(screen.getAllByRole("img", { name: /listing image/ }).length).toBe(fixture.samples.length));
    expect(screen.getByRole("radio", { name: "Listing image" }).getAttribute("aria-checked")).toBe("true");
    expect(screen.getAllByText(/Sent to API/).length).toBeGreaterThan(0);
  });

  it("shows empty states when a run has no samples or breakdown", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(ok({ ...fixture, samples: [], designs: { ...fixture.designs, cascade: { ...fixture.designs.cascade, by_category: {} } } }));
    render(<App />);
    expect(await screen.findByText("No sample photos in this run")).toBeTruthy();
    expect(screen.getByText("No product breakdown in this run")).toBeTruthy();
  });

  it("explains a failed load and retries", async () => {
    const spy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("", { status: 500 })).mockResolvedValue(ok());
    render(<App />);
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
    fireEvent.click(screen.getByText("Try again"));
    expect(await screen.findByRole("heading", { name: /Build, buy, or both/ })).toBeTruthy();
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it("formats the way people read it", () => {
    expect(pct(0.0392)).toBe("3.9%");
    expect(eur(48.007)).toBe("€48.01");
  });
});
