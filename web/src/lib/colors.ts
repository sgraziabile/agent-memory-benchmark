/**
 * Colorblind-safe palette (Okabe–Ito), ordered for a dark background.
 * Same series → same color across charts because the mapping is built from
 * the sorted list of ALL series in the current view (not the filtered one).
 */
export const OKABE_ITO = [
  "#56B4E9", // sky blue
  "#E69F00", // orange
  "#009E73", // bluish green
  "#CC79A7", // reddish purple
  "#D55E00", // vermillion
  "#F0E442", // yellow
  "#0072B2", // blue
  "#BBBBBB", // grey
] as const;

export function seriesColorMap(keys: string[]): Record<string, string> {
  const sorted = Array.from(new Set(keys)).sort((a, b) => a.localeCompare(b));
  const map: Record<string, string> = {};
  sorted.forEach((key, idx) => {
    map[key] = OKABE_ITO[idx % OKABE_ITO.length];
  });
  return map;
}
