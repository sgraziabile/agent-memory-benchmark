import { redirect } from "next/navigation";
import { ResultsView } from "@/components/ResultsView";
import { enrichRowsWithCatalog } from "@/lib/catalog";
import { isValidRunDir, loadRowsFromDir, mergeNewestWins } from "@/lib/runs";

export const dynamic = "force-dynamic";

export default async function ComparePage({
  searchParams,
}: {
  searchParams: Promise<{ dirs?: string }>;
}) {
  const sp = await searchParams;
  const raw = (sp.dirs ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const dirs = Array.from(new Set(raw.filter(isValidRunDir))).sort();
  if (dirs.length === 0) redirect("/");
  const all = dirs.flatMap((d) => enrichRowsWithCatalog(loadRowsFromDir(d)));
  const { rows, replaced } = mergeNewestWins(all);
  return (
    <ResultsView
      rows={rows}
      dirs={dirs}
      replaced={replaced}
      title={`Comparación de ${dirs.length} corrida(s)`}
    />
  );
}
