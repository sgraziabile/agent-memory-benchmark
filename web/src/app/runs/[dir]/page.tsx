import { notFound } from "next/navigation";
import { ResultsView } from "@/components/ResultsView";
import { enrichRowsWithCatalog } from "@/lib/catalog";
import { isValidRunDir, loadRowsFromDir } from "@/lib/runs";

export const dynamic = "force-dynamic";

export default async function RunPage({
  params,
  searchParams,
}: {
  params: Promise<{ dir: string }>;
  searchParams: Promise<{ scenario?: string }>;
}) {
  const { dir } = await params;
  const sp = await searchParams;
  const decoded = decodeURIComponent(dir);
  if (!isValidRunDir(decoded)) notFound();
  const rows = enrichRowsWithCatalog(loadRowsFromDir(decoded));
  return (
    <ResultsView
      rows={rows}
      dirs={[decoded]}
      replaced={0}
      title={`Corrida ${decoded}`}
      initialScenario={typeof sp.scenario === "string" ? sp.scenario : null}
    />
  );
}
