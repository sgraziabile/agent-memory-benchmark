import { notFound } from "next/navigation";
import { TurnInspector } from "@/components/TurnInspector";
import { isValidRunDir, loadRunDetail } from "@/lib/runs";

export const dynamic = "force-dynamic";

export default async function RunTurnsPage({
  params,
}: {
  params: Promise<{ dir: string; runId: string }>;
}) {
  const { dir, runId } = await params;
  const decodedDir = decodeURIComponent(dir);
  const decodedRun = decodeURIComponent(runId);
  if (!isValidRunDir(decodedDir)) notFound();
  const detail = loadRunDetail(decodedDir, decodedRun);
  if (!detail) notFound();
  return (
    <TurnInspector
      dir={decodedDir}
      runId={decodedRun}
      header={detail.header}
      turns={detail.turns}
    />
  );
}
