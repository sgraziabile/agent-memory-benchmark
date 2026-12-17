import { NextResponse } from "next/server";
import { isValidRunDir, loadRunDetail } from "@/lib/runs";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(
  _req: Request,
  ctx: { params: Promise<{ dir: string; runId: string }> },
) {
  const { dir, runId } = await ctx.params;
  const decodedDir = decodeURIComponent(dir);
  const decodedRun = decodeURIComponent(runId);
  if (!isValidRunDir(decodedDir)) {
    return NextResponse.json({ error: `Corrida desconocida: ${decodedDir}` }, { status: 404 });
  }
  const detail = loadRunDetail(decodedDir, decodedRun);
  if (!detail) {
    return NextResponse.json(
      { error: `run_id no encontrado en ${decodedDir}: ${decodedRun}` },
      { status: 404 },
    );
  }
  return NextResponse.json({
    dir: decodedDir,
    run_id: decodedRun,
    header: detail.header,
    turns: detail.turns,
  });
}
