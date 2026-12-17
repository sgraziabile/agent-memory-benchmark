import { NextResponse } from "next/server";
import { enrichRowsWithCatalog } from "@/lib/catalog";
import { isValidRunDir, loadRowsFromDir } from "@/lib/runs";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(
  _req: Request,
  ctx: { params: Promise<{ dir: string }> },
) {
  const { dir } = await ctx.params;
  const decoded = decodeURIComponent(dir);
  if (!isValidRunDir(decoded)) {
    return NextResponse.json({ error: `Corrida desconocida: ${decoded}` }, { status: 404 });
  }
  const rows = enrichRowsWithCatalog(loadRowsFromDir(decoded));
  return NextResponse.json({ dir: decoded, rows });
}
