import { NextResponse } from "next/server";
import { getJobManager } from "@/lib/jobs";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(
  _req: Request,
  ctx: { params: Promise<{ id: string }> },
) {
  const { id } = await ctx.params;
  const manager = getJobManager();
  const job = manager.cancel(id);
  if (!job) {
    return NextResponse.json({ error: "Job desconocido." }, { status: 404 });
  }
  return NextResponse.json({ job });
}
