import { NextResponse } from "next/server";
import { getJobManager } from "@/lib/jobs";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(
  req: Request,
  ctx: { params: Promise<{ id: string }> },
) {
  const { id } = await ctx.params;
  const manager = getJobManager();
  const job = manager.get(id);
  if (!job) {
    return NextResponse.json({ error: "Job desconocido." }, { status: 404 });
  }
  const rawTail = new URL(req.url).searchParams.get("tail");
  const tail = rawTail ? Math.min(2000, Math.max(1, Number(rawTail) || 200)) : 200;
  return NextResponse.json({ job, log: manager.tailLog(id, tail) });
}
