import { NextResponse } from "next/server";
import { listRunIndex } from "@/lib/runs";
import { queryRunIndex } from "@/lib/run-query";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/**
 * Paginated run index for the dashboard's infinite scroll.
 * Query params: `page` (0-based), `pageSize` (1..100, default 20),
 * `sort` (see SORT_OPTIONS), `levels` (comma-separated agent_level ids).
 */
export async function GET(req: Request) {
  const sp = new URL(req.url).searchParams;
  const levels = (sp.get("levels") ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const result = queryRunIndex(listRunIndex(), {
    levels,
    sort: sp.get("sort") ?? undefined,
    page: sp.get("page") ?? undefined,
    pageSize: sp.get("pageSize") ?? undefined,
  });
  return NextResponse.json(result);
}

