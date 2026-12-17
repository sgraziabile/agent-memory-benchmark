import { NextResponse } from "next/server";
import { listScenarioRunIndex } from "@/lib/runs";
import { queryScenarioGroups } from "@/lib/run-query";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/**
 * Collapsed scenario headers for the expandable run list (paginated over
 * scenarios). Query params: `page` (0-based), `pageSize` (1..100, default 20),
 * `levels` (comma-separated agent_level ids), `scenario` (substring search).
 */
export async function GET(req: Request) {
  const sp = new URL(req.url).searchParams;
  const levels = (sp.get("levels") ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const result = queryScenarioGroups(listScenarioRunIndex(), {
    levels,
    scenario: sp.get("scenario") ?? undefined,
    page: sp.get("page") ?? undefined,
    pageSize: sp.get("pageSize") ?? undefined,
  });
  return NextResponse.json(result);
}
