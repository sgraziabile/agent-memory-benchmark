import { NextResponse } from "next/server";
import { listScenarioRunIndex } from "@/lib/runs";
import { queryScenarioRunIndex } from "@/lib/run-query";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/**
 * Scenario-grouped, paginated run index for the dashboard's infinite scroll.
 * Query params: `page` (0-based), `pageSize` (1..100, default 20),
 * `sort` (see SORT_OPTIONS), `levels` (comma-separated agent_level ids),
 * `scenario` (substring filter over scenario_id, case-insensitive).
 */
export async function GET(req: Request) {
  const sp = new URL(req.url).searchParams;
  const levels = (sp.get("levels") ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const result = queryScenarioRunIndex(listScenarioRunIndex(), {
    levels,
    scenario: sp.get("scenario") ?? undefined,
    scenarioExact: sp.get("scenarioExact") ?? undefined,
    sort: sp.get("sort") ?? undefined,
    page: sp.get("page") ?? undefined,
    pageSize: sp.get("pageSize") ?? undefined,
  });
  return NextResponse.json(result);
}

