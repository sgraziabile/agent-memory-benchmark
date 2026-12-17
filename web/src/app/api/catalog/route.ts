import { NextResponse } from "next/server";
import { getCatalog } from "@/lib/catalog";
import { envPresence } from "@/lib/env-check";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json({ catalog: getCatalog(true), env: envPresence() });
}
