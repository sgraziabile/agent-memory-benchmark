import { NextResponse } from "next/server";
import { getJobManager, validateAndEnqueue } from "@/lib/jobs";
import type { ExperimentRequest } from "@/lib/experiment-types";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json({ jobs: getJobManager().list() });
}

export async function POST(req: Request) {
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ errors: ["JSON inválido."] }, { status: 400 });
  }
  const result = validateAndEnqueue(body as ExperimentRequest);
  if (result.errors.length > 0) {
    return NextResponse.json({ errors: result.errors }, { status: 400 });
  }
  return NextResponse.json(
    { sweepId: result.sweepId, jobs: result.jobs },
    { status: 201 },
  );
}
