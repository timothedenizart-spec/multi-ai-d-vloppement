import { NextResponse } from "next/server";
import { applyFeedback } from "@/lib/engine";
import { fail } from "@/lib/http";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const result = await applyFeedback(
      Number(body.jobId),
      body.rating === "up" ? "up" : "down",
      typeof body.correction === "string" ? body.correction : undefined,
    );
    return NextResponse.json(result);
  } catch (error) {
    return fail(error);
  }
}
