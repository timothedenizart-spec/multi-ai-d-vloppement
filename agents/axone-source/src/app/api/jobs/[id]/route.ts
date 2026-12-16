import { NextResponse } from "next/server";
import { controlJob, getJobDetail } from "@/lib/engine";
import { fail } from "@/lib/http";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

export async function GET(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  try {
    const { id } = await params;
    const detail = await getJobDetail(Number(id));
    if (!detail) return NextResponse.json({ error: "Job introuvable." }, { status: 404 });
    return NextResponse.json(detail);
  } catch (error) {
    return fail(error, 500);
  }
}

export async function PATCH(request: Request, { params }: { params: Promise<{ id: string }> }) {
  try {
    const { id } = await params;
    const body = await request.json();
    const result = await controlJob(Number(id), String(body.action ?? ""));
    return NextResponse.json({ ...result, detail: result.deleted ? null : await getJobDetail(Number(id)) });
  } catch (error) {
    return fail(error);
  }
}
