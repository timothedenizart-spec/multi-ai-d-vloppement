import { NextResponse } from "next/server";
import { trainSession } from "@/lib/engine";
import { fail } from "@/lib/http";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const result = await trainSession({
      documents: Array.isArray(body.documents) ? body.documents : [],
      epochs: Number(body.epochs ?? 5),
      learningRate: body.learningRate ? Number(body.learningRate) : undefined,
      note: body.note || undefined,
    });
    return NextResponse.json(result);
  } catch (error) {
    return fail(error);
  }
}
