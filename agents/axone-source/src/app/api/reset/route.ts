import { NextResponse } from "next/server";
import { resetModel } from "@/lib/engine";
import { fail } from "@/lib/http";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

export async function POST(request: Request) {
  try {
    const body = await request.json();
    if (body.confirm !== "REINITIALISER") throw new Error("Confirmation manquante.");
    return NextResponse.json(await resetModel());
  } catch (error) {
    return fail(error);
  }
}
