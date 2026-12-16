import { NextResponse } from "next/server";
import { getState } from "@/lib/engine";
import { fail } from "@/lib/http";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

export async function GET() {
  try {
    return NextResponse.json(await getState());
  } catch (error) {
    return fail(error, 500);
  }
}
