import { NextResponse } from "next/server";
import { createJob, getJobDetail } from "@/lib/engine";
import { fail } from "@/lib/http";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const prompt = String(body.prompt ?? "").trim();
    if (prompt.length < 2) throw new Error("Écrivez un signal à traiter, même quelques mots.");
    const id = await createJob(prompt, body.params ?? {});
    return NextResponse.json(await getJobDetail(id), { status: 201 });
  } catch (error) {
    return fail(error);
  }
}
