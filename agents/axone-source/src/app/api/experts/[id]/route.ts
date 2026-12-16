import { NextResponse } from "next/server";
import { getExpertDetail, rollbackExpert } from "@/lib/engine";
import { fail } from "@/lib/http";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

export async function GET(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  try {
    const { id } = await params;
    const detail = await getExpertDetail(id);
    if (!detail) return NextResponse.json({ error: "Expert introuvable." }, { status: 404 });
    return NextResponse.json(detail);
  } catch (error) {
    return fail(error, 500);
  }
}

export async function POST(request: Request, { params }: { params: Promise<{ id: string }> }) {
  try {
    const { id } = await params;
    const body = await request.json();
    if (body.action !== "restaurer") throw new Error("Action inconnue.");
    return NextResponse.json(await rollbackExpert(id, Number(body.versionId)));
  } catch (error) {
    return fail(error);
  }
}
