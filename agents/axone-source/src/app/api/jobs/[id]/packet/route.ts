import { NextResponse } from "next/server";
import { getJobDetail, runNextPacket } from "@/lib/engine";
import { fail } from "@/lib/http";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

/**
 * Une requête = un paquet de calcul, jamais davantage.
 * C'est la règle qui rend le découpage réel : entre deux appels, tout le
 * travail restant vit en mémoire longue et le serveur peut s'arrêter.
 */
export async function POST(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  try {
    const { id } = await params;
    const result = await runNextPacket(Number(id));
    return NextResponse.json({ ...result, detail: await getJobDetail(Number(id)) });
  } catch (error) {
    return fail(error, 500);
  }
}
