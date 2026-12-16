import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export function fail(error: unknown, status = 400) {
  const message = error instanceof Error ? error.message : "Erreur inattendue.";
  console.error(error);
  return NextResponse.json({ error: message }, { status });
}
