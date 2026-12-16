import { exportModel } from "@/lib/engine";
import { fail } from "@/lib/http";

export const dynamic = "force-dynamic";
export const maxDuration = 300;

export async function GET() {
  try {
    const model = await exportModel();
    return new Response(JSON.stringify(model), {
      headers: {
        "Content-Type": "application/json",
        "Content-Disposition": 'attachment; filename="axone-poids.json"',
      },
    });
  } catch (error) {
    return fail(error, 500);
  }
}
