import Link from "next/link";
import { RunList } from "@/components/RunList";
import { listRunIndex } from "@/lib/runs";
import { queryRunIndex } from "@/lib/run-query";

export const dynamic = "force-dynamic";

export default function HomePage() {
  const index = listRunIndex();
  const initial = queryRunIndex(index, { page: 0, sort: "date_desc" });
  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-100">
            Corridas del benchmark
          </h1>
          <p className="mt-1 max-w-3xl text-xs text-zinc-500">
            Cada fila es un directorio de{" "}
            <code className="rounded bg-zinc-900 px-1 py-0.5">
              outputs/runs/&lt;timestamp&gt;
            </code>{" "}
            (una invocación de{" "}
            <code className="rounded bg-zinc-900 px-1 py-0.5">run.py</code>).
            Se cargan de a páginas al hacer scroll; podés filtrar por nivel y
            ordenar la tabla. Seleccioná varias corridas para comparar con merge
            newest-wins por identidad, o abrí una para ver métricas, gráficos y
            el detalle de turnos fallidos.
          </p>
        </div>
        <Link
          href="/experiment"
          className="rounded-md bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
        >
          + Nueva corrida
        </Link>
      </header>
      <RunList initial={initial} />
    </div>
  );
}
