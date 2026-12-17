import Link from "next/link";
import { RunList } from "@/components/RunList";
import { listScenarioRunIndex } from "@/lib/runs";
import { queryScenarioRunIndex } from "@/lib/run-query";

export const dynamic = "force-dynamic";

export default function HomePage() {
  const initial = queryScenarioRunIndex(listScenarioRunIndex(), {
    page: 0,
    sort: "date_desc",
  });
  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-100">
            Corridas por escenario
          </h1>
          <p className="mt-1 max-w-3xl text-xs text-zinc-500">
            Las corridas se agrupan por <strong className="text-zinc-400">escenario</strong>:
            cada grupo lista los directorios de{" "}
            <code className="rounded bg-zinc-900 px-1 py-0.5">
              outputs/runs/&lt;timestamp&gt;
            </code>{" "}
            que corrieron ese escenario, con sus métricas dentro de esa corrida. Podés buscar
            un escenario, filtrar por nivel, ordenar dentro de cada grupo y cargar más páginas
            al hacer scroll. Seleccioná corridas de un grupo para compararlas con merge
            newest-wins, o abrí el escenario con el filtro ya aplicado.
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
