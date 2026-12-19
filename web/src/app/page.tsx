import Link from "next/link";
import { RunList } from "@/components/RunList";
import { listScenarioRunIndex } from "@/lib/runs";
import { queryScenarioGroups } from "@/lib/run-query";

export const dynamic = "force-dynamic";

export default function HomePage() {
  const initial = queryScenarioGroups(listScenarioRunIndex(), { page: 0 });
  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-100">
            Corridas por escenario
          </h1>
          <p className="mt-1 max-w-3xl text-xs text-zinc-500">
            Los escenarios se listan colapsados: hacé click en uno para expandirlo y ver sus
            corridas (directorios de{" "}
            <code className="rounded bg-zinc-900 px-1 py-0.5">
              outputs/runs/&lt;timestamp&gt;
            </code>
            ) con las métricas de ese escenario en esa corrida. Podés buscar un escenario,
            filtrar por nivel, ordenar las corridas dentro de cada panel y cargar más escenarios
            al hacer scroll. Seleccioná corridas para compararlas con merge newest-wins, o abrí
            el escenario con el filtro ya aplicado.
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
