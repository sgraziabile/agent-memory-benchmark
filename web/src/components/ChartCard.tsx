"use client";

import { useState } from "react";
import { cx } from "@/lib/format";

type Props = {
  title: string;
  caption?: string;
  className?: string;
  children: React.ReactNode;
};

/** Chart container with a fullscreen ("presentation") toggle. */
export function ChartCard({ title, caption, className, children }: Props) {
  const [full, setFull] = useState(false);
  return (
    <>
      <section
        className={cx(
          "flex flex-col rounded-xl border border-zinc-800 bg-zinc-900/40 p-4",
          full && "hidden",
          className,
        )}
      >
        <div className="mb-3 flex items-start justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">{title}</h3>
            {caption && (
              <p className="mt-0.5 text-[11px] leading-snug text-zinc-500">
                {caption}
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={() => setFull(true)}
            className="shrink-0 rounded-md border border-zinc-700 px-2 py-1 text-[11px] text-zinc-400 transition-colors hover:border-zinc-500 hover:text-zinc-200"
            title="Pantalla completa (para presentar)"
          >
            ⤢
          </button>
        </div>
        <div className="min-h-0 flex-1">{children}</div>
      </section>
      {full && (
        <div className="fixed inset-0 z-50 flex flex-col bg-zinc-950 p-4 sm:p-6">
          <div className="mb-3 flex items-start justify-between gap-4">
            <div>
              <h3 className="text-base font-semibold text-zinc-100">{title}</h3>
              {caption && (
                <p className="mt-0.5 text-xs text-zinc-500">{caption}</p>
              )}
            </div>
            <button
              type="button"
              onClick={() => setFull(false)}
              className="rounded-md border border-zinc-700 px-3 py-1.5 text-sm text-zinc-300 transition-colors hover:border-zinc-500"
            >
              Cerrar ✕
            </button>
          </div>
          <div className="min-h-0 flex-1 overflow-auto scroll-thin">{children}</div>
        </div>
      )}
    </>
  );
}
