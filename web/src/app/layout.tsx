import type { Metadata } from "next";
import "./globals.css";
import { Nav } from "@/components/Nav";

export const metadata: Metadata = {
  title: "agent·memory·benchmark — Panel de resultados",
  description:
    "Interfaz local para inspeccionar resultados y lanzar experimentos de la matriz de evaluación.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="es">
      <body className="min-h-screen bg-zinc-950 font-sans text-zinc-100 antialiased">
        <Nav />
        <main className="mx-auto w-full max-w-[1600px] px-4 py-6 sm:px-6">
          {children}
        </main>
      </body>
    </html>
  );
}
