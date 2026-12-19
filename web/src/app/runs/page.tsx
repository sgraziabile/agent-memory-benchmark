import { redirect } from "next/navigation";

/** `/runs` is not a page of its own: the scenario-grouped run list lives at `/`. */
export default function RunsIndexPage() {
  redirect("/");
}