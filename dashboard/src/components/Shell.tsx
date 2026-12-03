import { NavLink } from "react-router-dom";
import type { ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { scopeApi } from "@/scope/api";
import { setTheme, useTheme } from "@/lib/theme";

/** App frame: a thin masthead with the two places in the instrument. */
export function Shell({ children }: { children: ReactNode }) {
  return (
    <div className="h-screen grid grid-rows-[2.75rem_minmax(0,1fr)] bg-ink-950 text-ink-100">
      <Masthead />
      <main className="relative flex flex-col min-h-0 overflow-hidden">{children}</main>
    </div>
  );
}

function Masthead() {
  return (
    <header className="flex items-center gap-7 px-5 border-b border-ink-800">
      <NavLink to="/" className="flex items-baseline gap-2 group" aria-label="Xenon home">
        <span className="relative w-2.5 h-2.5 rounded-full bg-pos translate-y-[1px]" />
        <span className="font-serif text-[1.18rem] leading-none tracking-[-0.01em] text-ink-50">Xenon</span>
      </NavLink>
      <nav className="flex items-center gap-5 h-full">
        <Place to="/runs" label="Runs" />
        <Place to="/scope" label="Scope" />
      </nav>
      <div className="ml-auto flex items-center gap-4">
        <LiveChip />
        <ThemeSwitch />
      </div>
    </header>
  );
}

function Place({ to, label }: { to: string; label: string }) {
  return (
    <NavLink
      to={to}
      className={({ isActive }) =>
        clsx(
          "relative h-full flex items-center text-[0.84rem] font-medium transition-colors",
          isActive ? "text-ink-50" : "text-ink-500 hover:text-ink-200",
          isActive && "after:absolute after:left-0 after:right-0 after:-bottom-px after:h-px after:bg-ink-50",
        )
      }
    >
      {label}
    </NavLink>
  );
}

/** The loaded model, visible from every page. */
function LiveChip() {
  const { data } = useQuery({
    queryKey: ["live-status"],
    queryFn: scopeApi.status,
    refetchInterval: (query) => (query.state.data?.state === "loading" ? 1000 : 6000),
    retry: false,
  });
  if (!data || data.state === "idle") return null;
  const name = (data.model?.model_id ?? data.target?.id ?? "").split("/").pop();
  return (
    <NavLink to="/scope" className="flex items-center gap-2 text-[0.76rem] text-ink-400 hover:text-ink-50 transition-colors">
      <span
        className={clsx(
          "dot",
          data.state === "ready" && "bg-status-ok",
          data.state === "loading" && "bg-live animate-breathe",
          data.state === "error" && "bg-status-fail",
        )}
      />
      <span className="num">{name}</span>
      <span className="text-ink-500">
        {data.state === "loading" ? `loading ${Math.round(data.elapsed_seconds ?? 0)}s` : data.state === "ready" ? data.model?.device : "failed"}
      </span>
    </NavLink>
  );
}

function ThemeSwitch() {
  const theme = useTheme();
  const next = theme === "paper" ? "sumi" : "paper";
  return (
    <button
      type="button"
      onClick={() => setTheme(next)}
      title={`Switch to ${next === "sumi" ? "dark" : "light"} theme`}
      aria-label={`Switch to ${next === "sumi" ? "dark" : "light"} theme`}
      className="w-6 h-6 grid place-items-center rounded-full text-ink-400 hover:text-ink-50 transition-colors"
    >
      <svg viewBox="0 0 16 16" className="w-[15px] h-[15px]" aria-hidden>
        <circle cx="8" cy="8" r="6.25" fill="none" stroke="currentColor" strokeWidth="1.2" />
        <path d="M8 1.75a6.25 6.25 0 0 1 0 12.5z" fill="currentColor" />
      </svg>
    </button>
  );
}
