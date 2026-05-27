import { Activity } from "lucide-react";

export default function Header({ health }) {
  const ok = health?.status === "ok" && health?.model_loaded;
  return (
    <header className="sticky top-0 z-30 backdrop-blur bg-white/60 border-b border-slate-200/70">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <LogoMark />
          <div>
            <h1 className="font-display text-xl text-slate-900 leading-none">
              LungAI
            </h1>
            <p className="text-xs text-slate-500 -mt-0.5">
              Contrastive Explainability for Thoracic CT
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3 text-sm">
          <span
            className={`pill ${
              ok
                ? "bg-emerald-50 text-emerald-700"
                : health
                ? "bg-amber-50 text-amber-700"
                : "bg-slate-100 text-slate-600"
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                ok ? "bg-emerald-500" : health ? "bg-amber-500" : "bg-slate-400"
              } animate-pulse-slow`}
            />
            {ok
              ? `Online · ${health.device.toUpperCase()}`
              : health
              ? "Model not loaded"
              : "Connecting…"}
          </span>
          <span className="hidden md:inline pill bg-brand-50 text-brand-700">
            <Activity className="w-3 h-3" /> v{health?.version || "1.0.0"}
          </span>
        </div>
      </div>
    </header>
  );
}

function LogoMark() {
  return (
    <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-brand-500 to-brand-900 grid place-items-center shadow-glow">
      <svg viewBox="0 0 32 32" className="w-6 h-6 text-white">
        <path
          d="M11 8c-2 1-3 4-3 9 0 4 2 7 4 7 1 0 2-1 2-3v-13M21 8c2 1 3 4 3 9 0 4-2 7-4 7-1 0-2-1-2-3v-13M16 7v18"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          fill="none"
        />
      </svg>
    </div>
  );
}
