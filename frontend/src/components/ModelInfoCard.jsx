import { BrainCircuit } from "lucide-react";

export default function ModelInfoCard({ modelInfo, health }) {
  return (
    <div className="card card-pad">
      <div className="flex items-center gap-2 mb-3">
        <div className="w-8 h-8 rounded-lg bg-brand-100 text-brand-700 grid place-items-center">
          <BrainCircuit className="w-5 h-5" />
        </div>
        <div>
          <p className="heading-eyebrow">Model</p>
          <p className="font-display text-lg leading-tight">LungNet</p>
        </div>
      </div>

      {!modelInfo ? (
        <div className="text-sm text-slate-500">
          {health?.model_loaded === false
            ? "No checkpoint found. Run `python -m app.ml.training.train --quick` to bootstrap one."
            : "Loading…"}
        </div>
      ) : (
        <div className="space-y-2 text-sm">
          <Row label="Architecture" value={modelInfo.architecture} mono />
          <Row label="Parameters" value={fmt(modelInfo.num_parameters)} />
          <Row label="Feature dim" value={modelInfo.feature_dim} />
          <Row label="Input shape" value={`(${modelInfo.input_shape.join(", ")})`} mono />
          <Row label="Classes" value={modelInfo.classes.join(" · ")} />
          <Row label="Device" value={health?.device?.toUpperCase() || "—"} />
        </div>
      )}
    </div>
  );
}

function Row({ label, value, mono }) {
  return (
    <div className="grid grid-cols-3 gap-2">
      <dt className="text-xs uppercase tracking-wide text-slate-500 col-span-1">{label}</dt>
      <dd className={`col-span-2 text-slate-800 ${mono ? "font-mono text-xs" : ""}`}>{value}</dd>
    </div>
  );
}

function fmt(n) {
  if (!Number.isFinite(n)) return "—";
  if (n > 1e6) return `${(n / 1e6).toFixed(2)} M`;
  if (n > 1e3) return `${(n / 1e3).toFixed(1)} K`;
  return String(n);
}
