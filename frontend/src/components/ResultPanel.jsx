import { useMemo } from "react";
import {
  Download,
  RotateCcw,
  Clock,
  Layers,
  Target,
  ScanEye,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { imageUrl, reportUrl } from "../services/api";

const CLASS_STYLES = {
  normal: {
    label: "Normal",
    color: "#16a34a",
    bg: "bg-emerald-50",
    text: "text-emerald-700",
    desc: "No malignancy or suspicious nodules detected in attended regions.",
  },
  benign: {
    label: "Benign",
    color: "#f59e0b",
    bg: "bg-amber-50",
    text: "text-amber-700",
    desc: "Likely non-cancerous abnormality. Recommend follow-up imaging.",
  },
  malignant: {
    label: "Malignant",
    color: "#dc2626",
    bg: "bg-red-50",
    text: "text-red-700",
    desc: "Suspicious for malignancy. Urgent clinical correlation required.",
  },
};

export default function ResultPanel({ result, onReset }) {
  const cls = CLASS_STYLES[result.predicted_class] || CLASS_STYLES.normal;

  const chartData = useMemo(
    () =>
      Object.entries(result.probabilities).map(([k, v]) => ({
        name: k,
        prob: +(v * 100).toFixed(2),
        fill: CLASS_STYLES[k]?.color || "#0ea5e9",
      })),
    [result.probabilities]
  );

  const { artifact_id } = result;

  return (
    <section className="space-y-6 animate-slide-up">
      <div className="flex items-baseline justify-between gap-4 flex-wrap">
        <div>
          <h3 className="heading-eyebrow">Step 2</h3>
          <h2 className="font-display text-2xl text-slate-900">Diagnostic result</h2>
          <p className="text-sm text-slate-500 mt-1">
            Case <code>{result.case_id}</code> · Artifact <code>{artifact_id}</code>
          </p>
        </div>
        <div className="flex gap-2">
          <a
            href={reportUrl(artifact_id)}
            target="_blank"
            rel="noreferrer"
            className="btn-primary"
          >
            <Download className="w-4 h-4" /> Download report
          </a>
          <button onClick={onReset} className="btn-ghost">
            <RotateCcw className="w-4 h-4" /> New scan
          </button>
        </div>
      </div>

      {/* Top stats */}
      <div className={`card card-pad border-l-4`} style={{ borderLeftColor: cls.color }}>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
          <div className="md:col-span-2">
            <p className="heading-eyebrow">Prediction</p>
            <p className={`text-4xl font-display ${cls.text} mt-1`}>{cls.label}</p>
            <p className="text-sm text-slate-600 mt-2">{cls.desc}</p>
          </div>
          <Stat icon={<Target className="w-4 h-4" />} label="Confidence" value={`${(result.confidence * 100).toFixed(1)}%`} />
          <Stat icon={<Clock className="w-4 h-4" />} label="Inference" value={`${result.inference_ms.toFixed(0)} ms`} />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Probabilities chart */}
        <div className="card card-pad">
          <h4 className="font-display text-lg text-slate-900">Class probabilities</h4>
          <p className="text-xs text-slate-500 mb-4">Softmax over the classifier head.</p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} barCategoryGap="30%">
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                <YAxis unit="%" tick={{ fontSize: 12 }} domain={[0, 100]} />
                <Tooltip
                  cursor={{ fill: "rgba(56,189,248,.08)" }}
                  formatter={(v) => [`${v}%`, "Probability"]}
                />
                <Bar dataKey="prob" radius={[6, 6, 0, 0]}>
                  {chartData.map((entry, i) => (
                    <Cell key={i} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Volume info + explainability metadata */}
        <div className="card card-pad lg:col-span-2">
          <h4 className="font-display text-lg text-slate-900">Volume & explanation</h4>
          <p className="text-xs text-slate-500 mb-4">
            How the input was processed and where the model focused.
          </p>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <SubStat icon={<Layers className="w-4 h-4" />} label="Slices" value={result.num_slices} />
            <SubStat icon={<ScanEye className="w-4 h-4" />} label="Target slice" value={`z=${result.target_slice_index}`} />
            <SubStat label="Method" value={result.explainability?.method || "Grad-CAM-3D"} />
            <SubStat label="Target layer" value={result.explainability?.target_layer || "layer4"} />
          </div>
          {Object.keys(result.metrics || {}).length > 0 && (
            <div className="mt-4 pt-4 border-t border-slate-100">
              <p className="heading-eyebrow mb-2">Explanation quality vs. ground-truth mask</p>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {Object.entries(result.metrics).map(([k, v]) => (
                  <SubStat key={k} label={k.toUpperCase()} value={Number(v).toFixed(3)} />
                ))}
              </div>
            </div>
          )}
          {result.explainability?.consistency_learning && (
            <p className="mt-4 text-xs text-slate-500">
              Trained with <b>{result.explainability.consistency_learning}</b> — the
              saliency map is regularized to remain stable under data augmentation.
            </p>
          )}
        </div>
      </div>

      {/* Visualizations */}
      <div className="card card-pad">
        <div className="flex items-baseline justify-between gap-4 flex-wrap mb-4">
          <div>
            <h4 className="font-display text-lg text-slate-900">Visual explanations</h4>
            <p className="text-xs text-slate-500">
              Heatmap intensity indicates regions that contributed most to the prediction.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <ImageTile
            title="Original (central slice)"
            src={imageUrl(artifact_id, "original_central")}
          />
          <ImageTile
            title="Heatmap (Grad-CAM)"
            src={imageUrl(artifact_id, "heatmap_central")}
          />
          <ImageTile
            title="Overlay"
            src={imageUrl(artifact_id, "cam_central")}
          />
        </div>

        <div className="mt-6">
          <p className="heading-eyebrow mb-2">Axial montage</p>
          <img
            className="scan w-full rounded-xl border border-slate-200 bg-white"
            src={imageUrl(artifact_id, "montage")}
            alt="Axial montage"
          />
        </div>
      </div>
    </section>
  );
}

function Stat({ icon, label, value }) {
  return (
    <div>
      <p className="heading-eyebrow flex items-center gap-1">{icon} {label}</p>
      <p className="font-display text-2xl text-slate-900 mt-1">{value}</p>
    </div>
  );
}

function SubStat({ icon, label, value }) {
  return (
    <div className="rounded-lg bg-slate-50 px-3 py-2">
      <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold flex items-center gap-1">
        {icon} {label}
      </p>
      <p className="text-sm font-mono text-slate-900 mt-0.5 truncate">{value}</p>
    </div>
  );
}

function ImageTile({ title, src }) {
  return (
    <figure className="rounded-xl border border-slate-200 overflow-hidden bg-white">
      <img src={src} alt={title} className="scan w-full block aspect-square object-contain bg-slate-900" />
      <figcaption className="px-3 py-2 text-xs text-slate-600">{title}</figcaption>
    </figure>
  );
}
