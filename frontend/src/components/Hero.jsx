import { Sparkles } from "lucide-react";

export default function Hero() {
  return (
    <section className="relative animate-fade-in">
      <div className="card card-pad sm:p-10 overflow-hidden relative">
        <div className="absolute -top-24 -right-24 w-72 h-72 rounded-full bg-brand-200/40 blur-3xl pointer-events-none" />
        <div className="absolute -bottom-32 -left-20 w-72 h-72 rounded-full bg-emerald-200/30 blur-3xl pointer-events-none" />

        <div className="relative max-w-3xl">
          <span className="pill bg-brand-100 text-brand-800 mb-3">
            <Sparkles className="w-3 h-3" /> Research prototype · Not a medical device
          </span>
          <h2 className="font-display text-3xl sm:text-4xl text-slate-900 leading-tight">
            Explainable lung cancer diagnosis from <span className="text-brand-700">CT scans</span>.
          </h2>
          <p className="mt-3 text-slate-600 text-base sm:text-lg leading-relaxed">
            Upload a thoracic CT volume — DICOM series, NIfTI, or image stack —
            and LungAI classifies it as <b>normal</b>, <b>benign</b>, or{" "}
            <b>malignant</b>, with a stable Grad-CAM overlay that shows which
            anatomical regions drove the decision.
          </p>
          <div className="mt-5 flex flex-wrap gap-3 text-sm text-slate-700">
            <span className="pill bg-slate-100">3D ResNet backbone</span>
            <span className="pill bg-slate-100">Global Context Attention</span>
            <span className="pill bg-slate-100">SimCLR + Saliency Consistency</span>
            <span className="pill bg-slate-100">Dice / IoU eval</span>
          </div>
        </div>
      </div>
    </section>
  );
}
