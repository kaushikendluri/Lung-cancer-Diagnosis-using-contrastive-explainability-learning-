import { useEffect, useState } from "react";
import { Activity, Cpu, Github, ShieldCheck } from "lucide-react";

import Header from "./components/Header";
import Hero from "./components/Hero";
import UploadPanel from "./components/UploadPanel";
import ResultPanel from "./components/ResultPanel";
import ModelInfoCard from "./components/ModelInfoCard";
import Footer from "./components/Footer";
import { getHealth, getModelInfo } from "./services/api";

export default function App() {
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Initial probes
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const h = await getHealth();
        if (!cancelled) setHealth(h);
        if (h?.model_loaded) {
          const m = await getModelInfo();
          if (!cancelled) setModelInfo(m);
        }
      } catch (e) {
        if (!cancelled) setError("Backend not reachable. Is FastAPI running on :8000?");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="min-h-screen flex flex-col">
      <Header health={health} />
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 space-y-8">
        {!prediction && <Hero health={health} />}

        <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2">
            <UploadPanel
              onResult={setPrediction}
              onLoading={setLoading}
              loading={loading}
              onError={setError}
            />
          </div>
          <div className="space-y-6">
            <ModelInfoCard modelInfo={modelInfo} health={health} />
            <FeatureCard />
          </div>
        </section>

        {error && (
          <div className="card card-pad border-red-200 bg-red-50/80 text-red-800 animate-fade-in">
            <p className="font-medium">Something went wrong</p>
            <p className="text-sm mt-1">{error}</p>
          </div>
        )}

        {prediction && <ResultPanel result={prediction} onReset={() => setPrediction(null)} />}
      </main>
      <Footer />
    </div>
  );
}

function FeatureCard() {
  return (
    <div className="card card-pad">
      <h3 className="heading-eyebrow">Why this is different</h3>
      <ul className="mt-3 space-y-3 text-sm text-slate-700">
        <li className="flex gap-3">
          <Activity className="w-5 h-5 text-brand-600 flex-shrink-0" />
          <span>
            <b>Volumetric.</b> 3D CNN with residual blocks captures inter-slice
            structure radiologists rely on, not just 2D slices.
          </span>
        </li>
        <li className="flex gap-3">
          <Cpu className="w-5 h-5 text-brand-600 flex-shrink-0" />
          <span>
            <b>Global context attention.</b> A transformer block over volumetric
            tokens models long-range dependencies across the lung field.
          </span>
        </li>
        <li className="flex gap-3">
          <ShieldCheck className="w-5 h-5 text-brand-600 flex-shrink-0" />
          <span>
            <b>Stable explanations.</b> Structural saliency-consistency loss
            keeps Grad-CAM maps aligned across augmentations &mdash; not just a
            post-hoc visualization.
          </span>
        </li>
      </ul>
    </div>
  );
}
