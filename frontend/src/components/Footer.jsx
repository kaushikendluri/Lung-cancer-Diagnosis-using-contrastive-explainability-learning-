export default function Footer() {
  return (
    <footer className="border-t border-slate-200/70 bg-white/50 mt-12">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 flex flex-col sm:flex-row justify-between gap-3 text-sm text-slate-500">
        <p>
          © {new Date().getFullYear()} LungAI · Research prototype.{" "}
          <b className="text-slate-700">Not a medical device.</b>
        </p>
        <p>
          Built with PyTorch, FastAPI, and React · Inspired by{" "}
          <i>Lung Cancer Diagnosis using Contrastive Explainability Learning</i>.
        </p>
      </div>
    </footer>
  );
}
