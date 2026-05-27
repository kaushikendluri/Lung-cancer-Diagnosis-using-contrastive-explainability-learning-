import { useState } from "react";
import { useDropzone } from "react-dropzone";
import {
  CloudUpload,
  Loader2,
  FileImage,
  X,
  Sparkles,
} from "lucide-react";
import { postPredict } from "../services/api";

const ACCEPTED = {
  "application/octet-stream": [".dcm", ".nii", ".gz"],
  "image/png": [".png"],
  "image/jpeg": [".jpg", ".jpeg"],
  "image/tiff": [".tif", ".tiff"],
  "application/zip": [".zip"],
};

export default function UploadPanel({ onResult, onLoading, loading, onError }) {
  const [file, setFile] = useState(null);
  const [progress, setProgress] = useState(0);

  const onDrop = (accepted) => {
    onError(null);
    if (accepted?.[0]) setFile(accepted[0]);
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    multiple: false,
    accept: ACCEPTED,
    disabled: loading,
  });

  const submit = async () => {
    if (!file) return;
    onError(null);
    onLoading(true);
    setProgress(0);
    try {
      const data = await postPredict(file, setProgress);
      onResult(data);
    } catch (err) {
      const msg =
        err?.response?.data?.detail ||
        err?.response?.data?.message ||
        err?.message ||
        "Inference failed.";
      onError(msg);
    } finally {
      onLoading(false);
      setProgress(0);
    }
  };

  return (
    <div className="card card-pad animate-slide-up">
      <div className="flex items-baseline justify-between gap-4">
        <div>
          <h3 className="heading-eyebrow">Step 1</h3>
          <h2 className="font-display text-2xl text-slate-900">Upload CT volume</h2>
        </div>
        {file && (
          <button
            onClick={() => setFile(null)}
            className="text-sm text-slate-500 hover:text-slate-800 inline-flex items-center gap-1"
            disabled={loading}
          >
            <X className="w-4 h-4" /> Clear
          </button>
        )}
      </div>

      <div
        {...getRootProps({
          className: `mt-4 border-2 border-dashed border-slate-300 rounded-xl
                      p-8 sm:p-10 text-center cursor-pointer transition
                      ${isDragActive ? "dropzone-active" : "hover:border-brand-400 hover:bg-brand-50/30"}`,
        })}
      >
        <input {...getInputProps()} />
        {file ? (
          <div className="flex flex-col items-center gap-2">
            <FileImage className="w-10 h-10 text-brand-600" />
            <p className="font-medium text-slate-800">{file.name}</p>
            <p className="text-sm text-slate-500">
              {(file.size / 1024 / 1024).toFixed(2)} MB · {file.type || "unknown"}
            </p>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-2">
            <CloudUpload className="w-10 h-10 text-brand-500" />
            <p className="text-slate-800 font-medium">
              {isDragActive ? "Drop the file here" : "Drag & drop a scan, or click to browse"}
            </p>
            <p className="text-sm text-slate-500">
              Supported: <code>.nii</code>, <code>.nii.gz</code>, <code>.dcm</code>,{" "}
              <code>.png</code>, <code>.jpg</code>, <code>.zip</code> (DICOM series / image stack)
            </p>
          </div>
        )}
      </div>

      <div className="mt-5 flex flex-col sm:flex-row sm:items-center gap-3 sm:justify-between">
        <div className="text-xs text-slate-500">
          Files are processed on your local backend. Outputs are stored under a
          per-case <code>artifact_id</code> and can be deleted from{" "}
          <code>data/outputs/</code>.
        </div>
        <button
          onClick={submit}
          disabled={!file || loading}
          className="btn-primary"
        >
          {loading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              {progress > 0 && progress < 100
                ? `Uploading ${progress}%…`
                : "Analyzing volume…"}
            </>
          ) : (
            <>
              <Sparkles className="w-4 h-4" /> Run diagnosis
            </>
          )}
        </button>
      </div>
    </div>
  );
}
