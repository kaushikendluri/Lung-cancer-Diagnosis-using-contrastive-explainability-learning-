import axios from "axios";

// In dev, Vite proxies /api to FastAPI on :8000. In a production build served
// by FastAPI itself (StaticFiles at /app), we point directly at the backend.
const inProduction = import.meta.env.PROD;
const baseURL = inProduction ? "" : "/api";

export const api = axios.create({
  baseURL,
  timeout: 120000,
});

export async function getHealth() {
  const { data } = await api.get("/health");
  return data;
}

export async function getModelInfo() {
  const { data } = await api.get("/model/info");
  return data;
}

export async function postPredict(file, onProgress) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post("/predict", form, {
    headers: { "Content-Type": "multipart/form-data" },
    onUploadProgress: (evt) => {
      if (onProgress && evt.total) {
        onProgress(Math.round((evt.loaded / evt.total) * 100));
      }
    },
  });
  return data;
}

export function reportUrl(artifactId) {
  return `${baseURL}/artifacts/${artifactId}/report`;
}

export function imageUrl(artifactId, name) {
  return `${baseURL}/artifacts/${artifactId}/image/${name}`;
}
