# Deployment

Three target environments are documented here: **local dev**, **single-host Docker**,
and **GPU production**.

## 1. Local dev (no Docker)

Two terminals.

```bash
# Terminal A — backend
cd backend
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app.ml.training.train --config ../configs/train.yaml --quick   # one-time
uvicorn app.main:app --reload --port 8000
```

```bash
# Terminal B — frontend
cd frontend
npm install
npm run dev          # serves on :5173, proxies /api → :8000
```

Open <http://localhost:5173>.

## 2. Single-host Docker

```bash
docker compose up --build
```

* `docker-compose.yml` builds a single image that contains the FastAPI backend
  *and* the built React frontend (served via FastAPI's `StaticFiles` at `/app`).
* Persistent volumes are mounted at `data/checkpoints`, `data/raw`,
  `data/uploads`, `data/outputs`. Killing the container does not lose state.
* Default port: `8000`. Frontend at <http://localhost:8000/app/>.

To run with a GPU:

```bash
# Make sure NVIDIA Container Toolkit is installed:
#   https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/

docker compose --profile gpu up --build
```

(The `gpu` profile in `docker-compose.yml` adds `deploy.resources.reservations.devices`
configuration.)

## 3. Production (GPU host, behind NGINX)

```bash
# On the host
sudo mkdir -p /srv/lungai
cd /srv/lungai
git clone <your-fork> .
docker compose --profile gpu up -d --build
```

NGINX in front, terminating TLS:

```nginx
upstream lungai_backend {
  server 127.0.0.1:8000;
}

server {
  listen 443 ssl http2;
  server_name lungai.example.com;

  ssl_certificate     /etc/letsencrypt/live/lungai.example.com/fullchain.pem;
  ssl_certificate_key /etc/letsencrypt/live/lungai.example.com/privkey.pem;

  client_max_body_size 250m;          # > LUNGAI_MAX_UPLOAD_MB
  proxy_read_timeout   120s;          # CT inference can take a few seconds

  # Frontend (built into the backend image)
  location / {
    proxy_pass http://lungai_backend/app/;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
  }

  # API
  location ~ ^/(predict|health|model|artifacts|docs|openapi.json) {
    proxy_pass http://lungai_backend;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
  }
}
```

## 4. Environment variables

Set these in your `.env` (loaded automatically) or in your orchestrator:

```bash
LUNGAI_DEBUG=false
LUNGAI_CORS_ORIGINS=["https://lungai.example.com"]
LUNGAI_MAX_UPLOAD_MB=200
LUNGAI_UPLOAD_DIR=/srv/lungai/data/uploads
LUNGAI_OUTPUT_DIR=/srv/lungai/data/outputs
LUNGAI_CHECKPOINT_DIR=/srv/lungai/data/checkpoints
```

If you train on a different machine and want production to load that checkpoint,
just drop `best.pt` into `LUNGAI_CHECKPOINT_DIR` and restart the service — the
inference pipeline picks up its training-time `image_size` and `class_names`
from the checkpoint's embedded config (see `inference/pipeline.py::_load_model`).

## 5. Health, metrics, logs

* **Health probe**: `GET /health` returns 200 once the model is loaded. Wire
  this into your load balancer's readiness check.
* **Logs**: stdout (loguru) + rotating `data/checkpoints/lungai.log`. Pipe
  stdout into your existing log aggregator.
* **Metrics**: not in scope here. The natural extension is to add the
  `prometheus-fastapi-instrumentator` package — three lines in `main.py` and
  you get standard latency/error histograms.

## 6. Scaling notes

* Inference is **embarrassingly parallel** across requests. Run as many uvicorn
  workers as your GPU memory permits (the singleton is per-process, so you'll
  load the model in each worker). For multi-GPU, use one uvicorn process per
  GPU and pin `CUDA_VISIBLE_DEVICES`.
* Filesystem state is the only shared resource. Either point all replicas at a
  shared volume (NFS / EBS / etc.) or back the artifact directory by S3-like
  object storage via a thin wrapper around `app.utils.storage`.

## 7. Hardening checklist

Before exposing publicly:

- [ ] Restrict `LUNGAI_CORS_ORIGINS` to your real frontend origin(s).
- [ ] Run behind HTTPS (LetsEncrypt is fine).
- [ ] Add basic-auth / OIDC at the NGINX layer.
- [ ] Set a non-root user in the Dockerfile (already done).
- [ ] Periodically clean `data/uploads` and `data/outputs` — they grow with
      every request. A cron job calling `app.utils.storage.cleanup_artifact()`
      for artifacts older than N days is the simplest fix.
- [ ] **Add a clinical-use disclaimer** at the frontend route level. The footer
      already carries one; verify your hosting context doesn't strip it.
