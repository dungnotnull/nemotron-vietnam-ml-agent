# Docker deployment

The repository ships a slim, non-root Python 3.12 image and a
`docker-compose.yml` with three profiles:

- **CPU** (default): just the agent.
- **gpu**: same image with the NVIDIA container runtime.
- **ollama**: sidecar Ollama for privacy mode.

## Quick start (CPU)

```bash
cp config/.env.example .env   # edit secrets
docker compose -f docker/docker-compose.yml up --build
```

The agent listens on `0.0.0.0:8006`. The healthcheck polls `/health`
every 30 s.

## GPU profile

Requires the
[NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
docker compose -f docker/docker-compose.yml --profile gpu up --build
```

The compose file requests one GPU; tweak `count` for multi-GPU hosts.

## Privacy-mode deployment

```bash
PRIVACY_MODE=true \
docker compose -f docker/docker-compose.yml --profile ollama up --build
```

The agent routes every LLM call to the Ollama sidecar; no persona
data leaves the host network.

## Persistent volumes

| Volume                  | Mount            | Purpose                          |
|-------------------------|------------------|----------------------------------|
| `nemotron_models`       | `/app/models`    | HuggingFace model cache.         |
| `nemotron_data`         | `/app/data`      | SQLite database + dataset cache. |
| `nemotron_ollama_models`| `/root/.ollama`  | Ollama model storage (sidecar).  |

## Health checks and rolling deploys

```bash
# Wait until the new container is ready
curl --retry 10 --retry-delay 5 --retry-connrefused \
     http://localhost:8006/ready
```

The image's `HEALTHCHECK` and the compose-level `healthcheck` both
point at `/health`. For load-balanced deploys prefer `/ready`, which
also validates SQLite connectivity.

## Kubernetes

There is no Helm chart in this repository yet, but the image is
designed for it:

- Listens on `$PORT` (default 8006).
- Runs as uid 1000 (`agentuser`).
- Honors `LOG_JSON=true` for structured logs to stdout.
- `/metrics` is Prometheus-compatible; pair with the
  `fastapi`-style ServiceMonitor.

A minimal Pod spec is sketched in
[`docs/deployment-k8s.yaml`](https://github.com/nemotron-vietnam/nemotron-vietnam-ml/blob/main/docs/deployment-k8s.yaml).

## Building locally without compose

```bash
docker build -f docker/Dockerfile -t nemotron-vietnam-ml:dev .
docker run --rm -p 8006:8006 \
  -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY \
  -v $(pwd)/data:/app/data \
  nemotron-vietnam-ml:dev
```
