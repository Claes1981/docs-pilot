# Corpus attribution

The documents in this folder are the DocsPilot retrieval corpus. They are
copies of publicly available documentation, fetched on 2026-12-25 with
`dev/fetch-corpus.py` (YAML front matter and Hugo shortcodes stripped).
The corpus is a snapshot; re-running the fetch script refreshes it.

## Docker documentation — Apache License 2.0

Source: [docker/docs](https://github.com/docker/docs) (content/manuals/…),
rendered site: https://docs.docker.com

- `docker-engine.md` — Docker Engine
- `docker-networking.md` — Networking overview
- `docker-storage.md` — Storage overview
- `docker-volumes.md` — Volumes
- `docker-bind-mounts.md` — Bind mounts
- `docker-compose-getting-started.md` — Compose getting started
- `docker-running-containers.md` — Running containers (plain `.md` served by docs.docker.com)
- `docker-what-is-a-container.md` — What is a container? (Docker Learn; converted from HTML)

## Kubernetes documentation — CC BY 4.0

Source: [kubernetes/website](https://github.com/kubernetes/website)
(content/en/docs/concepts/…), rendered site: https://kubernetes.io

- `k8s-what-is-kubernetes.md` — What is Kubernetes?
- `k8s-architecture.md` — Kubernetes Architecture
- `k8s-workloads.md` — Workloads
- `k8s-pods.md` — Pods
- `k8s-managing-workloads.md` — Managing Workloads
- `k8s-deployments.md` — Deployments
- `k8s-services.md` — Services
- `k8s-configmaps.md` — ConfigMaps
- `k8s-secrets.md` — Secrets
- `k8s-volumes.md` — Volumes
- `k8s-persistent-volumes.md` — Persistent Volumes

Kubernetes documentation is © The Kubernetes Authors and licensed under
Creative Commons Attribution 4.0 International
(https://creativecommons.org/licenses/by/4.0/). Attribution is retained
here; the documents themselves keep their original wording.
