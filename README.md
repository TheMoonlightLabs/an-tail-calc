# TailCalc — Latency, Throughput & Capacity Calculator

A self-contained Cloudflare Worker utility for modeling backend and distributed systems performance.

## Features
- **Little's Law & Cluster Sizing**: Computes in-flight concurrency ($L = \lambda W$), minimum and headroom-adjusted worker counts, saturation RPS, and total RSS memory footprint.
- **Fan-out Tail Latency**: Fits a log-normal latency distribution from single-hop p50/p95 and computes parallel fan-out p50, p95, p99, slow-call probability, and tail amplification.
- **Universal Scalability Law (USL)**: Models contention ($\alpha$) and coherency ($\beta$) limits with an interactive SVG throughput curve and retrograde peak detection.

## Endpoints
- `GET /` — Responsive dark/light web UI
- `GET /health` — Health check (`{"ok":true}`)
- `GET /api/presets` — Workload presets (V8 Log Engine, Edge API Gateway, LLM Swarm Router)
- `POST /api/calc` — Computes Little's Law, fan-out tail latency, and USL scaling curve