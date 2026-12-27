# Qwen3 vLLM Inference Studio (AMD MI300)

End-to-end LLM inference exploration and modular chat wrapper built on **vLLM** and **`Qwen/Qwen3-4B-Instruct-2507`**, benchmarked on an **AMD Instinct MI300 GPU (192 GB HBM)** via AMD Developer Cloud.

## Key Engineering Highlights
- **Hardware-Aware Serving:** Documented `bfloat16` initialization, `torch.compile` warmup, and KV-cache allocation (~167.15 GiB available on single-GPU setup).
- **Observability Notes:** Captured ROCm attention backend behavior (fallback to Triton paged attention in the tested runtime).
- **Behavior & Sampling Controls:** Side-by-side comparison of `temperature`, `top_p`, and `max_tokens`, plus persona/system-prompt steering.
- **Refactored Architecture:** Separated memory management, engine calls, and UI from the raw notebook workflow.

## Telemetry Snapshot (Single-Run Reference)
| Metric | Observed Value | Notes |
| :--- | :--- | :--- |
| Model | `Qwen/Qwen3-4B-Instruct-2507` | Checkpoint ~7.49 GiB |
| Precision | `bfloat16` | Tensor parallel size = 1 |
| Engine Init + Warmup | ~37.1 s | Includes `torch.compile` (~12.5 s) |
| KV Cache Capacity | 1,217,136 tokens | Max concurrency @ 262k ctx: 4.64x |

## Quickstart
```bash
pip install -e ".[dev]"
pytest
```

## Limitations & Next Steps
- Replace notebook `ipywidgets` prototype with streaming API / Gradio + token-budget truncation.
- Add automated throughput/TTFT latency benchmarks across concurrency levels.
