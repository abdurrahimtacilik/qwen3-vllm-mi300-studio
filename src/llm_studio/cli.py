"""Command-line interface for Qwen3 vLLM Inference Studio."""

import argparse
import sys

from llm_studio.config import ModelConfig, SamplingConfig
from llm_studio.engine import VLLMEngine
from llm_studio.memory import ConversationMemory
from llm_studio.prompts import get_prompt, list_prompts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-studio",
        description="Interactive CLI for Qwen3 vLLM Inference Studio.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override model name (defaults to MODEL_NAME env or config).",
    )
    parser.add_argument(
        "--prompt",
        default="default",
        help=f"System prompt preset ({', '.join(list_prompts())}).",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate memory & payload flow without loading vLLM/GPU.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    base_model = ModelConfig.from_env()
    model_cfg = ModelConfig(
        model_name=args.model or base_model.model_name,
        dtype=base_model.dtype,
        tensor_parallel_size=base_model.tensor_parallel_size,
        gpu_memory_utilization=base_model.gpu_memory_utilization,
        max_model_len=base_model.max_model_len,
    )

    base_sampling = SamplingConfig.from_env()
    sampling_cfg = SamplingConfig(
        temperature=args.temperature if args.temperature is not None else base_sampling.temperature,
        max_tokens=args.max_tokens if args.max_tokens is not None else base_sampling.max_tokens,
        top_p=args.top_p if args.top_p is not None else base_sampling.top_p,
    )

    system_prompt = get_prompt(args.prompt)
    memory = ConversationMemory(system_prompt=system_prompt, max_turns=args.max_turns)

    engine = VLLMEngine(model_cfg)
    if not args.dry_run:
        engine.load()

    print(f"Model: {model_cfg.model_name} | Prompt: {args.prompt} | Type 'exit' to quit.")

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return 0
        if user_text.lower() == "/reset":
            memory.clear()
            print("Conversation memory cleared.")
            continue

        memory.add_user(user_text)
        payload = memory.to_payload()

        if args.dry_run:
            print(f"[dry-run] payload messages={len(payload)}, turns={memory.turn_count()}")
            memory.add_assistant("(dry-run response)")
            continue

        result = engine.chat(payload, sampling_cfg)
        memory.add_assistant(result.text)
        print(f"Assistant ({result.latency_s:.2f}s): {result.text}\n")


if __name__ == "__main__":
    sys.exit(main())