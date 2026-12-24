import time

from src.dl_retrieval.data import ROOT
from .data import file_hash, read_json


class Generator:
    def __init__(self, settings):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        self.mx = mx
        self.settings = settings
        directory = ROOT / settings["directory"]
        self.identity = read_json(directory / "download.json")
        if self.identity["model_id"] != settings["model_id"]:
            raise ValueError("Generator model does not match configuration")
        if settings.get("revision") and self.identity["revision"] != settings["revision"]:
            raise ValueError("Generator revision does not match configuration")
        for name, expected in self.identity["sha256"].items():
            if file_hash(directory / name) != expected:
                raise ValueError(f"Generator checksum mismatch: {name}")
        self.model, self.tokenizer = load(str(directory))
        self.sampler = make_sampler(
            temp=settings["temperature"], top_p=settings["top_p"], top_k=settings["top_k"],
        )

    def generate(self, messages, seed, max_tokens=None):
        from mlx_lm import stream_generate

        self.mx.random.seed(seed)
        self.mx.reset_peak_memory()
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=self.settings["enable_thinking"],
        )
        limit = self.settings["max_tokens"] if max_tokens is None else max_tokens
        start = time.perf_counter()
        pieces = []
        last = None
        for response in stream_generate(
            self.model, self.tokenizer, prompt, max_tokens=limit,
            sampler=self.sampler, prefill_step_size=512,
        ):
            pieces.append(response.text)
            last = response
        if last is None:
            raise RuntimeError("Generator returned no tokens")
        result = {
            "answer": "".join(pieces).strip(), "seconds": time.perf_counter() - start,
            "prompt_tokens": last.prompt_tokens, "output_tokens": last.generation_tokens,
            "generation_tps": last.generation_tps, "peak_memory_gb": last.peak_memory,
            "finish_reason": last.finish_reason,
        }
        self.mx.clear_cache()
        return result
