"""Model adapters.

The harness only needs one thing from the model: ``generate(prompt, **params) -> str``.
Pick the adapter that matches how your model is served, or point ``CallableAdapter``
at your own function with ``"package.module:function"``.
"""
from __future__ import annotations

import importlib
import json
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol


@dataclass
class GenParams:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    stop: list[str] = field(default_factory=list)


class ModelAdapter(Protocol):
    def generate(self, prompt: str, params: GenParams) -> str: ...


def _apply_stop(text: str, stop: list[str]) -> str:
    cut = len(text)
    for s in stop:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


class CallableAdapter:
    """Wraps any Python function ``fn(prompt: str, **kwargs) -> str``.

    ``target`` can be a callable or an import string like ``"my_model.infer:generate"``.
    Unknown keyword arguments are dropped if the function does not accept them.
    """

    def __init__(self, target: str | Callable[..., str]):
        if isinstance(target, str):
            mod, _, attr = target.partition(":")
            if not attr:
                raise ValueError("Use 'module.path:function' for CallableAdapter")
            target = getattr(importlib.import_module(mod), attr)
        self.fn = target

    def generate(self, prompt: str, params: GenParams) -> str:
        kwargs = {
            "max_new_tokens": params.max_new_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
        }
        try:
            out = self.fn(prompt, **kwargs)
        except TypeError:
            out = self.fn(prompt)
        return _apply_stop(str(out), params.stop)


class HFAdapter:
    """Hugging Face ``transformers`` checkpoint (local folder or hub id)."""

    def __init__(self, model_path: str, device: str | None = None, trust_remote_code: bool = True,
                 load_in_4bit: bool = False):
        import torch  # imported lazily so the harness has no hard deps
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        kwargs = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            if not torch.cuda.is_available():
                raise RuntimeError("hf-4bit needs an NVIDIA GPU. Use --model popeye to run on the CPU.")
            # use_kernels=False: transformers would otherwise fetch compiled add-ons at startup. That fails
            # offline, and with them the model hadn't loaded after 6 minutes on an RTX 4060 laptop.
            kwargs = {"device_map": {"": 0}, "use_kernels": False, "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)}
        self.model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=trust_remote_code, **kwargs)
        if device:
            self.model.to(device)
        self.model.eval()

    @property
    def context_size(self) -> int:
        cfg = self.model.config
        return int(getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "context_size", 2048))

    def generate(self, prompt: str, params: GenParams) -> str:
        import torch

        bos = self.tok.bos_token
        add_special = not (bos and prompt.startswith(bos))  # chat templates often include BOS already
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=add_special).to(self.model.device)
        # Never run past the model's context window (1024 tokens for Popeye 125M).
        budget = self.context_size - params.max_new_tokens
        if ids["input_ids"].shape[1] > budget:
            ids = {k: v[:, -budget:] for k, v in ids.items()}
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        stop = {"stop_strings": params.stop, "tokenizer": self.tok} if params.stop else {}
        with torch.no_grad():
            out = self.model.generate(
                **ids,
                **stop,
                max_new_tokens=params.max_new_tokens,
                max_length=None,
                do_sample=params.temperature > 0,
                temperature=max(params.temperature, 1e-5),
                top_p=params.top_p,
                repetition_penalty=params.repetition_penalty,
                eos_token_id=self.tok.eos_token_id,
                pad_token_id=pad,
            )
        text = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return _apply_stop(text, params.stop)

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def chat_template(self, messages: list[dict], tools: list[dict] | None = None) -> str | None:
        """Use the tokenizer's own chat template when it has one."""
        if not getattr(self.tok, "chat_template", None):
            return None
        try:
            # enable_thinking=False: Qwen would otherwise spend the reply on its reasoning.
            return self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except Exception:
            # Some templates (e.g. Gemma) reject a system role: fold it into the first user turn.
            sys, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
            rest[0]["content"] = f"{sys}\n\n{rest[0]['content']}"
            return self.tok.apply_chat_template(rest, tools=tools, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)


class LoRAAdapter(HFAdapter):
    """A PEFT LoRA adapter on top of its base model.

    The base model id comes from the adapter's ``adapter_config.json`` unless you pass
    ``base_model``. Custom architectures (like Popeye) load with ``trust_remote_code``.
    ``merge=True`` folds the LoRA weights in for faster inference.
    """

    def __init__(self, adapter_path: str, base_model: str | None = None, device: str | None = None,
                 merge: bool = True, trust_remote_code: bool = True):
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_id = base_model or PeftConfig.from_pretrained(adapter_path).base_model_name_or_path
        base = AutoModelForCausalLM.from_pretrained(base_id, trust_remote_code=trust_remote_code)
        model = PeftModel.from_pretrained(base, adapter_path)
        if merge:
            model = model.merge_and_unload()
        try:
            self.tok = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=trust_remote_code)
        except Exception:
            self.tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=trust_remote_code)
        if device:
            model.to(device)
        self.model = model.eval()


class ContextAwareAdapter(HFAdapter):
    """POPEYE v2: greedy context-aware decoding (CAD, alpha 0.5) over the model's own KV cache.

    Each step runs the prompt with its ``### Context:`` block and the same prompt without it, each with its
    own cache, and picks from ``(1 + alpha) * with - alpha * without`` so the reply leans on the context.
    The repetition penalty only counts tokens the model wrote: on the prompt it would punish copying the
    context. ``model.generate()`` can't be used, because transformers 5.x passes a Cache object POPEYE's
    remote code doesn't accept. Same loop as the model card and ``ContextSFT._generate``.
    """

    CONTEXT = re.compile(r"### Context:\n.*?\n\n(?=### )", re.S)

    def __init__(self, model_path: str, revision: str | None = None, alpha: float = 0.5, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_path, revision=revision, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, revision=revision, trust_remote_code=True)
        self.model.to(device).eval()
        self.alpha = alpha

    @classmethod
    def without_context(cls, prompt: str) -> str:
        return cls.CONTEXT.sub("", prompt, count=1)

    def generate(self, prompt: str, params: GenParams) -> str:
        import torch

        ids = self.tok.encode(prompt, add_special_tokens=False)
        plain = self.tok.encode(self.without_context(prompt), add_special_tokens=False)
        cad = self.alpha > 0 and len(plain) < len(ids)
        if cad and len(ids) + params.max_new_tokens > self.context_size:
            ids, cad = plain, False  # the context doesn't fit next to the reply: answer without it
        ids = ids[-(self.context_size - params.max_new_tokens):]
        device = self.model.device
        step, plain_step, cache, plain_cache, new = torch.tensor([ids], device=device), None, None, None, []
        if cad:
            plain_step = torch.tensor([plain], device=device)
        with torch.no_grad():
            for _ in range(params.max_new_tokens):
                out = self.model(input_ids=step, past_key_values=cache, use_cache=True)
                logits, cache = out.logits[0, -1].float(), out.past_key_values
                if cad:
                    out = self.model(input_ids=plain_step, past_key_values=plain_cache, use_cache=True)
                    plain_cache = out.past_key_values
                    logits = (1 + self.alpha) * logits - self.alpha * out.logits[0, -1].float()
                if new:
                    seen = torch.tensor(sorted(set(new)), device=device)
                    prev = logits[seen]
                    logits[seen] = torch.where(prev > 0, prev / params.repetition_penalty, prev * params.repetition_penalty)
                token = int(logits.argmax())
                if token == self.tok.eos_token_id:
                    break
                new.append(token)
                step = plain_step = torch.tensor([[token]], device=device)
        text = self.tok.decode(new, skip_special_tokens=True).strip()
        return _apply_stop(text, params.stop)


class HTTPAdapter:
    """Model behind an HTTP server.

    ``style="openai"`` posts to an OpenAI-compatible ``/v1/completions`` endpoint
    (llama.cpp server, vLLM, Ollama, TGI all offer one). ``style="simple"`` posts
    ``{"prompt": ...}`` and reads ``{"text": ...}``.
    """

    def __init__(self, url: str, style: str = "openai", model: str = "gym-llm", timeout: float = 60):
        self.url, self.style, self.model, self.timeout = url, style, model, timeout

    def generate(self, prompt: str, params: GenParams) -> str:
        if self.style == "openai":
            body = {
                "model": self.model,
                "prompt": prompt,
                "max_tokens": params.max_new_tokens,
                "temperature": params.temperature,
                "top_p": params.top_p,
                "stop": params.stop or None,
            }
        else:
            body = {"prompt": prompt, "max_new_tokens": params.max_new_tokens,
                    "temperature": params.temperature, "top_p": params.top_p}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        text = data["choices"][0]["text"] if self.style == "openai" else data["text"]
        return _apply_stop(text, params.stop)


class EchoAdapter:
    """Stand-in model for development and tests.

    It answers from whatever context the harness put in the prompt, so you can run
    the whole pipeline before the real model is wired in.
    """

    def generate(self, prompt: str, params: GenParams) -> str:
        tail = prompt.rsplit("### User:", 1)[-1]
        user = tail.split("###", 1)[0].strip()
        tool = ""
        if "### Tool results:" in prompt:
            tool = prompt.rsplit("### Tool results:", 1)[1].split("###", 1)[0].strip()
        ref = ""
        if "### Reference:" in prompt:
            ref = prompt.rsplit("### Reference:", 1)[1].split("###", 1)[0].strip().splitlines()[0]
        parts = [p for p in (tool, ref) if p]
        return " ".join(parts) if parts else f"(stub model) You said: {user}"


def build_adapter(spec: str) -> ModelAdapter:
    """Build an adapter from a short spec string.

    ``echo`` | ``hf:<path>`` | ``hf-4bit:<path>`` | ``lora:<adapter repo or path>`` | ``cad:<repo or path>[@revision]`` |
    ``http:<url>`` | ``http-simple:<url>`` | ``py:<module:function>``
    """
    kind, _, arg = spec.partition(":")
    if kind == "echo":
        return EchoAdapter()
    if kind == "cad":
        path, _, revision = arg.partition("@")
        return ContextAwareAdapter(path, revision or None)
    if kind == "hf":
        return HFAdapter(arg)
    if kind == "hf-4bit":
        return HFAdapter(arg, load_in_4bit=True)
    if kind == "lora":
        return LoRAAdapter(arg)
    if kind == "http":
        return HTTPAdapter(arg, style="openai")
    if kind == "http-simple":
        return HTTPAdapter(arg, style="simple")
    if kind == "py":
        return CallableAdapter(arg)
    raise ValueError(f"Unknown model spec: {spec}")
