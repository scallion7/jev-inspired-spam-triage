import os
from pathlib import Path

import torch
from torch import nn
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration

from ..corpus import LABELS, normalize
from ..decision.data import ROUTES, SENDERS, STANDARD, VERSION
from ..decision.evaluation import option_names, probabilities
from .data import checkpoint_files, manifest_for, seal
from .prompt import Codec


def cuda_device():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This run requires a CUDA GPU with native BF16 support")
    return torch.device("cuda", torch.cuda.current_device())


def resolve(spec):
    model = spec["model"]
    config = AutoConfig.from_pretrained(model, revision=spec["revision"])
    revision = getattr(config, "_commit_hash", None) or spec["revision"]
    if Path(model).is_dir():
        model = str(Path(model).resolve())
    return {"model": model, "revision": revision}, config


def pretrained(factory, spec, placement, *, max_memory=None):
    model, info = factory.from_pretrained(spec["model"], revision=spec["revision"], dtype=torch.bfloat16,
                                          device_map=placement, max_memory=max_memory, output_loading_info=True)
    missing = set(info.get("missing_keys", ())).intersection(name for name, _ in model.named_parameters())
    if missing or info.get("mismatched_keys") or info.get("error_msgs") or info.get("conversion_errors"):
        raise RuntimeError(f"Checkpoint did not restore the pretrained parameters: {info}")
    return model


class DecisionModel(nn.Module):
    def __init__(self, backbone, width, device):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(width, 1, bias=False, device=device, dtype=torch.float32)

    def forward(self, tokens, mask, positions):
        hidden = self.backbone(input_ids=tokens, attention_mask=mask, use_cache=False,
                               return_dict=True).last_hidden_state
        # Positions are keyed by semantic option ID, even when its physical slot changes.
        row = torch.arange(len(tokens), device=tokens.device)[:, None]
        return self.head(hidden[row, positions].float()).squeeze(-1)


def base(spec, device):
    spec, config = resolve(spec)
    if config.model_type != "qwen3_5":
        raise ValueError("The student requires a dense Qwen3.5 checkpoint")
    whole = pretrained(Qwen3_5ForConditionalGeneration, spec, {"": "cpu"})
    decoder = whole.model.language_model
    width = decoder.config.hidden_size
    del whole
    decoder.config.use_cache = False
    if os.environ.get("JEV_OFFLOAD_STUDENT") == "1":
        from .offload import place_student
        decoder = place_student(decoder, device)
    else:
        decoder.to(device)
    return decoder, width, spec


def new_student(cfg, device):
    decoder, width, spec = base(cfg["student"], device)
    leaves = {name.rsplit(".", 1)[-1] for name, module in decoder.named_modules() if isinstance(module, nn.Linear)}
    missing = set(cfg["lora_modules"]) - leaves
    if missing:
        raise ValueError(f"LoRA targets absent in the text backbone: {sorted(missing)}")
    decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter = get_peft_model(decoder, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"],
                             lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_modules"], bias="none"))
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    return DecisionModel(adapter, width, device), Codec(tokenizer, cfg["max_tokens"]), spec


def save_weights(model, directory):
    model.backbone.save_pretrained(directory / "adapter", safe_serialization=True, save_embedding_layers=False)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.head.state_dict().items()},
              str(directory / "head.safetensors"))


PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
               "in_proj_qkv", "in_proj_z", "out_proj"}


def projections(backbone):
    return [(name, module) for name, module in backbone.named_modules()
            if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in PROJECTIONS]


class Int4Linear(nn.Module):
    """BF16 activations, packed four-bit weights and groupwise BF16 scales and offsets."""

    group_size = 128

    @torch.no_grad()
    def __init__(self, linear):
        super().__init__()
        self.out_features, self.in_features = linear.weight.shape
        groups = linear.weight.detach().float().reshape(self.out_features, -1, self.group_size)
        low, high = torch.aminmax(groups, dim=-1)
        scales = ((high - low) / 15).bfloat16()
        offsets = (low + 8 * scales.float()).bfloat16()
        # Constant groups decode to their offset for any code.
        divisor = torch.where(scales > 0, scales.float(), 1.)
        codes = ((groups - offsets.float().unsqueeze(-1)) / divisor.unsqueeze(-1) + 8)
        codes = codes.round_().clamp_(0, 15).to(torch.uint8).view_as(linear.weight)
        byte_pairs = (codes[:, ::2] << 4) | codes[:, 1::2]
        self.register_buffer("packed", torch.ops.aten._convert_weight_to_int4pack(byte_pairs, 8))
        self.register_buffer("scales_offsets", torch.stack((scales, offsets), -1).transpose(0, 1).contiguous())
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)

    def forward(self, x):
        flat = x.reshape(-1, self.in_features).contiguous()
        output = torch.ops.aten._weight_int4pack_mm(flat, self.packed, self.group_size, self.scales_offsets)
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*x.shape[:-1], self.out_features)


def int4(backbone, device):
    if torch.cuda.get_device_capability(device) < (8, 0):
        raise RuntimeError("Packed CUDA INT4 with BF16 activations requires SM80+")
    selected = [name for name, layer in projections(backbone)
                if layer.in_features % Int4Linear.group_size == 0 and layer.out_features % 8 == 0]
    if not selected:
        raise ValueError("No eligible text projections for INT4")
    for name in selected:
        backbone.set_submodule(name, Int4Linear(backbone.get_submodule(name)))
    return len(selected)


def fp8(backbone, device):
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_

    if torch.cuda.get_device_capability(device) < (8, 9):
        raise RuntimeError("FP8 requires SM89+ support and compatible CUDA kernels")
    eligible = {name: module for name, module in projections(backbone)
                if module.in_features % 16 == module.out_features % 16 == 0}
    if not eligible:
        raise ValueError("No eligible text projections for FP8")
    previous = {name: type(m.weight) for name, m in eligible.items()}
    quantize_(backbone, Float8DynamicActivationFloat8WeightConfig(),
              filter_fn=lambda module, fqn: fqn in eligible)
    changed = [name for name, m in eligible.items() if type(m.weight) is not previous[name]]
    if len(changed) != len(eligible):
        raise RuntimeError("TorchAO did not convert every selected linear projection to FP8")
    return len(changed)


class Runtime:
    def __init__(self, directory, precision="bf16", *, manifest=None):
        if precision not in ("bf16", "int4", "fp8"):
            raise ValueError(f"Unknown inference precision: {precision}")
        if precision != "bf16" and os.environ.get("JEV_OFFLOAD_STUDENT") == "1":
            raise ValueError("Host-backed student projections support BF16 inference")
        self.meta = manifest if manifest is not None else manifest_for(directory)
        self.device = cuda_device()
        placement = os.environ.get("JEV_LAYERWISE_INFERENCE", "0")
        if placement not in ("0", "1", "pinned"):
            raise ValueError("JEV_LAYERWISE_INFERENCE expects 0, 1 or pinned")
        self.layerwise = placement != "0"
        self.pinned = False
        self.int4_layers = self.fp8_layers = 0
        if self.layerwise:
            from .offload import stream_student
            if precision == "fp8" or os.environ.get("JEV_OFFLOAD_STUDENT") == "1":
                raise ValueError("Layerwise inference requires BF16 or INT4 without training offload")
            merged, width, _ = base(self.meta["base"], torch.device("cpu"))
            self.int4_layers = stream_student(merged, directory / "adapter", self.device,
                                              int4 if precision == "int4" else None)
        else:
            decoder, width, _ = base(self.meta["base"], self.device)
            adapter = PeftModel.from_pretrained(decoder, str(directory / "adapter"), is_trainable=False)
            merged = adapter.merge_and_unload()
            del adapter
            self.fp8_layers = fp8(merged, self.device) if precision == "fp8" else 0
            self.int4_layers = int4(merged, self.device) if precision == "int4" else 0
        self.model = DecisionModel(merged, width, self.device).eval()
        if placement == "pinned":
            self.pin_layers()
        self.model.head.load_state_dict(load_file(str(directory / "head.safetensors")))
        self.precision = precision
        self.codec = Codec(AutoTokenizer.from_pretrained(directory / "tokenizer"), self.meta["max_tokens"])

    graph = None

    def pin_layers(self):
        if not self.layerwise:
            raise ValueError("Only host-backed decoder layers can be pinned")
        for layer in self.model.backbone.layers:
            layer.pin()
        self.pinned = True

    def enable_graph(self, example, width=192, solve=False):
        from .graph import SingletonGraph
        self.graph = SingletonGraph(self, example, width, solve)

    def scores(self, rows, batch_size, order=STANDARD):
        if self.graph is not None and len(rows) == 1 and batch_size > 0:
            result = self.graph.score(rows[0], order)
            if result is not None:
                return result
        return scores(self.model, self.codec, rows, self.device, batch_size, order)

    def decide(self, item):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or item.get("sender") not in SENDERS:
            raise ValueError("Expected text and a valid sender relationship")
        sender, domain = item["sender"], item.get("domain", "sms")
        text = normalize(item["text"])
        if not text or len(item["text"]) > 10000 or domain not in ("sms", "comments"):
            raise ValueError("Expected 1 to 10000 characters and the sms or comments calibration domain")
        names = item.get("options", option_names())
        if (not isinstance(names, list) or len(names) != 2 or
                any(not isinstance(group, list) or not all(isinstance(name, str) for name in group)
                    or sorted(group) != sorted(expected)
                    for group, expected in zip(names, (LABELS, ROUTES)))):
            raise ValueError("Options must permute the two fixed candidate sets")
        choices = LABELS + ROUTES
        order = tuple(tuple(choices.index(name) for name in group) for group in names)
        row = dict(id="request", text=text, sender=sender)
        p = probabilities(self.scores([row], 1, order), self.meta["temperatures"][domain])
        return dict(policy_version=VERSION, precision=self.precision, sender=sender,
                    risk=dict(zip(LABELS, p[0, :2])), route=dict(zip(ROUTES, p[0, 2:])),
                    risk_label=LABELS[p[0, :2].argmax()], route_label=ROUTES[p[0, 2:].argmax()])


@torch.inference_mode()
def scores(model, codec, rows, device, batch_size, order=STANDARD):
    if not rows or batch_size < 1:
        raise ValueError("Inference requires rows and a positive batch size")
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        inputs = codec.batch(batch, [order] * len(batch), device)
        outputs.append(model(*inputs).float().cpu())
    logits = torch.cat(outputs)
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Nonfinite decision logits")
    return logits.numpy().astype("float64")
