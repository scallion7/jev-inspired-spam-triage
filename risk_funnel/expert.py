from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from transformers import BertForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup


def cpu_setup(threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


class Expert:
    def __init__(self, model, tokenizer, max_tokens, batch_size):
        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.batch_size = batch_size

    @classmethod
    def fit(cls, rows, pretrained: Path, cfg):
        cpu_setup(cfg["cpu_threads"])
        torch.manual_seed(cfg["seed"])
        tokenizer = BertTokenizerFast(vocab_file=str(pretrained / "vocab.txt"), do_lower_case=True)
        model, loading = BertForSequenceClassification.from_pretrained(
            pretrained, num_labels=2, use_safetensors=True, local_files_only=True,
            attn_implementation="eager", output_loading_info=True)
        if any(key.startswith(("bert.embeddings.", "bert.encoder.")) for key in loading["missing_keys"]):
            raise ValueError("Pretrained encoder weights are incomplete")
        expert = cls(model, tokenizer, cfg["max_tokens"], cfg["expert_batch"])
        encoded = expert.encode([row.text for row in rows])
        labels = torch.tensor([row.label for row in rows], dtype=torch.long)
        counts = torch.bincount(labels, minlength=2).float()
        class_weight = torch.sqrt(counts[0] / counts)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=.01)
        n_batches = (len(rows) + expert.batch_size - 1) // expert.batch_size
        steps = n_batches * cfg["expert_epochs"]
        schedule = get_linear_schedule_with_warmup(optimizer, round(.08 * steps), steps)
        order_rng = torch.Generator().manual_seed(cfg["seed"])
        history = []
        model.train()
        for epoch in range(cfg["expert_epochs"]):
            loss_sum, weight_sum = 0., 0.
            for indices in torch.randperm(len(rows), generator=order_rng).split(expert.batch_size):
                length = int(encoded["attention_mask"][indices].sum(1).max())
                batch = {key: value[indices, :length] for key, value in encoded.items()}
                target = labels[indices]
                optimizer.zero_grad(set_to_none=True)
                logits = model(**batch).logits
                loss = cross_entropy(logits, target, weight=class_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                schedule.step()
                mass = float(class_weight[target].sum())
                loss_sum += loss.item() * mass
                weight_sum += mass
            history.append(dict(epoch=epoch + 1, weighted_train_loss=loss_sum / weight_sum))
            print(f"BERT epoch {epoch + 1}/{cfg['expert_epochs']}  loss={loss_sum / weight_sum:.4f}", flush=True)
        model.eval()
        return expert, history

    def encode(self, texts):
        return self.tokenizer(texts, return_tensors="pt", truncation=True,
                              max_length=self.max_tokens, padding=True)

    @torch.inference_mode()
    def scores(self, texts):
        scores = []
        for start in range(0, len(texts), self.batch_size):
            encoded = self.encode(texts[start:start + self.batch_size])
            scores.extend(self.model(**encoded).logits.softmax(dim=1)[:, 1].tolist())
        return np.asarray(scores, dtype=float)

    def save(self, directory):
        self.model.save_pretrained(directory, safe_serialization=True)
        self.tokenizer.save_pretrained(directory)

    @classmethod
    def load(cls, directory, cfg):
        cpu_setup(cfg["cpu_threads"])
        model = BertForSequenceClassification.from_pretrained(
            directory, use_safetensors=True, local_files_only=True, attn_implementation="eager")
        tokenizer = BertTokenizerFast.from_pretrained(directory, local_files_only=True)
        return cls(model.eval(), tokenizer, cfg["max_tokens"], cfg["expert_batch"])
