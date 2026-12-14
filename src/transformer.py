"""DistilBERT fine-tuning: 3 epochs, AdamW, learning rate 2e-5 (MVP-3, issue #7).
Run on a GPU (Google Colab). Requires: pip install transformers torch datasets accelerate"""
from __future__ import annotations

import time

import numpy as np

MODEL_NAME = "distilbert-base-uncased"


class DistilBertClassifier:
    def __init__(self, seed: int, epochs: int = 3, lr: float = 2e-5, batch_size: int = 16, max_len: int = 128):
        self.seed, self.epochs, self.lr, self.batch_size, self.max_len = seed, epochs, lr, batch_size, max_len
        self.model = self.tokenizer = None

    def fit(self, train_texts, train_labels, val_texts=None, val_labels=None) -> float:
        import torch
        from datasets import Dataset
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                                  TrainingArguments, set_seed)

        set_seed(self.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

        def encode(texts, labels):
            ds = Dataset.from_dict({"text": list(texts), "label": list(labels)})
            return ds.map(lambda b: self.tokenizer(b["text"], truncation=True, max_length=self.max_len,
                                                   padding="max_length"), batched=True)

        args = TrainingArguments(
            output_dir=f"checkpoints/seed{self.seed}", num_train_epochs=self.epochs, learning_rate=self.lr,
            per_device_train_batch_size=self.batch_size, per_device_eval_batch_size=64,
            eval_strategy="epoch" if val_texts is not None else "no", save_strategy="epoch",
            save_total_limit=1, seed=self.seed, report_to="none", fp16=torch.cuda.is_available(),
        )
        trainer = Trainer(model=self.model, args=args, train_dataset=encode(train_texts, train_labels),
                          eval_dataset=encode(val_texts, val_labels) if val_texts is not None else None)
        start = time.perf_counter()
        trainer.train()
        return time.perf_counter() - start

    def predict(self, texts, batch_size: int = 64) -> np.ndarray:
        import torch
        device = next(self.model.parameters()).device
        self.model.eval()
        preds = []
        texts = list(texts)
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(texts[i:i + batch_size], truncation=True, max_length=self.max_len,
                                     padding=True, return_tensors="pt").to(device)
                preds.append(self.model(**enc).logits.argmax(-1).cpu().numpy())
        return np.concatenate(preds)

    def to_cpu(self):
        self.model.to("cpu")
        return self

    def save(self, path: str):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
