# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "transformers[torch]", "numpy"]
# ///
"""A small GPT-2 from Hugging Face Transformers, as a baseline for src/bin/mingru.rs.

Same text, split, sequence length, batch size and number of steps, and random weights
to start from (nothing pretrained). Run it with: uv run baseline.py
"""

import argparse
import tempfile

import torch
from torch.utils.data import Dataset
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--width", type=int, default=96)
parser.add_argument("--layers", type=int, default=3)
parser.add_argument("--heads", type=int, default=4)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--steps", type=int, default=10_000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

SEQ = 128
BATCH = 32
IGNORE = -100  # labels with this value aren't scored


class RandomWindows(Dataset):
    """Training sequences that start at random places in the text."""

    def __init__(self, ids, count):
        self.ids = ids
        self.starts = torch.randint(len(ids) - SEQ, (count,))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        window = self.ids[self.starts[i] : self.starts[i] + SEQ]
        return {"input_ids": window, "labels": window}  # the model shifts the labels


class ScoringWindows(Dataset):
    """Overlapping windows where only the second half is scored.

    minGRU is scored with a memory of everything before. This gives every scored
    character at least 64 characters of context, so neither model starts cold.
    """

    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return (len(self.ids) - SEQ) // (SEQ // 2) + 1

    def __getitem__(self, i):
        start = i * SEQ // 2
        window = self.ids[start : start + SEQ]
        labels = window.clone()
        labels[: SEQ // 2] = IGNORE
        return {"input_ids": window, "labels": labels}


set_seed(args.seed)
text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text))
to_id = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([to_id[c] for c in text])
train_end, val_end = len(ids) * 8 // 10, len(ids) * 9 // 10
train_ids, val_ids, test_ids = ids[:train_end], ids[train_end:val_end], ids[val_end:]

model = GPT2LMHeadModel(
    GPT2Config(
        vocab_size=len(chars),
        n_positions=SEQ,
        n_embd=args.width,
        n_layer=args.layers,
        n_head=args.heads,
        resid_pdrop=args.dropout,
        embd_pdrop=args.dropout,
        attn_pdrop=args.dropout,
        bos_token_id=None,
        eos_token_id=None,
    )
)
print(f"{model.num_parameters()} parameters")

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=tempfile.mkdtemp(),
        max_steps=args.steps,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=256,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=200,
        weight_decay=0.1,
        adam_beta2=0.99,
        eval_strategy="steps",
        eval_steps=1000,
        logging_steps=1000,
        save_strategy="no",
        report_to="none",
        dataloader_pin_memory=False,
        disable_tqdm=True,
        seed=args.seed,
    ),
    train_dataset=RandomWindows(train_ids, args.steps * BATCH),
    eval_dataset=ScoringWindows(val_ids),
)
print("device:", trainer.args.device)
trainer.train()

for name, part in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
    print(f"{name:<5} loss {trainer.evaluate(ScoringWindows(part))['eval_loss']:.4f}")

model.eval()
start = torch.tensor([[to_id["\n"]]], device=model.device)
written = model.generate(
    start,
    attention_mask=torch.ones_like(start),
    max_length=SEQ,
    do_sample=True,
    top_k=0,
    pad_token_id=0,
)
print("".join(chars[i] for i in written[0]))
