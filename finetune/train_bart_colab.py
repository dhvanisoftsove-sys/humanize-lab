"""Train BART-large as a humanizer (AI paragraph -> human-style paragraph). Run on Google Colab (free T4 GPU).

In Colab:
  1. Runtime → Change runtime type → T4 GPU
  2. Upload bart_train.jsonl, bart_val.jsonl and this file (Files panel on the left)
  3. Run in a cell:
        !pip install -q -U transformers datasets accelerate sentencepiece
        !python train_bart_colab.py
  4. Download humanizer-bart.zip (Files panel → right-click → Download), unzip it on your PC into
     humanize-lab/models/humanizer-bart/
"""
import json
import shutil

import torch
from datasets import load_dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)

BASE = "facebook/bart-large"      # 406M. For a faster/lighter model use "facebook/bart-base"
MAX_LEN = 512                     # tokens; our passages are 80-300 words (~110-400 tokens)
EPOCHS = 3
OUT = "humanizer-bart"

assert torch.cuda.is_available(), "No GPU: Runtime → Change runtime type → T4 GPU"

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSeq2SeqLM.from_pretrained(BASE)

ds = load_dataset("json", data_files={"train": "bart_train.jsonl", "validation": "bart_val.jsonl"})
print(ds)


def prep(batch):
    enc = tok(batch["input"], max_length=MAX_LEN, truncation=True)
    enc["labels"] = tok(text_target=batch["target"], max_length=MAX_LEN, truncation=True)["input_ids"]
    return enc


ds = ds.map(prep, batched=True, remove_columns=["input", "target"])

args = Seq2SeqTrainingArguments(
    output_dir="bart-checkpoints",
    per_device_train_batch_size=4, per_device_eval_batch_size=4, gradient_accumulation_steps=4,
    learning_rate=3e-5, num_train_epochs=EPOCHS, warmup_ratio=0.05, weight_decay=0.01,
    fp16=True, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    logging_steps=20, report_to="none",
)
collator = DataCollatorForSeq2Seq(tok, model=model)
try:   # newer transformers
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["validation"],
                             data_collator=collator, processing_class=tok)
except TypeError:   # older transformers
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["validation"],
                             data_collator=collator, tokenizer=tok)
trainer.train()
trainer.save_model(OUT)
tok.save_pretrained(OUT)

# ---------------------------------------------------------------- try it on 10 unseen passages
model.eval()
rows = [json.loads(l) for l in open("bart_val.jsonl", encoding="utf-8")][:10]
with open("val_outputs.md", "w", encoding="utf-8") as f:
    for i, r in enumerate(rows, 1):
        ids = tok(r["input"], return_tensors="pt", truncation=True, max_length=MAX_LEN).to(model.device)
        outs = model.generate(**ids, do_sample=True, top_p=0.9, temperature=1.0, num_return_sequences=3,
                              max_new_tokens=int(ids["input_ids"].shape[1] * 1.6) + 20)
        cands = [tok.decode(o, skip_special_tokens=True).strip() for o in outs]
        f.write(f"## Sample {i}\n\n**AI input**\n\n{r['input']}\n\n")
        for k, c in enumerate(cands, 1):
            f.write(f"**Model output {k}**\n\n{c}\n\n")
        f.write(f"**Human original**\n\n{r['target']}\n\n---\n\n")
print("Wrote val_outputs.md: read it, and paste a few outputs into QuillBot.")

shutil.make_archive(OUT, "zip", OUT)
print(f"Done. Download {OUT}.zip and unzip it into humanize-lab/models/{OUT}/ on your PC.")
