# Fine-tuning your own humanizer

Goal: a small model that turns AI-written paragraphs into human-style paragraphs.
Base model: **Qwen3-4B-Instruct-2507** (Apache 2.0). Alternative: Phi-4-mini-instruct (MIT).

## 1. Collect human-written text (the most important step)

Only use text you're allowed to use. These commands download openly licensed, pre-2022 posts into
`samples/<source>/`, with a `SOURCES.csv` (title, link, license) for attribution:

```bash
python seed_samples.py --source ftc --from 2017-01 --to 2021-12 --max 400 --split-security
python seed_samples.py --source globalvoices --from 2017-01 --to 2021-12 --max 400
python seed_samples.py --source opensource --from 2016-01 --to 2021-12 --max 400 --authors seth
```

Add your own or client posts with `--urls my_urls.txt --area <name>`.

| Source | License | Voice |
| --- | --- | --- |
| FTC (`ftc`) | Public domain | Plain, witty, consumer and business advice |
| Global Voices (`globalvoices`) | CC BY | Blog journalism. Quoted tweets are left out automatically |
| Opensource.com (`opensource`) | CC BY-SA 4.0 | Casual first-person tech how-tos |

Aim for a mix: no single source above ~50%. Each article gives several 80-300 word passages.

## 2. Make the training pairs (AI version → human original)

```bash
python finetune/prepare_pairs.py --dry-run                 # how many passages you have
python finetune/prepare_pairs.py --max 1000 --variants 2   # 2 AI versions per passage, from Claude and GPT
python finetune/check_data.py                              # totals, balance, and a preview to read
```

- `--variants 2` doubles your pairs for the same human text. Each version comes from a different model and
  prompt, which teaches the model more ways AI writing can look.
- Pairs where the AI version is almost identical to the human one are dropped (nothing to learn).
- Runs can be stopped and restarted; finished pairs are kept.
- Cost: roughly $0.005 per pair, so 2,000 pairs ≈ $10.
- Output for **BART**: `finetune/data/bart_train.jsonl` and `bart_val.jsonl`.
  Output for Qwen/Phi: `train.jsonl` and `val.jsonl`.

Before training, open `finetune/data/preview.md` and read 10 pairs. Delete the source file of anything
garbled, non-English, or full of menu text, then re-run `prepare_pairs.py`.

## 3. Train BART-large on Google Colab (free)

1. colab.research.google.com → New notebook → Runtime → Change runtime type → **T4 GPU**
2. Upload `finetune/data/bart_train.jsonl`, `finetune/data/bart_val.jsonl` and `finetune/train_bart_colab.py`
3. Run:
   ```
   !pip install -q -U transformers datasets accelerate sentencepiece
   !python train_bart_colab.py
   ```
   About 30-90 minutes for 2,000 pairs. Keep the browser tab open (free Colab stops idle sessions).
4. Read `val_outputs.md` (10 unseen passages, 3 outputs each). Download `humanizer-bart.zip`.

(For Qwen3-4B instead, use `train.jsonl` / `val.jsonl` with `train_humanizer_colab.py`.)

## 4. Run it on your PC (CPU only)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers sentencepiece
# unzip humanizer-bart.zip into humanize-lab\models\humanizer-bart\
python finetune/run_bart.py --input article.md --output article.human.md --keyword "your keyword" --n 4
```

For each paragraph it writes 4 versions, drops any that lost a number, link or the keyword, and keeps the one
that changed most while staying on topic. Headings, lists and tables are untouched. Then check the result in
QuillBot and read it for facts.

## Tips
- More varied human data beats any training setting. If outputs barely change, add data and train again.
- `--n 6` gives a better pick but takes longer. `facebook/bart-base` trains and runs about 3x faster.
- Always check numbers and names: a small model can still get a fact wrong.
