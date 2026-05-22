# Generated GSM8K Wrong Answers

`gsm8k_qwen25_wrong_test_100.jsonl` contains deterministic greedy
Qwen2.5-1.5B-Instruct generations for the first 100 GSM8K test questions.
These are a local substitute for the paper's unavailable Llama-generated
incorrect GSM8K responses.

The file is intentionally tracked because it is small and defines the active
length-bias benchmark input. Regenerate it with:

```bash
python3 data/generate_gsm8k_negatives.py \
  --model_path /home/user/data/downloads/Qwen2.5-1.5B-Instruct \
  --gsm8k_path /home/user/data/downloads/gsm8k/test.jsonl \
  --output /home/user/data/generated/gsm8k_qwen25_wrong_test_100.jsonl \
  --count 100
```
