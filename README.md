# LLM-UPC


## 1. Installation

Install dependencies with:

```bash
pip install -r requirements.txt
```

## 2. Models

- UPC checkpoint: [LLM-UPC-Qwen1.5-32B Chat](https://modelscope.cn/models/wang678/LLM-UPC-Qwen1.5-32B)
- Base chatbot model: [Qwen1.5-32B Chat](https://modelscope.cn/models/Qwen/Qwen1.5-32B)
- User-agent model: [Qwen1.5-72B Chat](https://modelscope.cn/models/Qwen/Qwen1.5-72B)

## 3. Dataset

- User profile dataset: `ISCO800/`
- Files:
	- `train_expand.json`
	- `validation_expand.json`
	- `test_expand.json`

Note: in test data, user backgrounds are duplicated for convenience, so the same identity may appear twice (treated as two separate conversations).

## 4. Pipeline

The training/testing process is iterative. One round is:

1. Generate Corpus by simulating multiple rounds of dialogue.
2. Obtain the training corpus.
3. Run QLoRA SFT training.
4. Merge LoRA adapter into base model weights.
5. Re-deploy merged model and continue next round.

Typically this is repeated 4 rounds (e.g., s01 → s04).

---

## 5. Step 1: Corpus Generation

Script: `chat_data_gen.py`

### 5.1 CLI arguments

- `--stage` (str, default: `test`)
	- options: `train`, `validation`, `test`
- `--split` (int, default: `1`)
	- number of shards for profile data
- `--split_index` (int, default: `1`)
	- shard index (1-based)
- `--test_only` (flag)
	- only evaluate an existing result file, no new generation
- `--result_path` (str, default: `results/exp1.json`)
	- output JSON file for generated conversations

### 5.2 Behavior from code

- Data files used by stage:
	- `train` → `ISCO800/train_expand.json`
	- `validation` → `ISCO800/validation_expand.json`
	- `test` → `ISCO800/test_expand.json`
- Expected local chat endpoints inside script:
	- `http://127.0.0.1:7861/v1` (for chatbot and user-agent)

### 5.3 Example commands

Generate full training split:

```bash
python chat_data_gen.py \
	--stage train \
	--split 1 \
	--split_index 1 \
	--result_path results/train_s01.json
```



## 6. Step 2: Obtain the Training corpus

Script: `Firefly/tool/data_product_CL.py`

### 6.1 CLI arguments

- `--origin_json` (str)
	- input generated conversation JSON
- `--output_jsonl` (str)
	- output JSONL for Firefly SFT trainer
- `--use_cl` (flag)
	- if enabled, apply CL (`convert_data_format_cl`)

### 6.3 Example command

```bash
python Firefly/tool/data_product_CL.py \
	--origin_json results/train_s01.json \
	--output_jsonl Firefly/data/qwen32b_cl/qwen32b_cl_train_s01.jsonl \
	--use_cl
```

---

## 7. Step 3: QLoRA SFT Training

Main script: `Firefly/train.py`

Launch command:

```bash
cd Firefly
deepspeed --include=localhost:0 train.py \
	--train_args_file train_args/sft/qlora/qwen1.5-72b-sft-qlora.json
```

### 7.1 Runtime argument in `train.py`

- `--train_args_file Firefly/train_args/sft/qlora/qwen1.5-72b-sft-qlora.json`


---

## 8. Step 4: Merge LoRA Weights

Script: `Firefly/script/merge_lora.py`

### 8.1 CLI arguments

- `--model_name_or_path`
	- base model path
- `--adapter_name_or_path`
	- LoRA adapter directory (training output)
- `--save_path`
	- directory to save merged full weights

### 8.2 Example command

```bash
python Firefly/script/merge_lora.py \
	--model_name_or_path models \
	--adapter_name_or_path Firefly/output/firefly-qwen1.5-32b-sft-qlora_cl_s01 \
	--save_path models/firefly-qwen1.5-32b-sft-qlora_cl_s01_merged
```

After merging, deploy the merged checkpoint for the next data-generation round.

---

## 9. Testing

Use `chat_data_gen.py` with `--stage test`:

```bash
python chat_data_gen.py \
	--stage test \
	--split 1 \
	--split_index 1 \
	--result_path results/test_final.json
```

## Acknowledgements

- Qwen: [https://modelscope.cn/models/Qwen/](https://modelscope.cn/models/Qwen/)
- Firefly: [https://github.com/yangjianxin1/Firefly](https://github.com/yangjianxin1/Firefly)
- LlamaFactory: [https://github.com/hiyouga/LlamaFactory](https://github.com/hiyouga/LlamaFactory)
- Langchain-Chatchat: [https://github.com/chatchat-space/Langchain-Chatchat](https://github.com/chatchat-space/Langchain-Chatchat)
- vLLM: [https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)
