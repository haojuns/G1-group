# G1: Memory-Efficient LLM Fine-Tuning

This repository is sample code for **Group 1: Memory-Efficient LLM Fine-Tuning**.

The current project scope uses:

- Model: **BERT-base**
- Evaluation datasets: **SST-2** and **MRPC** from GLUE
- Code task covered here: **Task 3**

Task 1 and Task 2 are understanding tasks. They do not require students to run code in this repository.

## Project Scope

### Task 1

Understand LoRA-based fine-tuning:

- where LoRA modules are inserted;
- why the pretrained backbone is frozen;
- how task-specific LoRA adapters are saved;
- how LoRA weights can be merged into the frozen backbone for inference.

No code execution is required for Task 1.

### Task 2

Understand why fine-tuning memory is dominated by activation storage during backpropagation:

- LoRA reduces trainable parameters;
- LoRA does not remove most forward activations needed for backward;
- LoRA rank changes parameter, gradient, and optimizer-state memory;
- LoRA insertion locations affect which activations must be kept.

No code execution is required for Task 2.

### Task 3

Implement a multi-LoRA fine-tuning pipeline that stores and loads task-specific LoRA modules for base tasks.

This sample code provides:

- standard LoRA fine-tuning on SST-2 and MRPC;
- saving one task-specific adapter per task;
- loading and evaluating a saved adapter;
- baseline 1: random module selection;
- baseline 2: uniform rank allocation.

## Environment

Create an environment and install dependencies:

```bash
cd G1-group
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If students use a conda environment instead, only `pip install -r requirements.txt` is required after activating it.

## Quick Local Check

To quickly verify that the code can run and produce result files, use the smoke-test config:

```bash
python scripts/train_lora.py --config configs/smoke_sst2.yaml
```

This runs only two training steps on a small SST-2 subset. The result file is:

```text
outputs/results/smoke_sst2.json
```

## Model Files

The default configs assume BERT-base is stored locally at:

```text
models/bert-base-uncased/
```

The folder should contain the Hugging Face BERT-base files, for example:

```text
models/bert-base-uncased/
├── config.json
├── model.safetensors or pytorch_model.bin
├── tokenizer.json
├── tokenizer_config.json
└── vocab.txt
```

If students have internet access and want Hugging Face to download the model automatically, edit the config files:

```yaml
model_name_or_path: bert-base-uncased
local_files_only: false
```

The same rule applies to datasets. The scripts download GLUE through `datasets` and cache it under:

```text
data/hf_cache/
```

If you send the GLUE cache to students, ask them to place it under `data/hf_cache/`.

## Run Task 3

Train a full LoRA adapter for SST-2:

```bash
python scripts/train_lora.py --config configs/sst2_full_lora.yaml
```

Train a full LoRA adapter for MRPC:

```bash
python scripts/train_lora.py --config configs/mrpc_full_lora.yaml
```

Evaluate a saved adapter:

```bash
python scripts/eval_adapter.py \
  --config configs/sst2_full_lora.yaml \
  --adapter-path outputs/adapters/sst2_full_lora
```

Run baseline 1, random module selection:

```bash
python scripts/run_random_sparse.py --config configs/random_sparse.yaml
```

Run baseline 2, uniform rank allocation:

```bash
python scripts/run_uniform_rank.py --config configs/uniform_rank.yaml
```

## Output Files

Adapters are saved under:

```text
outputs/adapters/
```

Metrics and run summaries are saved under:

```text
outputs/results/
```

For example:

```text
outputs/adapters/sst2_full_lora/
outputs/adapters/mrpc_full_lora/
outputs/results/sst2_full_lora.json
outputs/results/mrpc_full_lora.json
```

## LoRA Module Locations

The sparse baselines discover candidate BERT LoRA locations from the encoder.

By default:

```yaml
location_group: qv
```

This means the candidates are all BERT encoder `query` and `value` projection layers.

Other supported values in `src/g1_lora/model.py`:

- `qv`: query and value projections;
- `qkv`: query, key, and value projections;
- `all`: query, key, value, attention output dense, intermediate dense, and output dense.

For the first version of the project, `qv` is recommended because it is stable and fast.

## Baselines

### Random Module Selection

Script:

```bash
python scripts/run_random_sparse.py --config configs/random_sparse.yaml
```

This baseline:

- enumerates all candidate LoRA locations;
- randomly selects a fraction of them;
- assigns the same rank to selected locations;
- trains and evaluates the sparse adapter.

The default fractions are:

```yaml
fractions: [0.25, 0.50, 0.75]
```

### Uniform Rank Allocation

Script:

```bash
python scripts/run_uniform_rank.py --config configs/uniform_rank.yaml
```

This baseline:

- uses all candidate LoRA locations;
- assigns the same rank to every location;
- compares different ranks.

The default ranks are:

```yaml
ranks: [1, 2, 4, 8]
```

## Notes for Students

This is a reference implementation for starting Task 3, not a full TaskIT reproduction.

The full TaskIT method additionally includes:

- cross-task importance transfer;
- activation-memory prediction;
- dynamic-programming module scheduling.

Those components are outside the required code for the current two-week milestone.
