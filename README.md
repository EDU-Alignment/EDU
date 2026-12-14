# EDU-DPO

## Setup

Run from the repository root with Python 3.10+ and CUDA.

```bash
python -m pip install -r requirements.txt
```

Place the model weights and tokenizers in the directories below, or update the paths in [config-edu-dpo.yaml](config-edu-dpo.yaml).

| Model | Default directory |
| --- | --- |
| Llama 3.1 8B Instruct | `./models/Llama-3.1-8B-Instruct` |
| PairRM | `./models/PairRM-hf` |

## Training

Each call trains **one round for one seed**. Edit [config-edu-dpo.yaml](config-edu-dpo.yaml) before each run. This example starts round 2.

```yaml
round_index: 2
current_model: ./runs/seed42/round1/model
ref_model: ./models/Llama-3.1-8B-Instruct
dpo_ref_model: null
seed: 42
```

```bash
python run_edu_dpo.py train
```

| Round | `current_model` (trainable) | `ref_model` (EDU) |
| --- | --- | --- |
| 1 | Base model | `null` uses the current model |
| 2 | Round 1 checkpoint | Base model |
| 3 | Round 2 checkpoint | Round 1 checkpoint |

Round 1 uses only U for filtering and weighting. The frozen DPO reference defaults to `current_model`. Set `dpo_ref_model` to override it. Use compatible tokenizers for all checkpoints.

The command prepares prompts as needed, generates candidates, ranks them with PairRM, filters and weights pairs with EDU, and saves the model to `runs/seed<seed>/round<round_index>/model/`. Use `--dry-run` to check paths and `--output` for a separate run.
