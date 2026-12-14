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

Set one training seed in [config-edu-dpo.yaml](config-edu-dpo.yaml), for example `seed: 42`. Keep `data_seed` fixed to reuse the same prompt splits across runs.

```bash
python run_edu_dpo.py train
```

This command prepares the OpenOrca prompts and runs three rounds for the configured seed. Each round generates candidates, ranks them with PairRM, computes EDU signals, filters pairs, and trains with EDU-weighted DPO.

With `seed: 42`, the final model is saved to `runs/seed42/round3/model/`.
