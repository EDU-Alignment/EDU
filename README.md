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

The default command prepares OpenOrca prompts and trains for three rounds per seed (42, 123, 2027) on four GPUs.

```bash
python run_edu_dpo.py train
```

To run only seed 42, use `python run_edu_dpo.py train --seeds 42`.

Final models are saved to `runs/seed<seed>/round3/model/`.
