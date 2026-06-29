# livekit-wakeword training kit

Interactive setup and training scripts for custom wake words using [livekit-wakeword](https://github.com/livekit/livekit-wakeword). Run `setup.sh` once per wake word, then `train.sh` to produce a production-ready ONNX model.

---

## Requirements

### Hardware
- NVIDIA GPU with **at least 8 GB VRAM** (16 GB+ recommended)
- CUDA 12.x drivers installed on the host

### Software
- Ubuntu 22.04+ or Debian 12+ (or WSL2 on Windows with the above)
- Python 3.12
- `sudo` access (for `apt-get`)
- Internet connection (downloads ~16 GB of datasets on first run)

> **WSL2 note:** If your project lives on a Windows drive (`/mnt/c/…`), `./data` and `./output` will also be on the Windows filesystem. This works but is slower than a native Linux path. Move the project to `~/` for best I/O performance during training.

---

## Quick start

```bash
git clone <this-repo> livekit-wakeword
cd livekit-wakeword

# 1. Interactive setup — installs deps, prompts for wake word, downloads datasets
bash setup.sh

# 2. Train — runs all 5 pipeline stages
bash train.sh configs/<your_model>_prod.yaml
```

---

## setup.sh

Runs once per wake word (or re-run to add more). All steps are idempotent.

```
bash setup.sh
```

**What it does, in order:**

1. Prompts for your **wake word phrase** (e.g. `hey belvedere`)
2. Prompts for **phonetically similar phrases** that must NOT trigger the model
   (adversarial negatives — see [Choosing adversarial negatives](#choosing-adversarial-negatives))
3. Generates `configs/<model_name>_prod.yaml` with production-quality defaults
4. Installs system packages via `apt-get`
5. Installs [uv](https://github.com/astral-sh/uv) and creates `.venv/`
6. Installs PyTorch (CUDA 12.1) and `livekit-wakeword[train,eval,export]`
7. Downloads background noise, room impulse responses, and ACAV100M speech features (~16 GB total) into `./data/`

After setup finishes it prints the exact `train.sh` command to run.

---

## train.sh

Runs the full 5-stage pipeline for a given config. Must be run from the project root.

```
bash train.sh configs/<model_name>_prod.yaml
```

**Pipeline stages:**

| Stage | Command | What it does |
|-------|---------|-------------|
| 1 | `generate` | Synthesises positive and adversarial-negative audio via Piper TTS |
| 2 | `augment` | Applies noise, reverb, and speed augmentation; extracts features |
| 3 | `train` | 3-phase adaptive training (100 k steps by default) |
| 4 | `export` | Converts checkpoint to ONNX |
| 5 | `eval` | Generates DET curve, AUT score, and false-positive-per-hour metrics |

**Output** (written to `./output/<model_name>/`):

```
output/
└── hey_belvedere/
    ├── hey_belvedere.onnx   ← deploy this
    └── eval/
        ├── det_curve.png
        └── metrics.json
```

---

## Choosing adversarial negatives

Adversarial negatives are the most important factor in production quality. They train the model to reject sounds that are phonetically close to your wake word.

**Strategy:** break your wake word into syllables and think about what sounds similar at each position.

**Example — "hey belvedere" (/heɪ ˌbɛl.vɪ.ˈdɪr/):**

| Threat zone | Examples |
|-------------|---------|
| `[bɛl-]` onset | `hey bell`, `hey bella`, `hey belly`, `hey beloved`, `hey believer` |
| `[-vɪ-]` medial /v/ | `hey deliver`, `hey receiver`, `hey velvet` |
| `[-ˈdɪr]` ending | `hey chandelier`, `hey cavalier`, `hey pioneer`, `hey musketeer` |
| Wrong prefix | `they belvedere`, `say belvedere`, `okay belvedere` |
| Wrong cadence | `hey bella dear`, `hey bell a deer` |

**Always included automatically** (setup.sh adds these regardless):
- Bare name without "hey" (e.g. `belvedere`) — the most common false trigger
- `hey siri`, `hey alexa`, `okay google`, `hey google`, `hey cortana`

**Rule of thumb:** aim for 20–40 adversarial negatives. More is better up to a point; after ~50 the returns diminish.

---

## Config reference

Generated configs live in `configs/` and can be edited freely before training.

| Parameter | Default | Notes |
|-----------|---------|-------|
| `n_samples` | 30 000 | Samples per class. Use 5k–10k for experiments, 20k+ for production. |
| `n_samples_val` | 6 000 | Validation set (~20% of training). |
| `tts_batch_size` | 100 | Increase for more VRAM (50 for 8 GB, 100+ for 16 GB). |
| `augmentation.rounds` | 3 | Augmentation passes per sample. 1 for quick tests, 3 for production. |
| `model.model_size` | `medium` | `tiny`/`small`/`medium`/`large`. Use `large` for maximum accuracy. |
| `steps` | 100 000 | Training steps. 30k for experiments, 100k for production. |
| `target_fp_per_hour` | 0.1 | Target false positives per hour. Lower = stricter. |
| `max_negative_weight` | 3 000 | Higher = fewer false positives, may reduce recall. |

---

## Training multiple wake words

Run `setup.sh` once per wake word. Each run generates an independent config and the datasets (downloaded once) are shared:

```bash
bash setup.sh                                    # prompts for "hey skyler"
bash setup.sh                                    # prompts for "hey belvedere"

bash train.sh configs/hey_skyler_prod.yaml
bash train.sh configs/hey_belvedere_prod.yaml
```

---

## Estimated training time

On a Quadro RTX 5000 (16 GB) at 30 000 samples, 100 000 steps:

| Stage | Time |
|-------|------|
| Generate | ~20 min |
| Augment | ~30 min |
| Train | ~60–90 min |
| Export + Eval | ~5 min |
| **Total** | **~2–3 hours** |

---

## Using the model

The exported ONNX file is compatible with the LiveKit Agents SDK:

```python
from livekit.plugins.wakeword import WakeWordDetector

detector = WakeWordDetector(model_path="output/hey_belvedere/hey_belvedere.onnx")
```

See the [livekit-wakeword documentation](https://github.com/livekit/livekit-wakeword) for full integration details.
