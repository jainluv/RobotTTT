# TTT

A small visuomotor learning project for the bimanual I2RT YAM robot. It uses top, left-wrist and right-wrist camera views together with the robot's 14D state to predict short joint-action chunks for the simulated `fruit_basket` task.

The project explores how **test-time-training (TTT) key-value binding and fast-weight updates** can help a robot policy use recent observations. The implementation is a compact, YAM-focused design inspired by ideas in NVIDIA RoboTTT.

## Approach

- A CNN encodes the three camera images.
- A state encoder processes the 14D robot observation.
- An ACT-style policy predicts action chunks as a baseline.
- A separate TTT-KVB policy forms queries, keys and values from observation features and updates a small fast-weight MLP over the recent observation window.
- Both policies are evaluated on held-out demonstration episodes, with metrics, plots, checkpoints and optional Weights & Biases logging.

The current setup predicts 16 future actions from a history of up to eight observations. Images are resized to 320×240 for training to fit a modest GPU.

## Relation to RoboTTT

RoboTTT applies TTT-KVB within a pretrained GR00T N1.7 robot VLA, with fast weights carried through the observation sequence and a long-sequence training recipe. This project takes the fast-weight / key-value-binding idea into a smaller YAM visuomotor policy, using a custom CNN and Transformer rather than a pretrained VLA.

At present, fast weights are initialized at the start of each policy forward call, updated over the supplied history window and then discarded. Training uses action regression. Persistent trajectory-level fast-weight state, TBPTT and RoboTTT's sequence action-forcing / flow-matching recipe are not part of the current experiment. These are the main directions for a closer follow-on implementation.

## Dataset and evaluation

Dataset: [sahilchat/srplb-wam-sim-demos](https://huggingface.co/datasets/sahilchat/srplb-wam-sim-demos)

The `fruit_basket` subset contains 100 successful scripted demonstrations at 30 Hz, with three camera streams and 14D state/action data. The dataset is useful for an initial imitation-learning study; successful replay of its demonstrations should not be confused with autonomous task success.

The current ACT-vs-TTT comparison has a limitation: ACT currently uses only the latest observation internally, while TTT uses the full history window. The results are therefore exploratory. A fairer ablation should provide identical history to both policies and compare ACT with ACT+TTT using the same visual encoder, action head and training setup.

The viewer compares predictions with recorded actions offline. Closed-loop MuJoCo evaluation, randomized object placements and basket-placement success rates remain future work.

## Project layout

```text
robotttt/
├── train_act_vs_ttt.py       # data loading, ACT/TTT models, training and evaluation
├── view_act_vs_ttt.py        # offline replay and action-prediction comparison
├── README.md
├── .gitignore
├── data/                     # metadata and episode Parquet files (local only)
├── dataset/                  # downloaded camera videos (local only)
├── outputs/                  # metrics, plots and model checkpoints (local only)
├── checkpoints/              # smoke-test / earlier checkpoints (local only)
└── wandb/                    # local W&B run files (local only)
```

The trainer looks for camera videos in both `data/` and `dataset/`; the video files do not need to be copied into the metadata folder.

## Setup and run

```bash
source .venv/bin/activate
uv pip install torch opencv-python pyarrow matplotlib wandb
wandb login
```

Check the dataset and cameras:

```bash
python train_act_vs_ttt.py --preview-only
```

Run a short smoke test:

```bash
python train_act_vs_ttt.py \
  --models both --steps 25 --batch-size 1 --eval-batch-size 1 \
  --history-len 8 --chunk-len 16 --image-width 256 --image-height 192 \
  --workers 0 --eval-every 25 --save-every 25 --log-every 5 \
  --out-dir outputs/act_vs_ttt_smoke
```

Run the longer experiment with W&B:

```bash
python train_act_vs_ttt.py \
  --models both --steps 5000 --batch-size 1 --eval-batch-size 1 \
  --history-len 8 --chunk-len 16 --image-width 320 --image-height 240 \
  --workers 2 --eval-every 250 --save-every 500 \
  --wandb --wandb-project yam-fruit-basket-act-vs-ttt
```

View a held-out episode after checkpoints have been saved:

```bash
python view_act_vs_ttt.py --episode 18
```

The trainer starts a new run; resuming from a previous checkpoint is not currently supported.
  

## References

- [RoboTTT project page](https://research.nvidia.com/labs/gear/robottt/)
- [RoboTTT paper](https://arxiv.org/abs/2607.15275)
- [YAM simulated demonstration dataset](https://huggingface.co/datasets/sahilchat/srplb-wam-sim-demos)
