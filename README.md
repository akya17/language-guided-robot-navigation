# Language-Guided Robot Navigation

A wheeled robot learns from human demonstrations to drive to a coloured flag named in an instruction, such as *"go to
the red flag"*, without hitting obstacles. It is never told where the flag is. It sees only what its sensors
measure: **one front camera, a planar LiDAR and its own wheel speeds**.

![The robot drives to the yellow, the blue and the red flag in the same arena](docs/demo.gif)

*The fine-tuned SmolVLA in an arena it has never seen, with three different instructions. Played at 4x speed. Orange:
the path it plans to drive. These are three successful runs; the success rates are below.*

The project covers the whole imitation-learning pipeline in MuJoCo simulation:

1. **Record:** drive the robot by keyboard or gamepad and store synchronised demonstrations as a LeRobot dataset.
2. **Prepare:** validate the recordings, split them by layout, normalise and augment them.
3. **Train:** an Action Chunking Transformer (ACT) written from scratch in PyTorch, and a fine-tuned
   vision-language-action model (SmolVLA).
4. **Evaluate:** let the trained policies drive in layouts they have never seen.

## Results

The policies drive in layouts that were held out from training, with new start poses.

| Policy | Reads the instruction | Tested on | Success | Collision | Timeout |
|---|---|---|---|---|---|
| **ACT**, temporal ensembling | no | 51 episodes, one flag | **72.5 %** | 13.7 % | 13.7 % |
| ACT, whole chunks of 20 actions | no | 51 episodes, one flag | 64.7 % | 21.6 % | 13.7 % |
| ACT, re-planning every 10 actions | no | 51 episodes, one flag | 58.8 % | 15.7 % | 25.5 % |
| **SmolVLA**, re-planning every 10 actions | yes | 82 episodes, one to three flags | **52.4 %** | 41.5 % | 6.1 % |

SmolVLA reaches 56.9 % (29 of 51) with one flag and 45.2 % (14 of 31) with two or three flags. The test sets are small:
the 95 % interval of the best ACT result is 59-83 %.

The numbers come from the original evaluation. Repeating it with this version of the code on a different computer (an
Apple-silicon Mac) gave 68.6 %, 62.7 % and 62.7 % for the three ACT rows and 48.8 % for SmolVLA, which is within the
statistical uncertainty.

## How it works

**The task.** Arenas of 5-7.5 m with random boxes, cylinders and one to three flags are generated from seeds. An
episode succeeds when the robot is within 30 cm of the correct flag. Touching anything or running out of time is a
failure. The policy outputs a forward speed and a turn rate 20 times per second.

**Data.** 202 demonstrations (46,668 frames) by human drivers, 122 with one flag and 80 with two or three. The split
keeps all recordings of a layout on the same side, so validation layouts are really new. A check rejects any dataset
whose observations contain goal information.

**ACT.** Predicts the next 20 actions (one second) at once, which reduces the build-up of small errors.

```
 camera ──► small CNN ─────────┐
 LiDAR  ──► circular 1D CNN ───┼──► transformer encoder ──► transformer decoder ──► next 20 actions
 latent z ─────────────────────┘                             (20 learned queries)
```

During training, a second encoder turns the demonstrated actions into the latent `z`, which lets the model represent
different ways around the same obstacle. At test time `z = 0`. With temporal ensembling, the robot predicts on every
step and averages all predictions for the current moment. The final model ignores the measured speed
(`use_state: false`).

**SmolVLA.** The pretrained [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) is fine-tuned on
the demonstrations. It has no LiDAR input, so there are three variants: camera only (A), LiDAR drawn as a second image
(B) and LiDAR distances added to the state (C). The published model is variant A, so it avoids obstacles by camera
alone.

## Getting started

You need Python 3.12 or newer. Python 3.12 is recommended: NumPy 2.2.6 on Python 3.14 silently corrupts some large
array subtractions. A test checks for this.

```bash
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/check_install.py        # checks the simulator, camera, dataset storage and viewer
python -m pytest
```

On macOS, use `mjpython` in place of `python` for anything that opens a window (`record_demos.py` and `--live`).

### Run the trained policies

Download the dataset and the ACT checkpoint from Hugging Face. SmolVLA is another 0.9 GB:

```bash
hf download res00M/agentic-robotics-group32-ex2 --include "dataset/*" --include "task3_act/*" --local-dir checkpoints
hf download res00M/agentic-robotics-group32-ex2 --include "task4_smolvla/*" --local-dir checkpoints
```

```bash
# watch ACT drive (add --live for a window instead of video files)
python scripts/visualize_policy.py --checkpoint checkpoints/task3_act/best.pt \
    --root checkpoints/dataset/magni_demos

# measure the success rates from the table
python scripts/eval_policy.py --checkpoint checkpoints/task3_act/best.pt \
    --root checkpoints/dataset/magni_demos --extra-variants 2
python scripts/eval_policy.py --checkpoint checkpoints/task4_smolvla/pretrained_model \
    --root checkpoints/dataset/magni_demos --extra-variants 2 --n-action-steps 10
```

### Train on your own demonstrations

```bash
python scripts/record_demos.py --operator me                        # one flag
python scripts/record_demos.py --operator me --split train_multi    # two or three flags
python scripts/validate_dataset.py
python scripts/make_splits.py

python scripts/train_act.py --name my_act

python scripts/make_vla_dataset.py --variant A
python scripts/train_smolvla.py --dataset data/magni_vla_A --name my_smolvla
```

| Key | Action |
|---|---|
| Arrow keys | Change speed and turn rate |
| Space | Stop the robot |
| 6 / 7 / 8 | Start / save / discard a recording |
| 9 / Enter | New start pose / next layout |

Fine-tuning SmolVLA needs a GPU. All settings are in [`configs/`](configs), and every script explains its options with
`--help`.

## Project structure

```
magni_il/sim/        arena generator, robot, LiDAR, camera and environment
magni_il/teleop/     keyboard and gamepad driving, recording session
magni_il/data/       dataset format, synchronised frames, instructions and recorder
magni_il/dataset/    validation, splits, normalisation, augmentation and data loaders
magni_il/policies/   ACT (model, training, execution) and SmolVLA (inputs, training, wrapper)
magni_il/eval/       closed-loop evaluation, metrics and videos
configs/             settings for the simulator, sensors, dataset and both policies
scripts/             command-line tools
tests/               model, dataset and simulator tests
assets/magni/        robot model
```

## Limitations

- The robot works in simulation only and has not been tested on real hardware.
- SmolVLA collides in 40-50 % of the episodes. The published model cannot use the LiDAR.
- With several flags, SmolVLA reached the right one in fewer than half of the episodes (14 of 31 in both
  evaluations), so following the instruction is not solved reliably.
- ACT cannot read the instruction, so it only works with a single flag.

## Credits

This started as a team project in a robotics course at the University of Stuttgart, where I worked on all parts of the
learning pipeline together with my teammates. The course provided the original simulator, viewer, evaluation and
command-line tools. For this version I restructured the project and added the tests.

- Robot model: [magni_robot](https://github.com/joseph-ruskiewicz/magni_robot), MIT
  ([licence](assets/magni/LICENSE), [source details](assets/magni/PROVENANCE.md))
- ACT: Zhao et al., [*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*](https://arxiv.org/abs/2304.13705), 2023
- SmolVLA: Shukor et al., [*SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics*](https://arxiv.org/abs/2506.01844), 2025
- [LeRobot](https://github.com/huggingface/lerobot) and [MuJoCo](https://github.com/google-deepmind/mujoco)
