# Segmentation files: what each one does

## New files

| File | What it does |
|---|---|
| `tools/seg_utils.py` | Shared helpers for the segmentation tools: the 4 arm parts and their Sapiens class numbers, rotating points between the video and the head-up crop, the crop box around the swimmer, and measuring a part mask's centre, direction (cos 2θ, sin 2θ) and elongation. |
| `tools/extract_swimming_seg.py` | Runs Sapiens on one video. Each frame inside a usable cycle is turned head-up, cropped around the tracked swimmer and segmented. Saves `<video>.npz` with 8 numbers per arm part per frame. With `--pilot`, it also writes the overlay video, a per-frame CSV and a summary JSON for checking the masks. |
| `tools/summarize_seeds.py` | Reads the training logs of several seeds and prints each seed's best validation scores plus the average ± std, per run (e.g. P1 vs. P0-mirror). |
| `pyskl/datasets/pipelines/seg_related.py` | Two pipeline steps. `MirrorToLabelledSide` swaps left/right joints for `rside` cycles, so the labelled arm is always in the left-joint slots. `MergePartNodes` adds the 4 arm parts as nodes 17–20 (labelled upper arm, labelled forearm, other upper arm, other forearm), with 8 channels per node. |
| `configs_stgcn/stgcn_swimming_errors_parts.py` | **P1**: the 21-node model with the arm-part nodes. Starts from the NTU120 checkpoint with blocks 1–8 frozen, and uses the joints / parts side-by-side head. |
| `configs_stgcn/stgcn_swimming_errors_mirror.py` | **P0-mirror**: the original 17-joint model plus only the mirroring step. Same checkpoint, freeze, data file and training settings as P1, so the difference between them is the segmentation. |

## Changed files

| File | Change |
|---|---|
| `tools/build_dataset_direct.py` | Renamed from `build_swimming_dataset_error.py`. New `--seg-dir`: each cycle also gets its `part_feat` (frames × 4 parts × 8 numbers) from the segmentation npz. |
| `pyskl/utils/graph.py` | New `coco_parts` layout: the 17 coco joints plus the 4 part nodes. Parts link only to each other (upper arm–forearm), never to the joints. |
| `pyskl/models/gcns/stgcn.py` | Loading a pretrained checkpoint (`pretrained=`) now fills in the extra nodes and input channels when the model is bigger than the checkpoint, and stops with an error on anything that doesn't fit. New `frozen_blocks=`: the listed blocks get no training and keep their batch-norm statistics fixed. |
| `pyskl/models/heads/simple_head.py` | New `GCNHeadSplit`: averages the joints and the part nodes separately and puts the two side by side (512 numbers) before the classifier. |
| `pyskl/core/evaluation.py`, `pyskl/datasets/base.py` | Adds the `f1_macro` validation metric. |
| `pyskl/datasets/pipelines/__init__.py` | Registers the new pipeline steps. |
| `tools/train.py` | New `--work-dir`, so each seed can be saved in its own folder. |
