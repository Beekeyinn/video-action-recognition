# Action recognition

We clean human-action video clips from UCF101, then train PyTorch networks to recognize the action in each clip. We train two kinds of model. The first is a Conv3D CNN built from `Conv3d`, batch norm, pooling, and residual blocks, trained from scratch on this dataset. The second is R(2+1)D-18, a network pretrained on Kinetics-400 that we fine-tune on UCF101. `live_cam.ipynb` runs a trained model on your webcam.

The slide deck that summarises the project is in `.cache/presentation/Action_Recognition_PyTorch.pptx`.

## Structure

```
data_cleaning.ipynb             clean the dataset
model_training.ipynb            Conv3D from scratch (PyTorch)
cam_conv3d.ipynb                Grad-CAM / LayerCAM for it
model_training_pretrained.ipynb R(2+1)D-18 fine-tuning (PyTorch)
cam_pretrained.ipynb            CAM maps for it
live_cam.ipynb                  live webcam demo
data/, models/                  git-ignored: dataset and trained weights
.cache/                         git-ignored: documents (report/) and slides (presentation/)
```

## Documents

- `.cache/report/PyTorch_Action_Recognition_Guide.pdf`
- `.cache/report/PyTorch_Action_Recognition_CAM_Guide.pdf`
- `.cache/report/Action_Recognition_Transfer_Learning.pdf` (PyTorch and TensorFlow)
- `.cache/presentation/Action_Recognition_PyTorch.pptx`

## Data

The dataset is the UCF101 packaging by matthewjansen on Kaggle, slug `matthewjansen/ucf101-action-recognition`. It holds 101 action classes, one folder per class inside each split. The raw clips are `.avi` files of about 320x240 pixels.

Download the dataset into `./data`:

```python
import kagglehub

path = kagglehub.dataset_download(
    "matthewjansen/ucf101-action-recognition",
    output_dir="./data",
)

print("Path to dataset files:", path)
```

After the download, `data/` should look like this:

```
data/
  train/, val/, test/     one folder per action class (101 each), each holding .avi clips
  train.csv, val.csv, test.csv
                          one row per clip: clip_name, clip_path, label
  cleaned/                written by data_cleaning.ipynb
```

The CSV files are the index that every notebook reads. `clip_name` has the form `v_{Action}_g{group}_c{clip}`, where `group` is the actor group from the original collection (groups 1 to 25). `clip_path` is relative to `data/`, for example `/train/Swing/v_Swing_g05_c02.avi`. The `data/` folder is git-ignored, so each machine downloads its own copy.

## Setup

Install the dependencies with `uv sync` from the project folder. This reads `pyproject.toml` and `uv.lock` and creates `.venv`. The dependencies include `torch` and `torchvision`; `torchvision` supplies the pretrained R(2+1)D-18 weights and its video transforms, so the pretrained notebook needs it. Open the notebooks with a Jupyter kernel that uses `.venv`. The recorded runs were trained on Apple's MPS device.

## Notebooks

Run `data_cleaning.ipynb` first. Then run a training notebook, and after it the CAM notebook that goes with it:

- `data_cleaning.ipynb` -> `model_training.ipynb` -> `cam_conv3d.ipynb`
- `data_cleaning.ipynb` -> `model_training_pretrained.ipynb` -> `cam_pretrained.ipynb`

The two training notebooks are independent of each other, so either can run first or be re-run alone. Each CAM notebook needs the weights file its training notebook writes into `models/`, and stops with a clear error if the file is missing.

1. **`data_cleaning.ipynb`** checks that each clip's file, folder, and filename agree. It drops clips whose label contradicts the action in the filename, opens every remaining clip to count the frames it can decode, and writes the cleaned tables and a per-clip stats file to `data/cleaned/`. It also writes `data/cleaned/audit.json`, a summary of what was kept and dropped.
2. **`model_training.ipynb`** trains the Conv3D CNN from scratch on the cleaned data (version 2 of that model). It reads `data/cleaned/`, trains the network, and runs the test evaluation. Results and figures appear in the notebook itself. The only file it writes is `models/conv3d_v2_best.pt`, the weights of the best validation epoch.
3. **`cam_conv3d.ipynb`** loads `models/conv3d_v2_best.pt` and draws Grad-CAM and LayerCAM maps for a few test clips, shown inline, so you can see which frames and regions each stage uses. It also checks Grad-CAM against classic CAM at the last stage. It writes nothing to disk.
4. **`model_training_pretrained.ipynb`** fine-tunes R(2+1)D-18, starting from Kinetics-400 weights, on the same cleaned data. It follows the same flow and writes `models/r2plus1d_best.pt`, the weights of the best epoch.
5. **`cam_pretrained.ipynb`** loads `models/r2plus1d_best.pt` and draws the same CAM figures for the fine-tuned network. It writes nothing to disk.

The four PyTorch notebooks are self-contained: each defines the code it uses, step by step, and the model-building cells and preprocessing settings are identical in a training notebook and its CAM notebook, so the saved weights load. The CAM notebooks keep only the evaluation paths of clip loading. Open them from the repo root; each notebook checks that it is in the folder holding `data/` and `models/`, and stops with a clear error if `data/cleaned/train.csv` is missing, in which case run `data_cleaning.ipynb` first.

The `models/` folder is git-ignored, so each machine produces its own weight files by running the training notebooks.

## Live webcam demo

`live_cam.ipynb` opens your webcam, keeps the last few seconds of frames, and every few frames classifies them with a trained PyTorch model. It draws the top-3 actions and their confidences on the live video, shown inline in the notebook.

Open `live_cam.ipynb` with the project's `.venv` kernel, edit the config cell (`MODEL` = `"r2plus1d"` or `"conv3d"`, `CAMERA`, `WINDOW_SECONDS`, `EVERY`, `SMOOTH`), and run all cells. Stop with the kernel Interrupt button; the camera is released.

- Prerequisites: `uv sync`, `data/cleaned/train.csv` (the class names are the sorted training labels, as in the notebooks), and the weights from training: `models/r2plus1d_best.pt` (`model_training_pretrained.ipynb`) or `models/conv3d_v2_best.pt` (`model_training.ipynb`). The notebook raises an error naming the missing file.
- Config: `CAMERA` is the camera index (default 0), `WINDOW_SECONDS` the seconds of video the 16 input frames are spread over (default 4), `EVERY` classifies every N captured frames (default 8), `SMOOTH` averages the last N predictions (default 3).
- On macOS, allow camera access for the app hosting Jupyter (terminal or VS Code) in System Settings > Privacy & Security > Camera; otherwise the camera cannot be opened.
- Device: MPS if available, else CUDA, else CPU. Inference runs in the capture loop, so the preview pauses briefly at each prediction; raise `EVERY` if it stutters.
- The models were trained on UCF101 (101 actions, 4:3 clips), so webcam predictions can be poor on actions outside those classes or with different framing. The notebook centre-crops frames to 4:3 before the training preprocessing. No webcam accuracy has been measured.

## Results

The numbers below are from the last full recorded runs, as listed in the "Recorded run" notes of the training notebooks and in the slides. `model_training.ipynb` keeps the v2 run's outputs. `model_training_pretrained.ipynb` keeps its results only in heading text (its test-cell outputs were cleared). The v1 row comes from an earlier notebook version. Re-running either training notebook on MPS gives slightly different numbers. Accuracy is top-1 unless the column says top-5. "Best val top-1" is the validation accuracy at the best epoch, whose weights are the ones evaluated on the test set.

| Model | Best val top-1 | Test top-1 | Test top-5 |
| --- | --- | --- | --- |
| Conv3D v1, from scratch | 44.9% | 44.2% | 77.1% |
| Conv3D v2, from scratch | 71.4% | 69.7% | 93.2% |
| Conv3D v2, TensorFlow/Keras, from scratch | 72.5% | 71.6% | 92.6% |
| R(2+1)D-18, Kinetics-400 fine-tuned | 98.9% | 99.2% | 100.0% |
| MoViNet-A0 (TF, Kinetics-600 transfer) | 98.7% | 98.2% | 100.0% |

The v1 row comes from an earlier version of the from-scratch notebook. The current `model_training.ipynb` trains only the v2 model.

The two TensorFlow rows (Conv3D v2 and MoViNet-A0) come from earlier notebooks that are no longer in the project. The Conv3D v2 row is from its best epoch (18 of 20). On this Mac, the TensorFlow/Metal run took 1,834 s per epoch on average, about 30.6 minutes including validation, and 36,677 s (about 10.2 hours) for 20 epochs. The PyTorch MPS run of the same recipe took 9,936 s (about 2.8 hours), so the TensorFlow run was about 3.7 times slower.

Every split contains clips from all 25 actor groups, so these scores overstate how well the models would do on new people or new scenes.

## What is this project for

We check that each clip's file, folder, and filename agree, and we drop rows whose label does not match the action written in the filename. The cleaned tables then feed both training notebooks.

Each training example is a stack of frames, so the convolution has a time axis as well as height and width. PyTorch expects that stack as `(batch, channels, time, height, width)`. The from-scratch model learns every weight from this dataset alone. The pretrained model starts from weights learned on Kinetics-400, a larger video dataset, and then adapts them to the 101 UCF101 classes.
