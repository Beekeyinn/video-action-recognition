# Action recognition

We clean human-action video clips from UCF101, then train PyTorch networks to recognize the action in each clip. We train two kinds of model. The first is a Conv3D CNN built from `Conv3d`, batch norm, pooling, and residual blocks, trained from scratch on this dataset. The second is R(2+1)D-18, a network pretrained on Kinetics-400 that we fine-tune on UCF101. A TensorFlow/Metal port of the from-scratch model is included too.

The slide deck that summarises the project is in `presentation/Action_Recognition.pptx`.

## Documents

- `report/PyTorch_Action_Recognition_Guide.pdf`
- `report/PyTorch_Action_Recognition_CAM_Guide.pdf`
- `report/Action_Recognition_Transfer_Learning.pdf`
- `report/Action_Recognition_Guide.pdf` (TensorFlow)
- `report/Action_Recognition_CAM_Guide.pdf` (TensorFlow)
- `presentation/Action_Recognition_PyTorch.pptx`
- `presentation/Action_Recognition.pptx` (TensorFlow deck: data cleaning through training and testing)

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

### TensorFlow environment

TensorFlow lives in a separate environment. `tensorflow-metal` 1.2.0 is run with TensorFlow 2.18.1, which requires `numpy<2.1`. The project environment pins `numpy>=2.5.5` in `pyproject.toml`, so TensorFlow gets its own environment. Create it from the project folder:

```bash
uv venv .venv-tf --python 3.12
uv pip install --python .venv-tf/bin/python -r requirements-tf.txt
.venv-tf/bin/python -m ipykernel install --user --name action-recognition-tf --display-name "Python 3.12 (TensorFlow Metal)"
```

Select the `Python 3.12 (TensorFlow Metal)` kernel for the TensorFlow notebooks.

## Notebooks

Run `data_cleaning.ipynb` first. Then run a training notebook from `torch/`, and after it the CAM notebook that goes with it:

- `data_cleaning.ipynb` -> `torch/model_training.ipynb` -> `torch/cam_conv3d.ipynb`
- `data_cleaning.ipynb` -> `torch/model_training_pretrained.ipynb` -> `torch/cam_pretrained.ipynb`

The two training notebooks are independent of each other, so either can run first or be re-run alone. Each CAM notebook needs the weights file its training notebook writes into `models/`, and stops with a clear error if the file is missing.

1. **`data_cleaning.ipynb`** checks that each clip's file, folder, and filename agree. It drops clips whose label contradicts the action in the filename, opens every remaining clip to count the frames it can decode, and writes the cleaned tables and a per-clip stats file to `data/cleaned/`. It also writes `data/cleaned/audit.json`, a summary of what was kept and dropped.
2. **`torch/model_training.ipynb`** trains the Conv3D CNN from scratch on the cleaned data (version 2 of that model). It reads `data/cleaned/`, trains the network, and runs the test evaluation. Results and figures appear in the notebook itself. The only file it writes is `models/conv3d_v2_best.pt`, the weights of the best validation epoch.
3. **`torch/cam_conv3d.ipynb`** loads `models/conv3d_v2_best.pt` and draws Grad-CAM and LayerCAM maps for a few test clips, shown inline, so you can see which frames and regions each stage uses. It also checks Grad-CAM against classic CAM at the last stage. It writes nothing to disk.
4. **`torch/model_training_pretrained.ipynb`** fine-tunes R(2+1)D-18, starting from Kinetics-400 weights, on the same cleaned data. It follows the same flow and writes `models/r2plus1d_best.pt`, the weights of the best epoch.
5. **`torch/cam_pretrained.ipynb`** loads `models/r2plus1d_best.pt` and draws the same CAM figures for the fine-tuned network. It writes nothing to disk.

The four PyTorch notebooks are self-contained: each defines the code it uses, step by step, and the model-building cells and preprocessing settings are identical in a training notebook and its CAM notebook, so the saved weights load. The CAM notebooks keep only the evaluation paths of clip loading. Open them from `torch/` in the repo; each notebook finds the repo root, which holds `data/` and `models/`, and stops with a clear error if `data/cleaned/train.csv` is missing, in which case run `data_cleaning.ipynb` first.

The `models/` folder is git-ignored, so each machine produces its own weight files by running the training notebooks.

### TensorFlow notebooks

The TensorFlow version repeats the Conv3D v2 recipe from scratch in TensorFlow/Keras, running on the Apple GPU through Metal. Run the notebooks in this order, using the TensorFlow kernel:

1. **`model_training_tf.ipynb`** trains the same v2 from-scratch model in TensorFlow/Keras. It saves `models/conv3d_v2_tf_best.weights.h5`, the weights of the best validation epoch.
2. **`cam_tf.ipynb`** loads `models/conv3d_v2_tf_best.weights.h5` and draws Grad-CAM and LayerCAM maps, in the same way as `torch/cam_conv3d.ipynb`.
3. **`transfer_learning.ipynb`** fine-tunes MoViNet-A0, pretrained on Kinetics-600, on the same cleaned data. It runs in its own `.venv-tl` environment (`requirements-tl.txt`, kernel `Python 3.12 (TF transfer learning)`) and writes `models/movinet_a0_tl_best.weights.h5`.

Both notebooks are self-contained: each defines the model-building code itself, step by step, and the model cells are identical so the saved weights load in the CAM notebook. Run them from the repo root, which holds `data/cleaned/train.csv`. If that file is missing, the notebook stops with an error that asks you to open it from the repo root and run `data_cleaning.ipynb` first.

## Results

The numbers below are from the last full recorded runs, as listed in the "Recorded run" notes of the training notebooks and in the slides. `torch/model_training.ipynb` keeps the v2 run's outputs. `torch/model_training_pretrained.ipynb` keeps its results only in heading text (its test-cell outputs were cleared). The v1 row comes from an earlier notebook version. Re-running either training notebook on MPS gives slightly different numbers. Accuracy is top-1 unless the column says top-5. "Best val top-1" is the validation accuracy at the best epoch, whose weights are the ones evaluated on the test set.

| Model | Best val top-1 | Test top-1 | Test top-5 |
| --- | --- | --- | --- |
| Conv3D v1, from scratch | 44.9% | 44.2% | 77.1% |
| Conv3D v2, from scratch | 71.4% | 69.7% | 93.2% |
| Conv3D v2, TensorFlow/Keras, from scratch | 72.5% | 71.6% | 92.6% |
| R(2+1)D-18, Kinetics-400 fine-tuned | 98.9% | 99.2% | 100.0% |
| MoViNet-A0 (TF, Kinetics-600 transfer) | 98.7% | 98.2% | 100.0% |

The v1 row comes from an earlier version of the from-scratch notebook. The current `model_training.ipynb` trains only the v2 model.

The TensorFlow row comes from the stored outputs of `model_training_tf.ipynb`, at its best epoch (18 of 20). On this Mac, the TensorFlow/Metal run took 1,834 s per epoch on average, about 30.6 minutes including validation, and 36,677 s (about 10.2 hours) for 20 epochs. The PyTorch MPS run of the same recipe took 9,936 s (about 2.8 hours), so the TensorFlow run was about 3.7 times slower.

Every split contains clips from all 25 actor groups, so these scores overstate how well the models would do on new people or new scenes.

## What is this project for

We check that each clip's file, folder, and filename agree, and we drop rows whose label does not match the action written in the filename. The cleaned tables then feed both training notebooks.

Each training example is a stack of frames, so the convolution has a time axis as well as height and width. PyTorch expects that stack as `(batch, channels, time, height, width)`. The from-scratch model learns every weight from this dataset alone. The pretrained model starts from weights learned on Kinetics-400, a larger video dataset, and then adapts them to the 101 UCF101 classes.
