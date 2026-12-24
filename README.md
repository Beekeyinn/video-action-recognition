# Action recognition

We train PyTorch models to recognise 101 human actions in short video clips from UCF101. One model is a 3D CNN trained from scratch. The other is R(2+1)D-18, pretrained on Kinetics-400 and fine-tuned on UCF101.

## Files

| File | Purpose |
| --- | --- |
| `data_cleaning.ipynb` | Checks the clips and removes wrongly labelled ones |
| `model_training.ipynb` | Trains the 3D CNN from scratch |
| `model_training_pretrained.ipynb` | Fine-tunes R(2+1)D-18 |
| `live_cam.py` | Recognises actions live from the webcam |

## How to run

1. Install the dependencies: `uv sync`, and Graphviz for the model diagrams: `brew install graphviz`
2. Download [UCF101 from Kaggle](https://www.kaggle.com/datasets/matthewjansen/ucf101-action-recognition) into `data/`.
3. Run `data_cleaning.ipynb`, then either training notebook. The trained weights are saved in `models/`.
4. Start the webcam demo: `uv run live_cam.py` (press `q` to quit). It uses R(2+1)D-18 by default; set `MODEL` at the top of the file to use the 3D CNN.

`data/` and `models/` are not in git.

## Results

| Model | Test top-1 | Test top-5 |
| --- | --- | --- |
| 3D CNN, from scratch | 69.7% | 93.2% |
| R(2+1)D-18, fine-tuned | 99.2% | 100.0% |

The same people appear in the training and test clips, so expect lower accuracy on new people and scenes.
