# Action recognition

We clean human-action video clips, then train a convolutional network in PyTorch to recognize the action. The network is a Conv3D CNN built from `Conv3d`, batch norm, and pooling.

## Data

Download the dataset into `./data`:

```python
import kagglehub

# Download latest version
path = kagglehub.dataset_download(
    "ngoduy/dataset-video-for-human-action-recognition",
    output_dir="./data",
)

print("Path to dataset files:", path)
```

## What is this project for

We check that each clip's file, folder, and filename agree, and we drop rows whose label does not match the action written in the filename.

We then train a Conv3D network on short clips. Each example is a stack of frames, so the convolution has a time axis as well as height and width. PyTorch expects that stack as `(batch, channels, time, height, width)`.
