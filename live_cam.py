"""Recognise actions live from the webcam with a trained model.

Run: uv run live_cam.py    Quit: press q in the video window.
"""

import os
import time
from collections import OrderedDict, deque
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must precede torch import

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.video import r2plus1d_18

# Settings to edit
MODEL = "r2plus1d"  # or "conv3d"
CAMERA = 0  # camera index
WINDOW_SECONDS = 4.0  # seconds of video the model looks at
EVERY = 8  # predict every N frames
SMOOTH = 3  # average the last N predictions

# Fixed by training
ROOT = Path(__file__).resolve().parent
NUM_FRAMES = 16
IMG_SIZE = 112
WEIGHTS = {"r2plus1d": "r2plus1d_best.pt", "conv3d": "conv3d_v2_best.pt"}
# Mean and std per RGB channel: Kinetics-400 for r2plus1d, our training clips for conv3d
STATS = {
    "r2plus1d": ((0.43216, 0.394666, 0.37645), (0.22803, 0.22145, 0.216989)),
    "conv3d": ((0.419, 0.401, 0.36), (0.264, 0.256, 0.264)),
}


# ---- Conv3D model, same layers as model_training.ipynb ----
def conv_block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True),
    )


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = conv_block(in_channels, out_channels, stride)
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
        )
        if in_channels == out_channels and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )

    def forward(self, x):
        return F.relu(self.conv2(self.conv1(x)) + self.shortcut(x))


class Res3DNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            OrderedDict(
                conv1=conv_block(3, 32, stride=(1, 2, 2)),
                pool1=nn.MaxPool3d((1, 2, 2)),
                layer1=nn.Sequential(ResBlock(32, 64)),
                layer2=nn.Sequential(ResBlock(64, 128, stride=2), ResBlock(128, 128)),
                layer3=nn.Sequential(ResBlock(128, 256, stride=2)),
                gap=nn.AdaptiveAvgPool3d(1),
            )
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def load_model(num_classes, device):
    """Build the chosen model and load its trained weights."""
    path = ROOT / "models" / WEIGHTS[MODEL]
    if not path.exists():
        raise SystemExit(f"{path} not found: run the {MODEL} training notebook first.")
    if MODEL == "conv3d":
        model = Res3DNet(num_classes)
    else:
        model = r2plus1d_18(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, num_classes))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


# ---- Frames to prediction, same preprocessing as testing in the notebooks ----
def center_crop(frame, height, width):
    top = (frame.shape[0] - height) // 2
    left = (frame.shape[1] - width) // 2
    return frame[top : top + height, left : left + width]


def prepare_frame(frame):
    """Crop to the 4:3 shape of the training videos, then to a 112x112 RGB image."""
    h, w = frame.shape[:2]
    frame = center_crop(frame, min(h, w * 3 // 4), min(w, h * 4 // 3))
    if MODEL == "conv3d":
        side = round(min(frame.shape[:2]) * 0.875)
        frame = center_crop(frame, side, side)
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    else:
        frame = cv2.resize(frame, (171, 128), interpolation=cv2.INTER_LINEAR)
        frame = frame[8:120, 30:142]  # centre 112x112, rounded like torchvision
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def make_clip(frames):
    """Pick 16 evenly spaced frames and return a (1, C, T, H, W) tensor."""
    picks = np.linspace(0, len(frames) - 1, NUM_FRAMES).round().astype(int)
    clip = np.stack([prepare_frame(frames[i]) for i in picks])  # (T, H, W, C)
    clip = torch.from_numpy(clip).permute(3, 0, 1, 2).float() / 255
    mean, std = (torch.tensor(s).view(3, 1, 1, 1) for s in STATS[MODEL])
    return ((clip - mean) / std).unsqueeze(0)


@torch.inference_mode()
def predict(model, frames, device):
    """Return the probability of each class."""
    return model(make_clip(frames).to(device)).softmax(dim=1)[0].cpu().numpy()


def draw_text(view, lines):
    cv2.rectangle(view, (0, 0), (330, 24 * len(lines) + 12), (0, 0, 0), -1)
    for i, text in enumerate(lines, start=1):
        color = (0, 255, 0) if i == 1 else (255, 255, 255)
        cv2.putText(view, text, (8, 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main():
    table = ROOT / "data" / "cleaned" / "train.csv"
    if not table.exists():
        raise SystemExit(f"{table} not found: run data_cleaning.ipynb first.")
    classes = sorted(pd.read_csv(table)["label"].unique())

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(len(classes), device)
    print(f"model {MODEL}, device {device}, press q in the video window to quit")

    camera = cv2.VideoCapture(CAMERA)
    if not camera.isOpened():
        raise SystemExit(
            f"Cannot open camera {CAMERA}. On macOS, allow camera access for your terminal in "
            "System Settings > Privacy & Security > Camera."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    buffer = deque()  # (time, frame) for the last WINDOW_SECONDS
    recent = deque(maxlen=SMOOTH)  # last few predictions
    lines = ["warming up..."]
    count = failed = 0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:  # the first reads can fail while the camera starts
                failed += 1
                if failed == 10:
                    print("camera stopped sending frames")
                    break
                time.sleep(0.1)
                continue
            failed = 0
            count += 1

            # Keep only the last few seconds of video
            now = time.perf_counter()
            buffer.append((now, frame))
            while now - buffer[0][0] > WINDOW_SECONDS:
                buffer.popleft()

            # Predict once the window is mostly full
            full = now - buffer[0][0] >= 0.8 * WINDOW_SECONDS
            if full and len(buffer) >= NUM_FRAMES and count % EVERY == 0:
                recent.append(predict(model, [f for _, f in buffer], device))
                probs = np.mean(recent, axis=0)
                top3 = probs.argsort()[::-1][:3]
                lines = [f"{classes[i]}  {probs[i]:.1%}" for i in top3]

            view = cv2.flip(frame, 1)  # mirror the preview only
            draw_text(view, lines)
            cv2.imshow("Action recognition", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
