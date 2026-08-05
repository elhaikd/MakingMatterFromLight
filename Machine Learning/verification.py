# -*- coding: utf-8 -*-
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


# 1. CNN ARCHITECTURE
class TimepixCNN(nn.Module):

    def __init__(self, num_classes=3):
        super(TimepixCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(32 * 16 * 16, 64)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu3(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# 2. PREPROCESSING FUNCTIONS
def crop_around_center(img, size=64):
    rows, cols = np.where(img > 0)
    if len(rows) == 0:
        center_r, center_c = 128, 128
    else:
        center_r, center_c = int(np.mean(rows)), int(np.mean(cols))

    half = size // 2
    r_min = max(0, min(256 - size, center_r - half))
    c_min = max(0, min(256 - size, center_c - half))
    return img[r_min : r_min + size, c_min : c_min + size]


# 3. SINGLE MATRIX INFERENCE FUNCTION
def predict_file(filepath, model_path="timepix_cnn_model.pth"):
    LABEL_MAP = {0: "e- (Electron)", 1: "e+ (Positron)", 2: "gamma (Photon)"}
    PDG_MAP = {11: "e- (Electron)", -11: "e+ (Positron)", 22: "gamma (Photon)"}

    # Load .npz matrix
    data = np.load(filepath)
    matrix = data["matrix"]
    pdg_id = int(data["particle_pdg"]) if "particle_pdg" in data else None
    real_particle = PDG_MAP.get(pdg_id, "Unknown")

    # Preprocessing (Crop + Normalization + Tensor)
    cropped = crop_around_center(matrix, size=64)
    if cropped.max() > 0:
        cropped_norm = cropped / cropped.max()
    else:
        cropped_norm = cropped

    tensor_img = (
        torch.tensor(cropped_norm, dtype=torch.float32)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    # Load Model and Run Inference
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TimepixCNN(num_classes=3).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        output = model(tensor_img.to(device))
        probabilities = torch.softmax(output, dim=1)[0]
        pred_class = torch.argmax(probabilities).item()
        confidence = probabilities[pred_class].item() * 100

    # Display console outputs
    print("\n================ TEST RESULTS ================")
    print(f"Analyzed File     : {os.path.basename(filepath)}")
    print(f"Ground Truth      : {real_particle}")
    print(f"CNN Prediction    : {LABEL_MAP[pred_class]}")
    print(f"Confidence Level  : {confidence:.2f}%")
    print("----------------------------------------------")
    print("Detailed Probabilities:")
    for i, name in LABEL_MAP.items():
        print(f"  - {name:<16} : {probabilities[i].item()*100:.2f}%")
    print("==============================================\n")

    # Plot display
    plt.figure(figsize=(5, 5))
    plt.imshow(cropped_norm, cmap="inferno")
    plt.title(
        f"True: {real_particle}\nAI: {LABEL_MAP[pred_class]} ({confidence:.1f}%)"
    )
    plt.colorbar(label="Normalized Intensity")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    test_file = "dataset_matrices/event_5_P-11_E175.125_T85.0.npz"

    if os.path.exists(test_file):
        predict_file(test_file)
    else:
        print(
            f"File '{test_file}' does not exist. Please specify a valid .npz file."
        )