# -*- coding: utf-8 -*-
import glob
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

# ==========================================
# 1. TWO-CLASS MAPPING
# ==========================================
PDG_TO_LABEL = {11: 0, -11: 0, 22: 1}  # 0: e+/e-, 1: gamma
LABEL_TO_NAME = {0: "e+/-", 1: "gamma"}


# ==========================================
# 2. PYTORCH DATASET (128x128 Crop)
# ==========================================
class TimepixDataset(Dataset):

    def __init__(self, data_dir="dataset_matrices", crop_size=128):
        all_files = glob.glob(os.path.join(data_dir, "*.npz"))
        self.crop_size = crop_size
        self.files = [
            f for f in all_files if np.max(np.load(f)["matrix"]) > 0
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filepath = self.files[idx]
        data = np.load(filepath)

        matrix = data["matrix"]
        pdg_id = int(data["particle_pdg"])

        matrix_cropped = self._crop_around_max(matrix, self.crop_size)

        if matrix_cropped.max() > 0:
            matrix_cropped = np.log1p(matrix_cropped) / np.log1p(
                matrix_cropped.max()
            )

        tensor_img = torch.tensor(
            matrix_cropped, dtype=torch.float32
        ).unsqueeze(0)
        label = PDG_TO_LABEL.get(pdg_id, 0)
        tensor_label = torch.tensor(label, dtype=torch.long)

        return tensor_img, tensor_label, filepath

    def _crop_around_max(self, img, size=128):
        if np.max(img) == 0:
            return img[64:192, 64:192]

        max_idx = np.argmax(img)
        center_r, center_c = np.unravel_index(max_idx, img.shape)

        half = size // 2
        r_min = max(0, min(256 - size, center_r - half))
        c_min = max(0, min(256 - size, center_c - half))

        return img[r_min : r_min + size, c_min : c_min + size]


# ==========================================
# 3. CNN ARCHITECTURE (2 Classes)
# ==========================================
class TimepixCNN(nn.Module):

    def __init__(self, num_classes=2):
        super(TimepixCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # -> (32, 64, 64)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # -> (64, 32, 32)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # -> (128, 16, 16)
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ==========================================
# 4. TEST SET EVALUATION (2x2)
# ==========================================
def evaluate_and_predict():
    model_path = "timepix_cnn_model.pth"
    dataset_path = "dataset_matrices"

    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found.")
        return

    dataset = TimepixDataset(data_dir=dataset_path, crop_size=128)
    total_samples = len(dataset)

    train_size = int(0.6 * total_samples)
    val_size = int(0.2 * total_samples)
    test_size = total_samples - train_size - val_size

    generator = torch.Generator().manual_seed(42)
    _, _, test_dataset = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )

    dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TimepixCNN(num_classes=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    y_true, y_pred = [], []
    print(
        f"--- Evaluating model on {len(test_dataset)} unseen TEST events ---"
    )

    with torch.no_grad():
        for images, labels, paths in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            y_true.append(labels.item())
            y_pred.append(predicted.item())

    # 2x2 Confusion Matrix
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")

    classes = [LABEL_TO_NAME[i] for i in range(2)]
    ax.set_xticks(np.arange(2))
    ax.set_yticks(np.arange(2))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("AI Prediction")
    ax.set_ylabel("Ground Truth (G4Beamline)")
    ax.set_title("2-Class Confusion Matrix (Test Set)")

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )

    plt.tight_layout()
    plt.savefig("confusion_matrix_test_2classes.png", dpi=300)
    plt.show()

    # Visual examples
    fig, axes = plt.subplots(1, min(3, len(test_dataset)), figsize=(12, 4))
    if len(test_dataset) == 1:
        axes = [axes]

    for i, (images, labels, paths) in enumerate(dataloader):
        if i >= 3:
            break
        images = images.to(device)
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)

        img_np = images[0, 0].cpu().numpy()
        pred_name = LABEL_TO_NAME[predicted_class.item()]
        true_name = LABEL_TO_NAME[labels.item()]
        conf_val = confidence.item() * 100

        axes[i].imshow(img_np, cmap="inferno")
        color = "green" if pred_name == true_name else "red"
        axes[i].set_title(
            f"True: {true_name} | AI: {pred_name}\nConfidence: {conf_val:.1f}%",
            color=color,
        )
        axes[i].axis("off")

    plt.suptitle("2-Class Predictions on Test Set", fontsize=14)
    plt.tight_layout()
    plt.savefig("predictions_test_exemples_2classes.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    evaluate_and_predict()