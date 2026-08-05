# -*- coding: utf-8 -*-
import glob
import os

# Fix for OpenMP runtime conflict under Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

# ==========================================
# 1. TWO-CLASS MAPPING (Charged Particles vs Photons)
# ==========================================
PDG_TO_LABEL = {
    11: 0,  # e-     -> Class 0 (Charged Particle e+/-)
    -11: 0,  # e+     -> Class 0 (Charged Particle e+/-)
    22: 1,  # gamma  -> Class 1 (Gamma Photon)
}

LABEL_TO_NAME = {0: "e+/-", 1: "gamma"}


# ==========================================
# 2. PYTORCH DATASET (128x128 Crop)
# ==========================================
class TimepixDataset(Dataset):

    def __init__(self, data_dir="dataset_matrices", crop_size=128):
        all_files = glob.glob(os.path.join(data_dir, "*.npz"))
        self.crop_size = crop_size
        self.files = []

        # Only retain non-empty matrix files
        for f in all_files:
            try:
                data = np.load(f)
                if np.max(data["matrix"]) > 0:
                    self.files.append(f)
            except Exception:
                continue

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filepath = self.files[idx]
        data = np.load(filepath)

        matrix = data["matrix"]
        pdg_id = int(data["particle_pdg"])

        # Crop to 128x128 size
        matrix_cropped = self._crop_around_max(matrix, self.crop_size)

        # Logarithmic normalization to preserve dE/dx dynamic range
        if matrix_cropped.max() > 0:
            matrix_cropped = np.log1p(matrix_cropped) / np.log1p(
                matrix_cropped.max()
            )

        tensor_img = torch.tensor(
            matrix_cropped, dtype=torch.float32
        ).unsqueeze(0)
        label = PDG_TO_LABEL.get(pdg_id, 0)

        return tensor_img, torch.tensor(label, dtype=torch.long)

    def _crop_around_max(self, img, size=128):
        """Crops a 128x128 window centered around the maximum hit point."""
        if np.max(img) == 0:
            return img[64:192, 64:192]

        max_idx = np.argmax(img)
        center_r, center_c = np.unravel_index(max_idx, img.shape)

        half = size // 2
        r_min = max(0, min(256 - size, center_r - half))
        c_min = max(0, min(256 - size, center_c - half))

        return img[r_min : r_min + size, c_min : c_min + size]


# ==========================================
# 3. CNN ARCHITECTURE
# ==========================================
class TimepixCNN(nn.Module):

    def __init__(self, num_classes=2):
        super(TimepixCNN, self).__init__()

        # Input tensor size: (1, 128, 128)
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

        # Classifier expecting 128 * 16 * 16 features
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
# 4. TRAINING LOOP
# ==========================================
def run_training():
    dataset = TimepixDataset(data_dir="dataset_matrices", crop_size=128)
    total_samples = len(dataset)

    train_size = int(0.6 * total_samples)
    val_size = int(0.2 * total_samples)
    test_size = total_samples - train_size - val_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Instantiate binary classification model
    model = TimepixCNN(num_classes=2).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=3, factor=0.5
    )

    EPOCHS = 20
    print(
        f"\n--- Starting 2-Class Training on [{device}] ({EPOCHS} Epochs) ---"
    )

    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct_train, total_train = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        train_acc = (
            100 * correct_train / total_train if total_train > 0 else 0.0
        )

        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_acc = 100 * correct_val / total_val if total_val > 0 else 0.0
        avg_loss = running_loss / len(train_loader)

        scheduler.step(val_acc)
        print(
            f"Epoch [{epoch+1:02d}/{EPOCHS}] | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}%"
        )

    torch.save(model.state_dict(), "timepix_cnn_model.pth")
    print(
        "\nSuccess: New binary classification model (2 classes) trained and saved!"
    )


if __name__ == "__main__":
    run_training()