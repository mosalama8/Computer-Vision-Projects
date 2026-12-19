from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import models, transforms
from src.common import load_labels

class LeafDataset(Dataset):
    def __init__(self, csv_path, class_to_idx, train=False, image_size=224):
        import pandas as pd
        self.df = pd.read_csv(csv_path)
        self.class_to_idx = class_to_idx
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip() if train else transforms.Lambda(lambda x: x),
            transforms.RandomRotation(12) if train else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row.filepath).convert("RGB")
        return self.transform(image), self.class_to_idx[row.label]

def build_model(num_classes, pretrained=True, freeze_backbone=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def make_loader(csv_path, class_to_idx, batch_size=16, train=False, image_size=224):
    ds = LeafDataset(csv_path, class_to_idx, train=train, image_size=image_size)
    return DataLoader(ds, batch_size=batch_size, shuffle=train,
                      num_workers=0, pin_memory=torch.cuda.is_available())

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_cnn(model_path, labels_path, device=None):
    classes = load_labels(labels_path)
    device = device or get_device()
    model = build_model(len(classes), pretrained=False, freeze_backbone=False)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, classes, device

def predict_cnn_image(image_path, model, classes, device, image_size=224):
    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert("RGB")
    x = tfm(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    order = probs.argsort()[::-1]
    return [(classes[i], float(probs[i])) for i in order]
