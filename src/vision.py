"""Screenshot classifier: CNN construction (transfer learning), image preprocessing and prediction."""

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

IMAGE_SIZE = (256, 384)  # height x width: keeps the roughly 2:3 shape of a terminal window
IMAGENET_MEAN = [0.485, 0.456, 0.406]  # the pretrained networks expect inputs normalized like ImageNet
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def build_model(architecture, num_classes, pretrained=True):
    """Load a CNN pretrained on ImageNet and replace its 1000-class output layer with a new head."""
    if architecture == "EfficientNet-B0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, num_classes))
    elif architecture == "ResNet-50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    return model


def head(model):
    """The new classification layers."""
    return model.fc if isinstance(model, models.ResNet) else model.classifier


def save_classifier(model, architecture, classes, path):
    torch.save({"architecture": architecture, "classes": classes, "state_dict": model.state_dict()}, path)


def load_classifier(path, device="cpu"):
    """Return (model, class names) from a file written by save_classifier."""
    checkpoint = torch.load(path, map_location=device)
    model = build_model(checkpoint["architecture"], len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["classes"]


@torch.no_grad()
def predict_image(model, classes, image, device="cpu"):
    """Return [(class, probability), ...] sorted from most to least likely. `image` is a path or a PIL image."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    batch = eval_transform(image.convert("RGB")).unsqueeze(0).to(device)
    probabilities = torch.softmax(model(batch), dim=1)[0].cpu().tolist()
    return sorted(zip(classes, probabilities), key=lambda pair: -pair[1])
