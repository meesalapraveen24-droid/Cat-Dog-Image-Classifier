import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

print("Starting Prediction Program...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("models/catdog_model.pth", map_location=device))
model.to(device)
model.eval()

classes = ["Cat", "Dog"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

image_path = input("Enter image path: ")

image = Image.open(image_path).convert("RGB")
image = transform(image)
image = image.unsqueeze(0).to(device)

with torch.no_grad():
    output = model(image)
    _, predicted = torch.max(output, 1)

print("Prediction:", classes[predicted.item()])