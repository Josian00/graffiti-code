import os
import PIL
import torch
from torchvision import transforms
from torchvision.transforms import v2

PATH = "F:/crops_active-test"

transform = v2.Compose([
            #v2.RandomHorizontalFlip(1),
            #v2.RandomVerticalFlip(1),
            #v2.RandomRotation(45),
            #v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            #v2.ToImage(),
            #v2.ToDtype(torch.float32, scale=True),
            v2.GaussianNoise(),
            #v2.Normalize(mean=[0.485, 0.456, 0.406],
            #            std=[0.229, 0.224, 0.225])
            #, v2.Resize((518,518), interpolation=v2.InterpolationMode.BILINEAR)  # Resize to 518x518
        ])

for file in os.listdir(PATH):
    if file.endswith(".pt"):
        try:
            tensor = torch.load(os.path.join(PATH, file))
            print(f"Loaded {file}: {tensor.shape}")
            img = transforms.ToPILImage()(tensor)
            img.save(os.path.join(PATH, file.replace(".pt", ".jpg")))
            transformed_tensor = transform(tensor)
            img2 = transforms.ToPILImage()(transformed_tensor)
            img2.save(os.path.join(PATH, file.replace(".pt", "_transformed.jpg")))
        except Exception as e:
            print(f"Failed to load {file}: {e}")
            continue
