import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image
from torchvision import transforms
from PIL import Image

annotations_file = "annotations.csv"
img_dir = "output"

class LazyCropDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file, transform=None, target_transform=None):
        import pandas as pd
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        tensor = torch.load(row["path"])
        label = int(row["label"])

        # Convert to PIL Image for transforms
        img = transforms.ToPILImage()(tensor)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            label = self.target_transform(label)

        return img, label

class LazyMultiLabelCropDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file, transform=None, target_transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.target_transform = target_transform

        self.class_columns = self.df.columns[1:]
        self.num_classes = len(self.class_columns)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        tensor = torch.load(row["path"])

        # Convert to PIL Image for augmentation
        img = transforms.ToPILImage()(tensor)

        # Convert multi-hot label vector
        label = torch.tensor(row[self.class_columns].values.astype(float))

        if self.transform:
            img = self.transform(img)

        if self.target_transform:
            label = self.target_transform(label)

        return img, label


#deprecated
class MultiCropDataset(Dataset):
    def __init__(self, csv_file, crop_size=(510, 510), crops_per_image=2145, transform=None, label_to_idx=None):
        """
        csv_file: path to CSV file with columns [image_path, class]
        crop_size: (width, height)
        crops_per_image: number of crops per image
        transform: torchvision transforms
        label_to_idx: optional dict to map class names to integer labels
        """
        self.crop_size = crop_size
        self.crops_per_image = crops_per_image
        self.transform = transform

        # Load CSV with no header
        df = pd.read_csv(csv_file, header=None)

        # First column is path, second is class
        image_paths = df[0].tolist()
        class_names_raw = df[1].tolist()

        # Create label mapping if not given
        if label_to_idx is None:
            unique_classes = sorted(set(class_names_raw))
            self.label_to_idx = {cls_name: i for i, cls_name in enumerate(unique_classes)}
        else:
            self.label_to_idx = label_to_idx

        self.data = []
        for path, class_name in zip(image_paths, class_names_raw):
            label = self.label_to_idx[class_name]
            Image.MAX_IMAGE_PIXELS = None
            with Image.open(os.path.join("output", path)) as img:
                img = img.convert("RGB")
                w, h = img.size

                # Generate crops_per_image number of crop coordinates
                print(f"Generating {crops_per_image} crops for image: {path}")
                for i in range(crops_per_image):
                    top = (h - crop_size[1]) * i // max(1, crops_per_image - 1)
                    left = (w - crop_size[0]) * i // max(1, crops_per_image - 1)
                    self.data.append((path, left, top, label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        path, left, top, label = self.data[index]
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(os.path.join("output", path)) as img:
            img = img.convert("RGB")
            crop = img.crop((left, top, left + self.crop_size[0], top + self.crop_size[1]))
            if self.transform:
                crop = self.transform(crop)
            return crop, label

#deprecated
class BatchedCropDataset(Dataset):
    def __init__(self, metadata_csv, batch_dir):
        self.df = pd.read_csv(metadata_csv)
        self.batch_dir = batch_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        batch_path = os.path.join(self.batch_dir, row["batch_file"])
        label = int(row["label"])

        crops = torch.load(batch_path, map_location='cpu')
        crop = crops[torch.randint(0, crops.shape[0], (1,)).item()]
        return crop, label

#deprecated
class CustomImageDataset(Dataset):
    def __init__(self, annotations_file=annotations_file, img_dir=img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = read_image(img_path)
        label = self.img_labels.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            image = self.target_transform(label)
        return image, label
    