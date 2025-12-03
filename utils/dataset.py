import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pickle
import os

class ZapposTextDataset(Dataset):
    def __init__(self, root_dir='./data', train=True, transform=None, image_size=128):
        self.root_dir = root_dir
        self.image_size = image_size
        
        split_path = os.path.join(root_dir, 'train_test_split.pkl')
        with open(split_path, 'rb') as f:
            split_info = pickle.load(f)
        
        self.image_paths = split_info['train_paths'] if train else split_info['test_paths']
        
        metadata_path = os.path.join(root_dir, 'metadata.pkl')
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        self.categories = metadata['categories']
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transform
        
        self.text_templates = [
            'a photo of {}',
            'a rendering of {}',
            'a cropped photo of {}',
            'the photo of {}',
            'a photo of clean {}',
            'a photo of stylish {}',
            'a dark photo of {}',
            'a photo of my {}',
            'a photo of cool {}',
            'a close-up photo of {}',
            'a bright photo of {}',
            'a photo of fashionable {}',
            'a good photo of {}',
            'a photo of one pair of {}',
            'a rendition of {}',
            'a photo of nice {}',
            'a photo of elegant {}',
            'a photo of modern {}',
            'a professional photo of {}',
            'a studio photo of {}',
        ]
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = torch.randn(3, self.image_size, self.image_size)
        
        category_idx = np.random.randint(0, len(self.categories))
        category_name = self.categories[category_idx]
        
        template = np.random.choice(self.text_templates)
        text = template.format(category_name.lower())
        
        return image, text, category_idx

class ZapposStyleTransferDataset(Dataset):
    def __init__(self, root_dir='./data', train=True, image_size=128):
        self.root_dir = root_dir
        self.image_size = image_size
        
        split_path = os.path.join(root_dir, 'train_test_split.pkl')
        with open(split_path, 'rb') as f:
            split_info = pickle.load(f)
        
        self.image_paths = split_info['train_paths'] if train else split_info['test_paths']
        
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        content_path = self.image_paths[idx]
        
        style_idx = np.random.randint(0, len(self.image_paths))
        style_path = self.image_paths[style_idx]
        
        try:
            content_image = Image.open(content_path).convert('RGB')
            content_image = self.transform(content_image)
        except Exception as e:
            print(f"Error loading content image {content_path}: {e}")
            content_image = torch.randn(3, self.image_size, self.image_size)
        
        try:
            style_image = Image.open(style_path).convert('RGB')
            style_image = self.transform(style_image)
        except Exception as e:
            print(f"Error loading style image {style_path}: {e}")
            style_image = torch.randn(3, self.image_size, self.image_size)
        
        return content_image, style_image, idx, style_idx

class ZapposRecommenderDataset(Dataset):
    def __init__(self, root_dir='./data'):
        interactions_file = os.path.join(root_dir, 'user_interactions.npy')
        self.interactions = np.load(interactions_file)
        
        self.num_users = int(self.interactions[:, 0].max()) + 1
        self.num_items = int(self.interactions[:, 1].max()) + 1
    
    def __len__(self):
        return len(self.interactions)
    
    def __getitem__(self, idx):
        user_id = int(self.interactions[idx, 0])
        item_id = int(self.interactions[idx, 1])
        rating = float(self.interactions[idx, 2])
        
        return user_id, item_id, rating