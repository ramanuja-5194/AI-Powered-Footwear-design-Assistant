import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def tensor_to_image(tensor):
    tensor = tensor.clone().detach()
    
    if len(tensor.shape) == 4:
        tensor = tensor.squeeze(0)
    
    if tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)
        tensor = (tensor + 1) / 2
        tensor = torch.clamp(tensor, 0, 1)
        image_array = tensor.cpu().numpy()
    else:
        tensor = (tensor + 1) / 2
        tensor = torch.clamp(tensor, 0, 1)
        image_array = tensor.permute(1, 2, 0).cpu().numpy()
    
    image_array = (image_array * 255).astype(np.uint8)
    
    return Image.fromarray(image_array)

def image_to_tensor(image, device='cpu'):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    
    if image.mode != 'L' and image.mode != 'RGB':
        image = image.convert('L')
    
    image_array = np.array(image).astype(np.float32)
    
    if len(image_array.shape) == 2:
        image_array = image_array[np.newaxis, :]
    else:
        image_array = image_array.transpose(2, 0, 1)
    
    tensor = torch.from_numpy(image_array / 255.0)
    tensor = tensor * 2 - 1
    tensor = tensor.unsqueeze(0)
    
    return tensor.to(device)

def save_checkpoint(model, optimizer, epoch, loss, filepath):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")

def load_checkpoint(model, optimizer, filepath, device='cpu'):
    checkpoint = torch.load(filepath, map_location=device)

    # Model weights
    model.load_state_dict(checkpoint['model_state_dict'])

    # Optimizer (optional)
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # These may not exist in your SageMaker checkpoint
    epoch = checkpoint.get('epoch', -1)
    loss = checkpoint.get('loss', None)

    msg = f"Checkpoint loaded (epoch={epoch})"
    if loss is not None:
        msg += f", loss={loss:.4f}"

    print(msg)
    return epoch, loss

def visualize_batch(images, labels, class_names, num_images=8):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.flatten()
    
    for i in range(min(num_images, len(images))):
        img = images[i]
        if isinstance(img, torch.Tensor):
            img = tensor_to_image(img)
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(class_names[labels[i]])
        axes[i].axis('off')
    
    plt.tight_layout()
    return fig

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False