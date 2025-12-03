import os
import glob
import re
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import argparse

from models.stylegan.text_to_design import StyleGANTextToDesignModel
from utils.dataset import ZapposTextDataset
from utils.helpers import set_seed, tensor_to_image

from transformers import CLIPProcessor, CLIPModel

# -------- CLIP-guidance loss (wrap) --------
class CLIPLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def forward(self, images, texts):
        # images: in [-1,1] from generator -> scale to [0,1]
        images_proc = (images + 1) / 2
        inputs = self.processor(text=texts, images=images_proc, return_tensors="pt", padding=True).to(self.device)
        out = self.clip(**inputs)
        sim = torch.nn.functional.cosine_similarity(out.image_embeds, out.text_embeds)
        # return scalar loss to minimize
        return 1.0 - sim.mean()


# -------- checkpoint helpers --------
def find_latest_checkpoint(save_dir):
    pattern = os.path.join(save_dir, "text_to_design_epoch_*.pth")
    ckpts = glob.glob(pattern)
    if not ckpts:
        return None
    def epoch_of(p):
        m = re.search(r'epoch_(\d+)', os.path.basename(p))
        return int(m.group(1)) if m else -1
    return max(ckpts, key=epoch_of)


def train(
    epochs=100,
    batch_size=16,
    lr_g=1e-4,
    lr_d=4e-4,
    z_dim=512,
    text_embedding_dim=512,
    lambda_clip=5.0,
    device=None,
    save_dir="./checkpoints",
    data_dir="./data",
    image_size=128,
    resume_from_checkpoint=True
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs("./outputs/stylegan/text_to_design", exist_ok=True)

    # dataset / loader
    dataset = ZapposTextDataset(root_dir=data_dir, train=True, image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    model = StyleGANTextToDesignModel(text_embedding_dim=text_embedding_dim, z_dim=z_dim, w_dim=z_dim, image_channels=3).to(device)

    criterion_gan = nn.BCELoss()
    clip_loss = CLIPLoss(device)

    opt_g = optim.Adam(model.generator.parameters(), lr=lr_g, betas=(0.0, 0.99))
    opt_d = optim.Adam(model.discriminator.parameters(), lr=lr_d, betas=(0.0, 0.99))

    start_epoch = 0
    if resume_from_checkpoint:
        latest = find_latest_checkpoint(save_dir)
        if latest:
            print("Resuming from:", latest)
            ck = torch.load(latest, map_location=device)
            model.load_state_dict(ck["model_state_dict"])
            opt_g.load_state_dict(ck["optimizer_g_state_dict"])
            opt_d.load_state_dict(ck["optimizer_d_state_dict"])
            start_epoch = ck["epoch"]
            print("Resumed epoch:", start_epoch)

    print("Training on", len(dataset), "samples")
    for epoch in range(start_epoch, epochs):
        model.train()
        g_losses = []
        d_losses = []
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        for real_images, texts, labels in pbar:
            bsz = real_images.size(0)
            real_images = real_images.to(device)
            real_lbl = torch.ones(bsz, device=device)
            fake_lbl = torch.zeros(bsz, device=device)

            # encode text
            tokens = model.text_encoder.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                text_embeds = model.text_encoder(tokens)

            # ------- discriminator -------
            opt_d.zero_grad()
            real_out = model.discriminator(real_images, text_embeds)
            d_real = criterion_gan(real_out, real_lbl)

            z = torch.randn(bsz, z_dim, device=device)
            fake_images = model.generator(z, text_embeds)
            fake_out = model.discriminator(fake_images.detach(), text_embeds)
            d_fake = criterion_gan(fake_out, fake_lbl)

            d_loss = d_real + d_fake
            d_loss.backward()
            opt_d.step()

            # ------- generator -------
            opt_g.zero_grad()
            z = torch.randn(bsz, z_dim, device=device)
            fake_images = model.generator(z, text_embeds)
            fake_out = model.discriminator(fake_images, text_embeds)
            g_gan = criterion_gan(fake_out, real_lbl)

            g_clip = clip_loss(fake_images, texts)
            g_total = g_gan + lambda_clip * g_clip
            g_total.backward()
            opt_g.step()

            g_losses.append(g_total.item())
            d_losses.append(d_loss.item())
            pbar.set_postfix(G=f"{g_total.item():.3f}", D=f"{d_loss.item():.3f}")

        print(f"Epoch {epoch+1} -> G: {sum(g_losses)/len(g_losses):.4f}  D: {sum(d_losses)/len(d_losses):.4f}")

        # save checkpoint (every 5 epochs) and save a final file
        if (epoch + 1) % 5 == 0:
            ckpt_path = os.path.join(save_dir, f"text_to_design_epoch_{epoch+1}.pth")
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_g_state_dict": opt_g.state_dict(),
                "optimizer_d_state_dict": opt_d.state_dict(),
            }, ckpt_path)
            print("Saved checkpoint:", ckpt_path)

        # also save a rolling final each epoch (optional)
        final_path = os.path.join(save_dir, "text_to_design_final.pth")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_g_state_dict": opt_g.state_dict(),
            "optimizer_d_state_dict": opt_d.state_dict(),
        }, final_path)

    print("Training completed. Final saved to:", final_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr_g", type=float, default=1e-4)
    parser.add_argument("--lr_d", type=float, default=4e-4)
    parser.add_argument("--z_dim", type=int, default=512)
    parser.add_argument("--text_embedding_dim", type=int, default=512)
    parser.add_argument("--lambda_clip", type=float, default=5.0)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        z_dim=args.z_dim,
        text_embedding_dim=args.text_embedding_dim,
        lambda_clip=args.lambda_clip,
        device="cuda" if torch.cuda.is_available() else "cpu",
        save_dir=args.save_dir,
        data_dir=args.data_dir,
        image_size=args.image_size,
        resume_from_checkpoint=args.resume,
    )
