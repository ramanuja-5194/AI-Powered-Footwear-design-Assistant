import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer
import numpy as np

class TextEncoder(nn.Module):
    def __init__(self, embedding_dim=512):
        super(TextEncoder, self).__init__()
        
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
        
        for param in self.text_model.parameters():
            param.requires_grad = False
        
        self.projection = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def forward(self, text_inputs):
        text_embeddings = self.text_model(**text_inputs).last_hidden_state[:, 0, :]
        projected = self.projection(text_embeddings)
        return projected

class MappingNetwork(nn.Module):
    def __init__(self, z_dim=512, w_dim=512, num_layers=8):
        super(MappingNetwork, self).__init__()
        
        layers = []
        for i in range(num_layers):
            in_dim = z_dim if i == 0 else w_dim
            layers.extend([
                nn.Linear(in_dim, w_dim),
                nn.LeakyReLU(0.2)
            ])
        
        self.mapping = nn.Sequential(*layers)
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight.data, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0)
    
    def forward(self, z):
        return self.mapping(z)

class AdaIN(nn.Module):
    def __init__(self, style_dim, num_features):
        super(AdaIN, self).__init__()
        
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        self.style_scale = nn.Linear(style_dim, num_features)
        self.style_shift = nn.Linear(style_dim, num_features)
    
    def forward(self, x, w):
        normalized = self.norm(x)
        scale = self.style_scale(w).unsqueeze(2).unsqueeze(3)
        shift = self.style_shift(w).unsqueeze(2).unsqueeze(3)
        
        return scale * normalized + shift

class StyleGANGeneratorBlock(nn.Module):
    def __init__(self, in_channels, out_channels, w_dim=512, upsample=True):
        super(StyleGANGeneratorBlock, self).__init__()
        
        self.upsample = upsample
        
        if upsample:
            self.upsample_layer = nn.Upsample(scale_factor=2, mode='nearest')
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        
        self.adain1 = AdaIN(w_dim, out_channels)
        self.adain2 = AdaIN(w_dim, out_channels)
        
        self.activation = nn.LeakyReLU(0.2)
        
        self.noise_scale1 = nn.Parameter(torch.zeros(1))
        self.noise_scale2 = nn.Parameter(torch.zeros(1))
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        nn.init.normal_(self.conv1.weight.data, 0.0, 0.02)
        nn.init.normal_(self.conv2.weight.data, 0.0, 0.02)
        if self.conv1.bias is not None:
            nn.init.constant_(self.conv1.bias.data, 0)
        if self.conv2.bias is not None:
            nn.init.constant_(self.conv2.bias.data, 0)
    
    def forward(self, x, w):
        if self.upsample:
            x = self.upsample_layer(x)
        
        x = self.conv1(x)
        noise1 = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        x = x + self.noise_scale1 * noise1
        x = self.adain1(x, w)
        x = self.activation(x)
        
        x = self.conv2(x)
        noise2 = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        x = x + self.noise_scale2 * noise2
        x = self.adain2(x, w)
        x = self.activation(x)
        
        return x

class StyleGANGenerator(nn.Module):
    def __init__(self, z_dim=512, w_dim=512, image_channels=3):
        super(StyleGANGenerator, self).__init__()
        
        self.z_dim = z_dim
        self.w_dim = w_dim
        
        self.mapping_network = MappingNetwork(z_dim, w_dim, num_layers=8)
        
        self.constant_input = nn.Parameter(torch.randn(1, 512, 4, 4))
        
        self.block1 = StyleGANGeneratorBlock(512, 512, w_dim, upsample=False)
        self.block2 = StyleGANGeneratorBlock(512, 512, w_dim, upsample=True)
        self.block3 = StyleGANGeneratorBlock(512, 512, w_dim, upsample=True)
        self.block4 = StyleGANGeneratorBlock(512, 256, w_dim, upsample=True)
        self.block5 = StyleGANGeneratorBlock(256, 128, w_dim, upsample=True)
        self.block6 = StyleGANGeneratorBlock(128, 64, w_dim, upsample=True)
        
        self.to_rgb = nn.Sequential(
            nn.Conv2d(64, image_channels, 1),
            nn.Tanh()
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight.data, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0)
    
    def forward(self, z, text_embedding):
        w = self.mapping_network(z + text_embedding)
        
        x = self.constant_input.repeat(z.size(0), 1, 1, 1)
        
        x = self.block1(x, w)
        x = self.block2(x, w)
        x = self.block3(x, w)
        x = self.block4(x, w)
        x = self.block5(x, w)
        x = self.block6(x, w)
        
        x = self.to_rgb(x)
        
        return x

class StyleGANDiscriminator(nn.Module):
    def __init__(self, text_embedding_dim=512, image_channels=3):
        super(StyleGANDiscriminator, self).__init__()
        
        self.from_rgb = nn.Sequential(
            nn.Conv2d(image_channels, 64, 1),
            nn.LeakyReLU(0.2)
        )
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.layer3 = nn.Sequential(
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.layer4 = nn.Sequential(
            nn.Conv2d(512, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.layer5 = nn.Sequential(
            nn.Conv2d(512, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.text_projection = nn.Sequential(
            nn.Linear(text_embedding_dim, 512),
            nn.LeakyReLU(0.2)
        )
        
        self.final_conv = nn.Sequential(
            nn.Conv2d(512, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight.data, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0)
    
    def forward(self, image, text_embedding):
        x = self.from_rgb(image)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        
        text_features = self.text_projection(text_embedding)
        text_features = text_features.unsqueeze(2).unsqueeze(3)
        text_features = text_features.expand(-1, -1, x.size(2), x.size(3))
        
        x = x * text_features
        
        x = self.final_conv(x)
        
        return x.view(-1, 1).squeeze(1)

class StyleGANTextToDesignModel(nn.Module):
    def __init__(self, text_embedding_dim=512, z_dim=512, w_dim=512, image_channels=3):
        super(StyleGANTextToDesignModel, self).__init__()
        
        self.text_encoder = TextEncoder(embedding_dim=text_embedding_dim)
        self.generator = StyleGANGenerator(z_dim, w_dim, image_channels)
        self.discriminator = StyleGANDiscriminator(text_embedding_dim, image_channels)
        
        self.z_dim = z_dim
    
    def generate(self, text, device='cpu', num_samples=1):
        self.eval()
        
        with torch.no_grad():
            tokens = self.text_encoder.tokenizer(
                text,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(device)
            
            text_embedding = self.text_encoder(tokens)
            
            if num_samples > 1:
                text_embedding = text_embedding.repeat(num_samples, 1)
            
            z = torch.randn(text_embedding.size(0), self.z_dim, device=device)
            
            generated_images = self.generator(z, text_embedding)
        
        return generated_images