import streamlit as st
import torch
from PIL import Image
import io
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.stylegan.text_to_design import StyleGANTextToDesignModel
from utils.helpers import tensor_to_image, load_checkpoint


st.set_page_config(
    page_title="AI Fashion Design Assistant",
    page_icon="👗",
    layout="wide"
)

@st.cache_resource
def load_text_to_design_model(device):
    st.write("🔄 Initializing StyleGAN model...")

    
    model = StyleGANTextToDesignModel(
        text_embedding_dim=512,
        z_dim=512,
        w_dim=512,
        image_channels=3
    ).to(device)

    ckpt_path = "./checkpoints/text_to_design_final.pth"

    if os.path.exists(ckpt_path):
        try:
            load_checkpoint(model, None, ckpt_path, device=device)
            st.success(f"✅ Loaded checkpoint: {ckpt_path}")
        except Exception as e:
            st.error(f"❌ Failed to load checkpoint:\n{e}")
    else:
        st.warning("⚠️ No checkpoint found. Model will use random weights.")

    return model


device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.write(f"**Device:** {device}")

# Load Model
text_model = load_text_to_design_model(device)

st.title("👗 Fashion Design Generator (StyleGAN + CLIP)")
st.write("Generate shoe designs from text prompts using trained StyleGAN model.")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📝 Text Prompt")
    prompt = st.text_input(
        "Describe the shoe",
        value="a photo of sneakers"
    )

    num_samples = st.slider("Number of images", 1, 4, 1)

    generate_btn = st.button("Generate Designs", type="primary")

with col2:
    if generate_btn:
        if text_model is None:
            st.error("Model not loaded yet.")
        else:
            with st.spinner("🎨 Generating designs..."):
                try:
                    imgs = text_model.generate(
                        text=prompt,
                        device=device,
                        num_samples=num_samples
                    )

                    # grid display
                    if num_samples == 1:
                        img = tensor_to_image(imgs[0])
                        st.image(img, caption=prompt, use_column_width=True)
                    else:
                        cols = st.columns(num_samples)
                        for i in range(num_samples):
                            img = tensor_to_image(imgs[i])
                            cols[i].image(img, caption=f"Sample {i+1}", use_column_width=True)

                    st.success("✨ Done!")
                except Exception as e:
                    st.error(f"Generation failed:\n{e}")


st.sidebar.title("ℹ️ About")
st.sidebar.info(
    """
    **Text-to-Design Model**
    - StyleGAN architecture  
    - CLIP text encoder  
    - Trained with CLIP loss + GAN loss  
    - Trained on UT Zappos50K dataset  
    """
)
