import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision.utils import make_grid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import classifier_transforms
from src.models.classifier import MiniCNNClassifier
from src.models.gan import DCGANGenerator, denormalize_images, make_noise
from src.models.vae import ConvVAE
from src.utils.paths import ensure_dir, project_path


st.set_page_config(page_title="GAN Image Synthesis Studio", layout="wide")


def inject_styles(dark_mode: bool) -> None:
    if dark_mode:
        colors = {
            "page": "#0B1120",
            "surface": "#111827",
            "surface_soft": "#172033",
            "surface_high": "#1E293B",
            "text": "#F8FAFC",
            "muted": "#CBD5E1",
            "border": "#2B3547",
            "accent": "#2DD4BF",
            "accent_deep": "#14B8A6",
            "shadow": "rgba(0, 0, 0, 0.28)",
            "hero": "linear-gradient(135deg, #111827 0%, #102A32 100%)",
            "code_bg": "#020617",
            "code_text": "#E2E8F0",
            "ok_bg": "#052E2B",
            "ok_text": "#99F6E4",
            "ok_border": "#0F766E",
            "warn_bg": "#3A2414",
            "warn_text": "#FDBA74",
            "warn_border": "#9A3412",
        }
    else:
        colors = {
            "page": "#F7F8FB",
            "surface": "#FFFFFF",
            "surface_soft": "#F4F7FA",
            "surface_high": "#EEF3F8",
            "text": "#172033",
            "muted": "#5D697C",
            "border": "#DBE2EA",
            "accent": "#0F766E",
            "accent_deep": "#115E59",
            "shadow": "rgba(15, 23, 42, 0.06)",
            "hero": "linear-gradient(135deg, #FFFFFF 0%, #EEF7F5 100%)",
            "code_bg": "#0F172A",
            "code_text": "#E2E8F0",
            "ok_bg": "#ECFDF5",
            "ok_text": "#047857",
            "ok_border": "#A7F3D0",
            "warn_bg": "#FFF7ED",
            "warn_text": "#9A3412",
            "warn_border": "#FED7AA",
        }

    st.markdown(
        f"""
        <style>
        :root {{
            --page-bg: {colors["page"]};
            --surface: {colors["surface"]};
            --surface-soft: {colors["surface_soft"]};
            --surface-high: {colors["surface_high"]};
            --text-main: {colors["text"]};
            --text-muted: {colors["muted"]};
            --line: {colors["border"]};
            --accent: {colors["accent"]};
            --accent-deep: {colors["accent_deep"]};
            --shadow: {colors["shadow"]};
            --hero-bg: {colors["hero"]};
            --code-bg: {colors["code_bg"]};
            --code-text: {colors["code_text"]};
            --ok-bg: {colors["ok_bg"]};
            --ok-text: {colors["ok_text"]};
            --ok-border: {colors["ok_border"]};
            --warn-bg: {colors["warn_bg"]};
            --warn-text: {colors["warn_text"]};
            --warn-border: {colors["warn_border"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <style>
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background: var(--page-bg);
            color: var(--text-main);
        }

        [data-testid="stHeader"] {
            border-bottom: 1px solid var(--line);
        }

        [data-testid="stSidebar"] > div:first-child {
            background: var(--surface);
            color: var(--text-main);
            border-right: 1px solid var(--line);
        }

        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.25rem;
            max-width: 1220px;
        }

        h1, h2, h3, h4, h5, h6, p, label,
        [data-testid="stMarkdownContainer"],
        [data-testid="stWidgetLabel"],
        [data-testid="stCaptionContainer"] {
            color: var(--text-main);
        }

        [data-testid="stCaptionContainer"],
        [data-testid="stWidgetLabel"] p {
            color: var(--text-muted);
        }

        div[data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.8rem 0.9rem;
            box-shadow: 0 8px 24px var(--shadow);
        }

        div[data-testid="stMetricLabel"] {
            color: var(--text-muted);
            font-size: 0.86rem;
        }

        div[data-testid="stMetricValue"] {
            color: var(--text-main);
            font-size: 1.35rem;
            line-height: 1.2;
        }

        .hero-panel {
            background: var(--hero-bg);
            border: 1px solid var(--line);
            border-top: 4px solid var(--accent);
            border-radius: 8px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 14px 36px var(--shadow);
        }

        .hero-row {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            align-items: flex-start;
            margin-bottom: 0.45rem;
        }

        .hero-kicker {
            color: var(--accent);
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }

        .theme-badge {
            background: var(--surface-high);
            border: 1px solid var(--line);
            border-radius: 999px;
            color: var(--text-main);
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 750;
            padding: 0.35rem 0.7rem;
            white-space: nowrap;
        }

        .hero-title {
            color: var(--text-main);
            font-size: 2rem;
            font-weight: 750;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }

        .hero-copy {
            color: var(--text-muted);
            font-size: 1rem;
            line-height: 1.55;
            margin: 0;
            max-width: 850px;
        }

        .section-label {
            color: var(--text-main);
            font-size: 1.05rem;
            font-weight: 700;
            margin: 0.3rem 0 0.45rem 0;
        }

        .soft-panel {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            min-height: 100%;
            box-shadow: 0 8px 24px var(--shadow);
        }

        .spec-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.7rem;
            margin-top: 0.2rem;
        }

        .spec-item {
            background: var(--surface-soft);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.75rem;
            min-height: 76px;
        }

        .spec-label {
            color: var(--text-muted);
            font-size: 0.78rem;
            font-weight: 650;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }

        .spec-value {
            color: var(--text-main);
            font-size: 0.95rem;
            font-weight: 700;
            line-height: 1.35;
        }

        .status-pill {
            display: inline-block;
            border-radius: 999px;
            padding: 0.2rem 0.55rem;
            font-size: 0.78rem;
            font-weight: 700;
            border: 1px solid var(--line);
            background: var(--surface-soft);
            color: var(--text-muted);
        }

        .status-ok {
            background: var(--ok-bg);
            color: var(--ok-text);
            border-color: var(--ok-border);
        }

        .status-missing {
            background: var(--warn-bg);
            color: var(--warn-text);
            border-color: var(--warn-border);
        }

        .note-box {
            background: var(--surface-soft);
            border: 1px solid var(--line);
            border-radius: 8px;
            color: var(--text-muted);
            line-height: 1.5;
            padding: 0.85rem 0.95rem;
            margin-top: 0.7rem;
        }

        .result-box {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            color: var(--text-main);
            padding: 1rem;
            margin-top: 0.6rem;
        }

        .path-text {
            color: var(--text-muted);
            overflow-wrap: anywhere;
        }

        .command-box {
            background: var(--code-bg);
            color: var(--code-text);
            border-radius: 8px;
            padding: 0.8rem 0.9rem;
            font-family: Consolas, Monaco, monospace;
            font-size: 0.84rem;
            line-height: 1.45;
            overflow-wrap: anywhere;
        }

        div[data-testid="stFileUploader"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.6rem;
        }

        div[data-testid="stFileUploader"] section {
            background: var(--surface-soft);
            border-color: var(--line);
            color: var(--text-main);
        }

        .stButton > button {
            border-radius: 8px;
            min-height: 2.65rem;
            font-weight: 700;
        }

        .stButton > button[kind="primary"],
        .stButton > button:hover {
            border-color: var(--accent);
        }

        div[data-baseweb="tab-list"] {
            gap: 0.35rem;
        }

        button[data-baseweb="tab"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            color: var(--text-muted);
            padding: 0.45rem 0.8rem;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            border-color: var(--accent);
            color: var(--text-main);
        }

        input, textarea, select {
            color: var(--text-main);
        }

        [data-baseweb="radio"] *,
        [data-baseweb="select"] *,
        [data-baseweb="slider"] *,
        [role="radiogroup"] * {
            color: var(--text-main);
        }

        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div {
            background: var(--surface-soft);
            border-color: var(--line);
        }

        [data-baseweb="popover"],
        [data-baseweb="menu"] {
            background: var(--surface);
            color: var(--text-main);
        }

        div[data-testid="stImage"] img {
            border-radius: 8px;
            border: 1px solid var(--line);
        }

        @media (max-width: 760px) {
            .spec-grid {
                grid-template-columns: 1fr;
            }
            .hero-panel {
                padding: 1rem;
            }
            .hero-title {
                font-size: 1.55rem;
            }
            .hero-row {
                display: block;
            }
            .theme-badge {
                margin-top: 0.5rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_status(label: str, path: Path) -> None:
    available = path.exists()
    css_class = "status-ok" if available else "status-missing"
    text = "Ready" if available else "Not trained"
    st.markdown(
        f"""
        <div class="soft-panel">
            <div class="spec-label">{label}</div>
            <div class="spec-value">{path.name}</div>
            <div style="margin-top:0.55rem;">
                <span class="status-pill {css_class}">{text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_spec_grid() -> None:
    st.markdown(
        """
        <div class="soft-panel">
            <div class="section-label">Recommended Project Specs</div>
            <div class="spec-grid">
                <div class="spec-item">
                    <div class="spec-label">System target</div>
                    <div class="spec-value">Intel i7-13620H, 16 GB RAM, CPU-only</div>
                </div>
                <div class="spec-item">
                    <div class="spec-label">Dataset</div>
                    <div class="spec-value">30k real + 30k fake images</div>
                </div>
                <div class="spec-item">
                    <div class="spec-label">Best practical GAN</div>
                    <div class="spec-value">Compact DCGAN at 128 x 128</div>
                </div>
                <div class="spec-item">
                    <div class="spec-label">Balanced GAN run</div>
                    <div class="spec-value">40 epochs, batch size 16</div>
                </div>
                <div class="spec-item">
                    <div class="spec-label">Classifier training</div>
                    <div class="spec-value">Uses both real and fake images</div>
                </div>
                <div class="spec-item">
                    <div class="spec-label">GAN and VAE training</div>
                    <div class="spec-value">Uses real images only</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tensor_grid_to_pil(images: torch.Tensor, nrow: int = 4) -> Image.Image:
    grid = make_grid(images, nrow=nrow, padding=2)
    array = grid.permute(1, 2, 0).detach().cpu().numpy()
    array = np.clip(array * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def checkpoint_status(path: Path) -> str:
    return "Ready" if path.exists() else "Not trained"


def load_classifier(checkpoint_path: Path):
    if not checkpoint_path.exists():
        return None, None
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", {})
    model = MiniCNNClassifier()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config


def load_gan(checkpoint_path: Path, fallback_image_size: int, fallback_latent_dim: int, fallback_feature_maps: int):
    trained = checkpoint_path.exists()
    if trained:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        config = checkpoint.get("config", {})
        image_size = int(config.get("image_size", fallback_image_size))
        latent_dim = int(config.get("latent_dim", fallback_latent_dim))
        feature_maps = int(config.get("feature_maps", fallback_feature_maps))
    else:
        image_size = fallback_image_size
        latent_dim = fallback_latent_dim
        feature_maps = fallback_feature_maps
    model = DCGANGenerator(latent_dim=latent_dim, feature_maps=feature_maps, image_size=image_size)
    if trained:
        model.load_state_dict(checkpoint["generator"])
    model.eval()
    return model, {"image_size": image_size, "latent_dim": latent_dim, "feature_maps": feature_maps}, trained


def load_vae(checkpoint_path: Path, fallback_image_size: int, fallback_latent_dim: int, fallback_base_channels: int):
    trained = checkpoint_path.exists()
    if trained:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        config = checkpoint.get("config", {})
        image_size = int(config.get("image_size", fallback_image_size))
        latent_dim = int(config.get("latent_dim", fallback_latent_dim))
        base_channels = int(config.get("base_channels", fallback_base_channels))
    else:
        image_size = fallback_image_size
        latent_dim = fallback_latent_dim
        base_channels = fallback_base_channels
    model = ConvVAE(latent_dim=latent_dim, base_channels=base_channels, image_size=image_size)
    if trained:
        model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, {"image_size": image_size, "latent_dim": latent_dim, "base_channels": base_channels}, trained


def save_generated_grid(image: Image.Image, method: str) -> Path:
    output_dir = ensure_dir(project_path("outputs", "samples"))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"app_{method}_{timestamp}.png"
    image.save(output_path)
    return output_path


with st.sidebar:
    st.subheader("Appearance")
    theme_choice = st.radio("Theme", ["Light", "Dark"], horizontal=True, key="theme_choice")

dark_mode = theme_choice == "Dark"
theme_name = "Dark" if dark_mode else "Light"

inject_styles(dark_mode)

st.markdown(
    f"""
    <div class="hero-panel">
        <div class="hero-row">
            <div>
                <div class="hero-kicker">CPU-ready synthesis studio</div>
                <div class="hero-title">Generative AI for Image Synthesis Using GANs</div>
            </div>
            <div class="theme-badge">{theme_name} theme</div>
        </div>
        <p class="hero-copy">
            A CPU-friendly image synthesis and detection studio: generate images with a trained DCGAN or VAE,
            then classify uploaded images as real or AI-generated using your trained real/fake classifier.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

gan_checkpoint = project_path("models", "gan", "dcgan_latest.pt")
vae_checkpoint = project_path("models", "vae", "vae_latest.pt")
classifier_checkpoint = project_path("models", "classifier", "classifier_best.pt")

with st.sidebar:
    st.subheader("Run Settings")
    st.caption("Used only when a checkpoint is not available.")
    fallback_image_size = st.selectbox("Image size", [64, 128, 256], index=1)
    fallback_latent_dim = st.slider("Latent size", 32, 256, 128, step=32)
    st.divider()
    st.subheader("Checkpoint Status")
    st.caption(f"GAN: {checkpoint_status(gan_checkpoint)}")
    st.caption(f"VAE: {checkpoint_status(vae_checkpoint)}")
    st.caption(f"Classifier: {checkpoint_status(classifier_checkpoint)}")

status_a, status_b, status_c = st.columns(3)
with status_a:
    render_status("GAN generator", gan_checkpoint)
with status_b:
    render_status("VAE generator", vae_checkpoint)
with status_c:
    render_status("Real/fake classifier", classifier_checkpoint)

st.write("")
render_spec_grid()
st.write("")

generate_tab, classify_tab, workflow_tab = st.tabs(["Generate Image", "Classify Image", "Training Workflow"])

with generate_tab:
    left, right = st.columns([0.95, 2.05], gap="large")
    with left:
        st.markdown('<div class="section-label">Generation Controls</div>', unsafe_allow_html=True)
        method = st.radio("Method", ["GAN", "VAE"], horizontal=True)
        count = st.slider("Images", 1, 16, 4)
        generate = st.button("Generate Images", type="primary", use_container_width=True)
        st.markdown(
            """
            <div class="note-box">
                Use GAN for the final project output. VAE is included as a second synthesis method and usually
                produces softer images than the GAN.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div class="section-label">Generated Output</div>', unsafe_allow_html=True)
        if generate:
            with st.spinner("Generating..."):
                if method == "GAN":
                    model, config, trained = load_gan(
                        gan_checkpoint,
                        fallback_image_size=fallback_image_size,
                        fallback_latent_dim=fallback_latent_dim,
                        fallback_feature_maps=32,
                    )
                    noise = make_noise(count, config["latent_dim"], torch.device("cpu"))
                    with torch.no_grad():
                        images = denormalize_images(model(noise))
                    grid_image = tensor_grid_to_pil(images, nrow=min(4, count))
                    saved_path = save_generated_grid(grid_image, "gan")
                else:
                    model, config, trained = load_vae(
                        vae_checkpoint,
                        fallback_image_size=fallback_image_size,
                        fallback_latent_dim=fallback_latent_dim,
                        fallback_base_channels=32,
                    )
                    with torch.no_grad():
                        images = model.sample(count, torch.device("cpu"))
                    grid_image = tensor_grid_to_pil(images, nrow=min(4, count))
                    saved_path = save_generated_grid(grid_image, "vae")

            if not trained:
                st.info("No trained checkpoint found yet. The image grid came from an untrained model.")
            st.image(grid_image, use_container_width=True)
            st.markdown(
                f"""
                <div class="result-box">
                    <strong>Saved output</strong><br>
                    <span class="path-text">{saved_path}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="note-box">
                    Choose a method and click Generate Images. If a trained checkpoint exists, this panel will
                    show images from your trained model.
                </div>
                """,
                unsafe_allow_html=True,
            )

with classify_tab:
    classifier, classifier_config = load_classifier(classifier_checkpoint)
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown('<div class="section-label">Upload Image</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "webp"], label_visibility="collapsed")

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        with left:
            st.image(image, use_container_width=True)

        with right:
            st.markdown('<div class="section-label">Classification Result</div>', unsafe_allow_html=True)
            if classifier is None:
                st.info("Classifier checkpoint is not available yet. Train it with python -m src.train_classifier.")
            else:
                image_size = int(classifier_config.get("image_size", fallback_image_size))
                transform = classifier_transforms(image_size=image_size, train=False)
                tensor = transform(image).unsqueeze(0)
                with torch.no_grad():
                    logit = classifier(tensor)
                    prob_fake = torch.sigmoid(logit).item()
                prob_real = 1.0 - prob_fake
                label = "Fake / AI-generated" if prob_fake >= 0.5 else "Real"

                metric_a, metric_b = st.columns(2)
                with metric_a:
                    st.metric("Prediction", label)
                with metric_b:
                    st.metric("Fake confidence", f"{prob_fake:.2%}")
                st.progress(float(prob_fake), text="Fake probability")
                st.markdown(
                    f"""
                    <div class="result-box">
                        <strong>Probability breakdown</strong><br>
                        Real image: {prob_real:.2%}<br>
                        Fake or AI-generated image: {prob_fake:.2%}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        with right:
            st.markdown('<div class="section-label">Classification Result</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div class="note-box">
                    Upload a JPG, PNG, BMP, or WebP image. The trained classifier will show real and fake
                    probabilities here.
                </div>
                """,
                unsafe_allow_html=True,
            )

with workflow_tab:
    st.markdown('<div class="section-label">Recommended Training Order</div>', unsafe_allow_html=True)
    order_a, order_b, order_c, order_d = st.columns(4)
    with order_a:
        st.metric("1", "Preprocess")
    with order_b:
        st.metric("2", "Classifier")
    with order_c:
        st.metric("3", "GAN")
    with order_d:
        st.metric("4", "VAE optional")

    cmd_left, cmd_right = st.columns(2, gap="large")
    with cmd_left:
        st.markdown('<div class="section-label">Balanced CPU Commands</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="command-box">
            python -m src.data.prepare_dataset --real-dir data/raw/real --fake-dir data/raw/fake --image-size 128<br><br>
            python -m src.train_classifier --epochs 8 --batch-size 32 --image-size 128<br><br>
            python -m src.train_gan --epochs 40 --batch-size 16 --image-size 128
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cmd_right:
        st.markdown('<div class="section-label">Expected Practical Result</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="note-box">
                The classifier uses the full real/fake dataset. The GAN uses real images only, because its task is
                to learn the real image distribution and generate new face-like samples. At 128 x 128, 40 epochs
                is the balanced target for your CPU-only laptop.
            </div>
            """,
            unsafe_allow_html=True,
        )
