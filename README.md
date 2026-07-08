# Generative AI for Image Synthesis using GANs

> A deep learning project for generating realistic synthetic images using **Generative Adversarial Networks (GANs)**, with image classification, dataset preprocessing, and an interactive **Streamlit** web application.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Completed-success)


# Project Overview

Generative Artificial Intelligence has transformed computer vision by enabling machines to generate highly realistic synthetic images. This project implements a **Generative Adversarial Network (GAN)** using **PyTorch** to synthesize realistic images from random noise.

The project also includes:

* Dataset preparation and preprocessing
* Image generation using GANs
* Image classification module
* Model evaluation
* Interactive Streamlit web application
* CPU/GPU compatible training

The modular architecture allows researchers and students to extend the project with advanced GAN architectures such as DCGAN, WGAN, CycleGAN, or StyleGAN.

# Features

* GAN-based realistic image generation
* Deep learning implementation using PyTorch
* Image classification support
* Automated dataset preprocessing
* Interactive Streamlit interface
* CPU and GPU support
* Modular training and evaluation scripts
* Organized project structure for easy development


# Project Architecture

                    Dataset
                       │
                       ▼
              Data Preprocessing
                       │
                       ▼
                Image Dataset
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
      Generator                Discriminator
          │                         ▲
          └────── Adversarial Learning ──────┘
                       │
                       ▼
             Synthetic Image Generation
                       │
                       ▼
             Image Classification Model
                       │
                       ▼
              Streamlit Web Application
                       │
                       ▼
                   End User


# Workflow

Start
 │
 ▼
Load Dataset
 │
 ▼
Image Preprocessing
 │
 ▼
Train GAN
 │
 ▼
Generate Synthetic Images
 │
 ▼
Train Image Classifier
 │
 ▼
Evaluate Model
 │
 ▼
Launch Streamlit Application
 │
 ▼
Generate Images via Web Interface
 │
 ▼
End


# Project Structure

Generative-AI-for-Image-Synthesis
│
├── configs/
│   └── default.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── models/
│   ├── gan/
│   ├── classifier/
│   ├── vae/
│   └── checkpoints/
│
├── notebooks/
│
├── outputs/
│   ├── samples/
│   └── reports/
│
├── scripts/
│
├── src/
│   ├── data/
│   ├── models/
│   ├── utils/
│   ├── app.py
│   ├── train_gan.py
│   ├── train_classifier.py
│   ├── train_vae.py
│   ├── generate_image.py
│   └── evaluate_classifier.py
│
├── requirements.txt
├── environment.yml
├── README.md
└── PROJECT_CONTENTS.md

# Technologies Used

| Category             | Technology  |
| -------------------- | ----------- |
| Programming Language | Python      |
| Deep Learning        | PyTorch     |
| Web Framework        | Streamlit   |
| Computer Vision      | OpenCV      |
| Numerical Computing  | NumPy       |
| Visualization        | Matplotlib  |
| Image Processing     | Pillow      |
| Dataset Utilities    | Torchvision |


# Installation

Clone the repository

```bash
git clone https://github.com/Prashanthise/Generative-AI-for-Image-Synthesis.git

cd Generative-AI-for-Image-Synthesis
```

Install dependencies

```bash
pip install -r requirements.txt
```

or

```bash
conda env create -f environment.yml
conda activate <environment-name>
```

---

# Running the Application

Launch the Streamlit application

```bash
streamlit run src/app.py
```

or

```bash
python -m streamlit run src/app.py
```

---

# Training

Train the GAN

```bash
python src/train_gan.py
```

Train the classifier

```bash
python src/train_classifier.py
```

Train the Variational Autoencoder

```bash
python src/train_vae.py
```

---

# Generate Images

```bash
python src/generate_image.py
```

---

# Evaluation

Evaluate the classifier

```bash
python src/evaluate_classifier.py
```

---

# Expected Results

* High-quality synthetic image generation
* Stable adversarial training
* Efficient dataset preprocessing
* Interactive image generation through Streamlit
* Modular architecture for future GAN improvements

---

# Future Enhancements

* StyleGAN Integration
* CycleGAN Support
* Diffusion Models
* Text-to-Image Generation
* Model Quantization
* Docker Deployment
* Cloud Deployment
* Multi-GPU Training
* REST API Support


# Author

**Prashantha S**

Bachelor of Engineering (Informatin Science)

GitHub: https://github.com/Prashanthise

---

# Support

If you found this project useful:

Star the repository

Fork the repository

Share it with others

Happy Coding!
