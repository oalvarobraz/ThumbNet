# 👁️ ThumbNet: YouTube Thumbnail Analytics

> **Status:** Completed ✅  
> **Model:** ResNet18 (Multi-Task Learning)  
> **Final Accuracy:** ~75% (Classification)  
> **Architecture:** Multi-Head Network (Classification + Regression)

**ThumbNet** is a Computer Vision system that uses **Multi-Task Learning** to analyze YouTube thumbnails, simultaneously performing category classification and view-count estimation. The model mimics human perception when evaluating a thumbnail: instantly identifying the topic and judging its potential to go viral.

Unlike simple classifiers, ThumbNet uses a **Multi-Head** architecture that shares a visual backbone across two simultaneous tasks: determining the video's category and predicting its number of views.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?style=for-the-badge&logo=pytorch&logoColor=white)
![YouTube](https://img.shields.io/badge/YouTube-API-red?style=for-the-badge&logo=youtube&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-success?style=for-the-badge)

---

## 🗂️ Project Structure

```text
thumbnet-youtube-analytics/
│
├── data/
│   ├── raw/                            # Raw dataset (managed by the downloader)
│   └── samples/                        # Images for inference testing
│
├── models/                             # Trained model checkpoints (.pth)
│
├── notebooks/               
│   └── 01_exploratory_analysis.ipynb   # Exploratory Data Analysis (EDA)
|
├── src/
│   ├── data/
│   │   ├── downloader.py               # Multi-region collection script
│   │   └── dataset.py                  # Custom Dataset (Image, Label, Views)
│   ├── models/
│   │   └── model.py                    # ThumbNetMultiTask architecture
│   ├── train.py                        # Training loop
│   └── predict.py                      # Inference and visualization script
│
├── requirements.txt                    # Dependencies
│
└── README.md                           # This file
```

---

## 🛠️ Technologies Used

### 🔹 Deep Learning

- **PyTorch:** Main Deep Learning framework
- **Torchvision:** Transfer Learning and image transforms
- **ResNet18:** Backbone pre-trained on ImageNet

### 🔹 Data Collection & Processing

- **YouTube Data API v3:** Automatic collection of metadata and thumbnails
- **Pillow:** Image processing
- **Pandas:** Data manipulation and analysis

### 🔹 Utilities

- **Python-dotenv:** Credentials management
- **Requests:** Image downloads
- **Matplotlib:** Visualizations

---

## 🧠 About the Project

**ThumbNet** explores the concept of **Multi-Task Learning**, where a single neural model learns to solve multiple related tasks simultaneously by sharing visual representations.

### 🔹 Motivation

When looking at a YouTube thumbnail, humans make two automatic inferences:
1. **"What kind of content is this?"** (Gaming, Sports, Music, Tech)
2. **"How popular will it be?"** (View estimate based on visual quality)

ThumbNet replicates this behavior with Deep Learning.

### 🔹 Simultaneous Tasks

**1. Classification (Classification Head)**
- Determine the video's category among 4 classes
- Output: Softmax probabilities for each category

**2. Regression (Regression Head)**
- Predict the estimated number of views (logarithmic scale)
- Output: Numeric value representing log(views)

---

## 🏗️ Model Architecture

ThumbNet uses a **Multi-Head** (Two-Headed) architecture with a shared backbone:

### 🔹 Structure

```
                    ┌─────────────────────┐
                    │   Input Image       │
                    │    (224x224x3)      │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   ResNet18          │
                    │   (Backbone)        │
                    │   [Transfer Learn]  │
                    └──────────┬──────────┘
                               │
                ┌──────────────┴──────────────┐
                │                             │
       ┌────────▼────────┐          ┌────────▼────────┐
       │ Classification  │          │   Regression    │
       │     Head        │          │      Head       │
       │   (FC Layers)   │          │   (FC Layers)   │
       └────────┬────────┘          └────────┬────────┘
                │                             │
       ┌────────▼────────┐          ┌────────▼────────┐
       │   4 Classes     │          │   View Count    │
       │   (Softmax)     │          │   (log scale)   │
       └─────────────────┘          └─────────────────┘
```

### 🔹 Components

**Backbone (Shared Features):**
- ResNet18 pre-trained on ImageNet
- Feature extractor initially frozen
- Output: 512 features

**Classification Head:**
- Linear(512 → 256)
- ReLU + Dropout(0.5)
- Linear(256 → 4)

**Regression Head:**
- Linear(512 → 256)
- ReLU + Dropout(0.3)
- Linear(256 → 1)

---

## 📊 Dataset

### 🔹 Collection Strategy

The dataset was built to **avoid cultural and geographic bias** by collecting thumbnails from multiple regions:

**Regions covered:**
- 🇧🇷 Brazil (BR)
- 🇺🇸 United States (US)
- 🇯🇵 Japan (JP)
- 🇰🇷 South Korea (KR)
- 🇩🇪 Germany (DE)
- 🇷🇺 Russia (RU)
- Among others

### 🔹 Classes

| Category | Description | Challenges |
|-----------|-----------|----------|
| 🎮 **Gaming** | Games and gameplay | Confusion with digital sports |
| ⚽ **Sports** | Real sports | Distinguishing from FIFA/PES |
| 🎵 **Music** | Music videos and performances | High visual variation |
| 💻 **Tech** | Reviews and tutorials | Overlap with other topics |

### 🔹 Data Cleaning

Automatic quality pipeline:
- ✅ Removal of **YouTube Shorts** (vertical format)
- ✅ Filtering of corrupted or incomplete images
- ✅ Class balancing across categories
- ✅ Metadata normalization

---

## 🎯 Training

### 🔹 Multi-Task Loss Function

```python
total_loss = classification_loss + regression_loss
```

### 🔹 Implemented Strategies

- **Transfer Learning:** ImageNet pre-trained weights
- **Data Augmentation:** Rotation, flip, adaptive color jitter
- **Early Stopping:** Patience of 5 epochs
- **Automatic Checkpointing:** Saves the best model based on validation loss
- **Learning Rate Scheduling:** Adaptive reduction

---

## 📈 Results

The final model demonstrated robust generalization, overcoming complex visual challenges.

### 🔹 Classification Metrics

| Metric | Value | Status |
|---------|-------|--------|
| **Accuracy (Validation)** | **~75%** | 🟢 Good |
| **Generalization** | High | 🟢 Excellent |

### 🔹 Qualitative Analysis

**Success Cases:**

✅ **Minecraft Thumbnail**
- Prediction: `Gaming` (97% confidence)
- Analysis: Correctly identified characteristic visual elements

✅ **Real Football Match**
- Prediction: `Sports` (72% confidence)
- Analysis: Overcame the visual confusion with sports video games (FIFA/PES)

✅ **Tech Review**
- Prediction: `Tech` (85% confidence)
- Analysis: Recognized patterns typical of tech thumbnails

**Identified Challenges:**

⚠️ **Esports vs. Gaming**
- Esports thumbnails can confuse the model
- Requires more examples of this specific category

⚠️ **Music Videos with Live Performances**
- May be confused with Sports in some cases
- Needs better feature separation

---

## ⚙️ How to Run

### 1️⃣ Clone the repository

```bash
git clone https://github.com/oalvarobraz/ThumbNet.git
cd ThumbNet
```

### 2️⃣ Install the dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Configure the YouTube API

Create a `.env` file in the project root:

```bash
YOUTUBE_API_KEY=sua_chave_aqui
```

> **Get your key:** [Google Cloud Console](https://console.cloud.google.com/) → YouTube Data API v3

### 4️⃣ Collect data

To build your own dataset from scratch:

```bash
python src/data/downloader.py
```

This will automatically download metadata and thumbnails from multiple regions.

### 5️⃣ Train the model

```bash
python src/train.py
```

### 6️⃣ Run predictions

**Test a specific image:**

```bash
python src/predict.py caminho/da/sua/thumbnail.jpg
```

**Test a random image from the samples:**

```bash
python src/predict.py
```

---

## 📦 Main Dependencies

```text
# Deep Learning
torch>=2.0.0
torchvision>=0.15.0

# Data Collection
google-api-python-client>=2.100.0
requests>=2.31.0

# Data Processing
pandas>=2.0.0
numpy>=1.24.0
pillow>=10.0.0

# Utilities
python-dotenv>=1.0.0
tqdm>=4.66.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## 🧪 Prediction Examples

### Example 1: Gaming

```
🎯 Categoria Predita: Gaming
📊 Confiança: 97.3%
👁️ Estimativa de Views: 1.2M
```

### Example 2: Sports

```
🎯 Categoria Predita: Sports
📊 Confiança: 72.1%
👁️ Estimativa de Views: 850K
```

### Example 3: Tech

```
🎯 Categoria Predita: Tech
📊 Confiança: 85.4%
👁️ Estimativa de Views: 450K
```

---

## 🚀 Roadmap: Next Steps

### 🔹 1. Multimodality with OCR

- Implement **Tesseract OCR** to extract text from thumbnails
- Combine visual + text features for better classification
- Pipeline: Image Features + Text Embeddings → Fusion → Prediction

### 🔹 2. Dataset Expansion

- Grow to **10,000+ images**
- Add more categories (Education, Entertainment, News)
- Collect more examples of ambiguous cases (esports, live performances)

### 🔹 3. Production API

- Implement **FastAPI** to serve the model
- Endpoint: `POST /predict` receives a thumbnail and returns the analysis
- Containerization with **Docker**

### 🔹 4. Clickbait Detection Model

- Add a third head to detect "clickbait" thumbnails
- Features: Exaggerated text, faces with extreme expressions, saturated colors

### 🔹 5. Backbone Fine-Tuning

- Unfreeze the final layers of ResNet18
- Fine-tuning specific to YouTube thumbnails
- Experiment with larger models (ResNet50, EfficientNet)

---

## ✅ Key Takeaways

- **Multi-Task Learning:** Sharing visual representations improves efficiency and generalization
- **Balanced Dataset:** Multi-region collection is essential to avoid cultural bias
- **Transfer Learning:** ResNet18 provides a solid foundation even for a specific domain (thumbnails)
- **Classification Challenges:** Distinguishing between visually similar categories (real vs. digital sports)
- **Data Quality:** Automatic data cleaning is critical for model performance

---

## 🎯 Conclusion

**ThumbNet** successfully demonstrates the application of **Multi-Task Learning** to a real-world computer vision problem, achieving **75% accuracy** in YouTube thumbnail classification.

**Achievements:**
- ✅ Working multi-head architecture
- ✅ Multi-region data collection pipeline
- ✅ Robust generalization across different visual styles
- ✅ Ability to distinguish between visually similar categories

**Next Challenges:**
- 🔄 Integrate OCR for multimodality (visual + text)
- 📊 Expand the dataset to 10K+ images
- 🚀 Deploy as a production API

This project serves as a foundation for **automatic visual content analysis** systems, with applications in digital marketing, content moderation and video recommendation.

---

## 📌 Author

Developed by **Álvaro Braz Cunha**.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alvaro-braz-cunha)

Project developed for **study, research and professional portfolio purposes in Computer Vision and Multi-Task Learning**.

---

## 🙏 Acknowledgments

- **YouTube Data API v3:** For providing access to the metadata
- **PyTorch Community:** For tutorials on Multi-Task Learning
- **Torchvision:** For high-quality pre-trained models
- **Open Source Community:** For sharing knowledge about Computer Vision
