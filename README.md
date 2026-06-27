# AgriVision: Crop Disease Identifier 🌿

A computer vision application that uses **transfer learning** on a **MobileNetV3-Large** backbone to classify plant leaf images into **38 categories** (healthy or diseased) using the **PlantVillage dataset**.

---

## 📌 Problem Statement

> Given a photo of a plant leaf, the system will classify the plant species and disease status so that farmers and agricultural workers can quickly identify crop diseases and take timely corrective action.

---

## 🗂️ Project Structure

```
cv mini pro/
├── AgriVision_Training.ipynb   # Full training pipeline (run on Google Colab)
├── app.py                      # Gradio web application
├── requirements.txt            # Python dependencies
├── model/
│   └── agrivision_model.pt     # Saved model weights (generated after training)
├── sample_images/              # Sample leaf images for demo
└── README.md                   # This file
```

---

## 🌱 Dataset

- **Name**: PlantVillage Dataset
- **Source**: [Kaggle - PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
- **Size**: ~54,305 images
- **Classes**: 38 (14 crop species × healthy/diseased variants)
- **Split**: 80% Train / 10% Validation / 10% Test

### Supported Crops
Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato

---

## 🧠 Model Architecture

| Component | Detail |
|-----------|--------|
| **Base Model** | MobileNetV3-Large (pretrained on ImageNet) |
| **Transfer Learning** | Freeze base → train head → unfreeze & fine-tune |
| **Input Size** | 224 × 224 RGB |
| **Output** | 38-class softmax |
| **Loss** | Cross-Entropy |
| **Optimizer** | Adam |
| **Scheduler** | ReduceLROnPlateau |

---

## 🏋️ Training

### Requirements
- Google Colab account (free T4 GPU)
- Kaggle API key

### Steps

1. **Open the training notebook** in Google Colab:
   - Upload `AgriVision_Training.ipynb` to Google Colab
   - Go to **Runtime → Change runtime type → GPU (T4)**

2. **Set up Kaggle API**:
   - Go to [kaggle.com → Account → API → Create New Token](https://www.kaggle.com/settings)
   - Upload the `kaggle.json` file when prompted by the notebook

3. **Run all cells** — the notebook will:
   - Download and prepare the PlantVillage dataset
   - Train MobileNetV3 with transfer learning (Phase 1 + Phase 2)
   - Evaluate performance (accuracy, F1, confusion matrix)
   - Save the model as `agrivision_model.pt`

4. **Download** `agrivision_model.pt` and place it in the `model/` directory.

---

## 🚀 Running the App Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Make sure model weights are in place
# Place agrivision_model.pt inside the model/ directory

# 3. Launch the Gradio app
python app.py
```

The app will open at `http://localhost:7860`

---

## ☁️ Deploying to Hugging Face Spaces (Free Hosting)

1. Create a free account at [huggingface.co](https://huggingface.co)
2. Create a new **Space** → Choose **Gradio** as the SDK
3. Upload these files:
   - `app.py`
   - `requirements.txt`
   - `model/agrivision_model.pt`
   - `sample_images/` folder
4. Your app will be live at `https://huggingface.co/spaces/YOUR_USERNAME/agrivision`

---

## 📊 Evaluation Metrics

- **Overall Accuracy**: Target > 90%
- **Weighted F1-Score**: Target > 0.90
- **Confusion Matrix**: Visualized as a heatmap in the notebook
- **Failure Analysis**: 3–5 misclassified cases documented in the notebook

---

## 💊 Disease Recommendations

The app provides brief treatment recommendations for each detected disease, including:
- Fungicide/pesticide suggestions
- Cultural management practices
- When to consult an expert

---

## 🙏 Acknowledgements

- **Dataset**: Hughes, D.P.; Salathé, M. (2015). [An open access repository of images on plant health to enable the development of mobile disease diagnostics](https://arxiv.org/abs/1511.08060)
- **Model**: MobileNetV3 — [Searching for MobileNetV3 (Howard et al., 2019)](https://arxiv.org/abs/1905.02244)
- **Framework**: PyTorch & Gradio

---

## 👨‍💻 Author

**Dawit Kindea** | Computer Vision Mini Project | 2026
