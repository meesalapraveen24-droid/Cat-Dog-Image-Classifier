# 🐱 Cat vs Dog Image Classifier using PyTorch (ResNet18)

## 📌 Overview

This project is a Deep Learning image classification system that classifies images as **Cat** or **Dog** using **Transfer Learning** with the pre-trained **ResNet18** model in PyTorch.

The model was trained on the Microsoft Cats vs Dogs dataset and can predict whether a new image belongs to the Cat or Dog class.

---

## 🚀 Features

- Image Classification using Deep Learning
- Transfer Learning with ResNet18
- Image Preprocessing using TorchVision
- Model Training using PyTorch
- Save and Load Trained Model
- Predict Cat or Dog from a New Image

---

## 🛠️ Technologies Used

- Python 3
- PyTorch
- TorchVision
- Pillow (PIL)
- Matplotlib
- Scikit-learn

---

## 📂 Project Structure

```
Cat-Dog-Image-Classifier
│
├── dataset
│   └── PetImages
│       ├── Cat
│       └── Dog
│
├── models
│   └── catdog_model.pth
│
├── test_images
│   ├── cat.jpg
│   └── dog.jpg
│
├── train.py
├── predict.py
├── clean_dataset.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset

This project uses the **Microsoft Cats vs Dogs Dataset**.

After downloading the dataset, place it inside the following folder:

```
dataset/
└── PetImages/
    ├── Cat/
    └── Dog/
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/Cat-Dog-Image-Classifier.git
```

Go to the project folder:

```bash
cd Cat-Dog-Image-Classifier
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

Run:

```bash
python train.py
```

The trained model will be saved in:

```
models/catdog_model.pth
```

---

## 🔍 Predict an Image

Run:

```bash
python predict.py
```

Enter the image path when prompted.

Example:

```
Enter image path:
test_images/cat.jpg
```

Output:

```
Prediction: Cat
```

---

## 🧠 Model Details

- Model: ResNet18 (Pre-trained)
- Framework: PyTorch
- Optimizer: Adam
- Loss Function: CrossEntropyLoss
- Epochs: 3
- Image Size: 224 × 224

---

## 📸 Sample Output

```
Starting Prediction Program...

Enter image path:
test_images/cat.jpg

Prediction: Cat
```

```
Starting Prediction Program...

Enter image path:
test_images/dog.jpg

Prediction: Dog
```

---

## 🔮 Future Improvements

- Train for more epochs
- Add Data Augmentation
- Calculate Accuracy and Confusion Matrix
- Build a Streamlit Web Application
- Deploy the model online

---

## 👨‍💻 Author

**Praveen Meesala**

GitHub: https://github.com/meesalapraveen24-droid

---

## ⭐ Support

If you found this project useful, please give it a ⭐ on GitHub.