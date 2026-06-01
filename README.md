# 🍎 Fruit Intelliripen Embedded System

An AI-powered fruit quality analysis system that detects artificial fruit treatments and predicts fruit condition using Computer Vision, Machine Learning, and Embedded Systems.

## 📌 Project Overview

Fruit Intelliripen is an intelligent fruit inspection system designed to identify:

- 🟢 Wax Coating Detection
- 🎨 Artificial Color Detection
- ⚗️ Chemical Ripening Detection
- ⏳ Shelf Life Prediction
- 🌡️ Internal Decay Detection (Thermal Imaging Support)
- 🍏 Fruit Freshness Analysis

The system combines image processing, machine learning models, sensor-based analysis, and embedded hardware to improve food safety and quality monitoring.

---

## 🚀 Features

### 1. Wax Coating Detection
Detects whether fruits have artificial wax coatings using image analysis and trained classification models.

### 2. Artificial Coloring Detection
Identifies chemically colored fruits through color pattern analysis.

### 3. Chemical Ripening Detection
Analyzes fruit characteristics to determine whether chemical ripening agents may have been used.

### 4. Shelf Life Prediction
Predicts the remaining shelf life of fruits based on visual characteristics and collected data.

### 5. Internal Decay Detection
Supports thermal imaging techniques to identify hidden spoilage and internal damage.

### 6. Web-Based User Interface
Simple Flask-based interface for uploading fruit images and viewing analysis results.

---

## 🏗️ System Architecture

```text
Fruit Image
      │
      ▼
Image Processing
      │
      ▼
Feature Extraction
      │
      ▼
Machine Learning Models
      │
      ├── Wax Detection
      ├── Freshness Detection
      ├── Ripeness Detection
      └── Shelf Life Prediction
      │
      ▼
Result Generation
      │
      ▼
Flask Web Application
```

---

## 📂 Project Structure

```text
Fruit_inteliripen_repo/
│
├── app.py
├── requirements.txt
├── detection_data.csv
├── convert_labels.py
├── prepare_classification_datasets.py
├── train_classification_models.py
│
├── datasets/
│   ├── images/
│   ├── labels/
│   ├── classes.txt
│   └── data.yaml
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── data/
│   └── history.json
│
├── Figure_1.png
├── Figure_2.png
└── README.md
```

---

## 🛠️ Technologies Used

### Programming Languages
- Python

### Frameworks
- Flask

### Machine Learning
- Scikit-Learn
- TensorFlow / Keras
- OpenCV

### Data Processing
- NumPy
- Pandas

### Visualization
- Matplotlib

### Embedded Systems
- Raspberry Pi
- Arduino
- Gas Sensors
- Thermal Sensors

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/Fruit_inteliripen_repo.git
cd Fruit_inteliripen_repo
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux/Mac

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Application

```bash
python app.py
```

Open browser:

```text
http://127.0.0.1:5000
```

---

## 📊 Dataset

The project contains labeled fruit datasets for:

- Waxed Fruits
- Non-Waxed Fruits
- Fresh Fruits
- Rotten Fruits
- Ripe Fruits
- Unripe Fruits

Data augmentation techniques were used to improve model performance.

---

## 📈 Model Training

To prepare datasets:

```bash
python prepare_classification_datasets.py
```

To train models:

```bash
python train_classification_models.py
```

---

## 🔬 Future Enhancements

- Real-time camera integration
- Mobile application support
- IoT-based monitoring
- Cloud data storage
- Advanced deep learning models
- Multi-fruit classification
- Sensor fusion with gas analysis

---

## 🎓 Academic Project

This project was developed as part of an engineering research and embedded systems initiative focused on improving fruit quality assessment using Artificial Intelligence and Computer Vision.

---

## 👩‍💻 Author

**Venmathi G**

Computer Science Engineering Student

### Skills
- Python
- Machine Learning
- Computer Vision
- Embedded Systems
- Flask Development
- Data Analysis

---

## 📜 License

This project is intended for educational and research purposes.

MIT License
