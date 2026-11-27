# MachineGuard – Predictive Maintenance

A beginner-friendly machine failure classification project using the UCI AI4I 2020 Predictive Maintenance dataset.

## Features
- Explore industrial sensor readings
- Train a Random Forest classifier
- Evaluate using precision, recall, F1 and average precision (PR-AUC)
- Select a decision threshold using validation data
- Predict machine failure risk from a Streamlit dashboard

> Educational prototype only. The AI4I dataset is synthetic. This application is not an industrial safety system and must not be used to make real maintenance or safety decisions.

## Setup (Windows / Anaconda)

```bash
conda create -n machineguard python=3.11 -y
conda activate machineguard
pip install -r requirements.txt
```

## 1. Download dataset

From the MachineGuard project root:

```bash
python download_data.py
```

This downloads UCI dataset ID 601 and saves `data/ai4i2020.csv`.

## 2. Explore data

```bash
jupyter notebook
```

Open `notebooks/01_machineguard_eda.ipynb`.

## 3. Train model

Run from the project root:

```bash
python src/train.py
```

The trained model is saved to `models/machineguard_model.pkl`.

## 4. Launch dashboard

```bash
streamlit run app.py
```

## Dataset and feature notes
The model uses six input features: Type, air temperature, process temperature, rotational speed, torque and tool wear. Identifier columns (`UDI`, `Product ID`) and failure-mode labels (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded to prevent leakage.

The model's displayed score is a model-estimated score, not a calibrated real-world failure probability. Threshold selection prioritizes recall using the validation set.
