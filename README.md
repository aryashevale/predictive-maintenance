# Predictive Maintenance System

An end-to-end ML system combining time-series failure prediction and visual fault detection for heavy machinery.

## Modules

**Module A — RUL Prediction**
- LSTM trained on NASA CMAPSS turbofan engine dataset
- Predicts remaining useful life (RUL) from 16 sensor readings
- Achieved RMSE of 14.86 on test set (competitive with published results)
- Maintenance alert system with configurable threshold

**Module B — Visual Fault Detection**
- Fine-tuned ResNet18 CNN on MVTec AD metal nut dataset
- Classifies 5 fault types: good, bent, color, flip, scratch
- 88% test accuracy with weighted loss to handle class imbalance
- Grad-CAM visualizations highlight exact defect location

## Tech Stack
PyTorch · ResNet18 · LSTM · OpenCV · Pandas · Scikit-learn · Streamlit

## Demo
![Module A](assets/module_a.png)
![Module B](assets/module_b.png)

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/predictive-maintenance
cd predictive-maintenance
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Datasets
- [NASA CMAPSS](https://www.kaggle.com/datasets/bishals098/nasa-turbofan-engine-degradation-simulation)
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
