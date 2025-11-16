# Hearing Loss Risk Prediction Tool

**Author:** Yue Li, et al(2025)  
**Version:** 1.0   

---

## 🧠 Overview

This web application predicts the probability of **hearing loss** based on key indicators.  
It compares **machine learning (XGBoost)** and **traditional logistic regression** models, providing intuitive visual risk bars for each prediction.

---

## ⚙️ Predictors

| Variable | Description |
|-----------|-------------|
| Screening result | 1 = Unilateral referral, 2 = Bilateral referral |
| Craniofacial anomalies | 0 = No, 1 = Yes |
| Birth length (cm) | Continuous value |
| 1-minute Apgar score | Integer (0–10) |
| Age at first diagnosis (months) | Continuous value |

---

## 🚀 Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
