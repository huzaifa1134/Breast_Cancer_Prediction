# Breast Cancer Prediction

A small machine learning app that classifies a breast tumor as **malignant** or **benign** from 30 cell-nucleus measurements. A logistic regression model is trained on the Wisconsin Breast Cancer dataset and served through an interactive Streamlit interface.

> **Disclaimer:** This is an educational project. It is not a medical device and must not be used for diagnosis.

## How It Works

1. `train_model.py` loads the Breast Cancer Wisconsin dataset from scikit-learn, splits it 80/20 (`random_state=42`), trains a `LogisticRegression` model, and saves it to `cancer_model.joblib`.
2. `streamlit_app.py` loads the saved model and shows one input field for each of the 30 features (radius, texture, perimeter, area, smoothness, and so on, as mean, error, and worst values).
3. Clicking **Predict** runs the model and shows whether the tumor is malignant or benign.

## Tech Stack

Python · scikit-learn · pandas · NumPy · joblib · Streamlit

## Getting Started

```bash
git clone https://github.com/huzaifa1134/Breast_Cancer_Prediction.git
cd Breast_Cancer_Prediction

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Optional: retrain the model
python train_model.py

# Launch the app
streamlit run streamlit_app.py
```

A pre-trained `cancer_model.joblib` is included, so you can skip the training step.

## Project Structure

```
├── train_model.py      # Train and save the model
├── streamlit_app.py    # Streamlit UI
├── cancer_model.joblib # Trained model
└── requirements.txt
```

## Author

**Huzaifa Jawed** — [GitHub](https://github.com/huzaifa1134) · [LinkedIn](https://www.linkedin.com/in/huzaifa-jawed-030ab7275/)
