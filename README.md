# Email Spam Intelligence System

An AI-powered email spam classification application built with
Natural Language Processing and Machine Learning.

## Features

- Single email Spam/Ham classification
- CSV-based batch email analysis
- Downloadable classification results
- Model performance dashboard
- Premium black and yellow Streamlit interface

## Machine Learning Model

The application uses a TF-IDF vectorizer and Linear Support Vector
Classifier (LinearSVC), trained with balanced class weights.

| Metric | Result |
|---|---:|
| Model Version | V3 |
| Training Records | 44,358 |
| Validation Records | 9,505 |
| Independent Test Records | 9,506 |
| Test Accuracy | 99.716% |
| Spam Precision | 99.622% |
| Spam Recall | 99.914% |
| Spam F1 Score | 99.768% |
| TF-IDF Features | 20,000 |

The reported metrics are from a random held-out test split.
They do not guarantee equivalent performance on emails from entirely
unseen sources. The model may misclassify legitimate messages.

## Tech Stack

- Python
- Streamlit
- Scikit-learn
- TF-IDF
- LinearSVC
- Pandas
- Joblib

## Project Structure

```text
EMAIL-SPAM-INTELLIGENCE-SYSTEM/
├── app.py
├── requirements.txt
├── README.md
└── spam_intelligence_model/
    ├── spam_classifier_pipeline_v3.joblib
    └── model_metadata_v3.json
```

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## Deployment

This project is designed for deployment through Streamlit Community
Cloud by connecting the GitHub repository and selecting `app.py`.

## Important Note

The classifier's decision score is a model margin, not a probability.
This project is an educational machine-learning demonstration and is
not a replacement for professional email security systems.
