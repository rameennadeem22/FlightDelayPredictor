# Flight Delay Predictor ✈️

An interactive machine learning application that predicts flight delays, cancellations, and disruptions using historical flight data and weather information.

The application uses three different machine learning algorithms and provides explainability for each prediction, along with AI-generated analysis using the Groq API.

## 🚀 Live Application

[Try Flight Delay Predictor](https://flightdelaypredictor-ulifq8cezkhgej3cngfsaj.streamlit.app/)

## 📌 Project Overview

Flight delays and cancellations create challenges for passengers, airlines, and airport operations. This project explores how machine learning can help estimate potential flight disruptions using historical flight information and weather-related features.

The system generates three independent predictions:

- Whether a flight will depart 15 or more minutes late.
- Whether a flight will be cancelled.
- Whether a flight will experience an overall disruption.

## 🤖 Machine Learning Models

| Model | Prediction | Explanation Method |
|---|---|---|
| XGBoost | Departure delay of 15+ minutes | SHAP |
| Logistic Regression | Flight cancellation | Feature contributions |
| K-Nearest Neighbors (KNN) | Flight disruption | Similar historical flights |

Each model addresses a different prediction task, so their results may differ.

## ✨ Key Features

- Interactive flight prediction interface built with Streamlit.
- Prediction probabilities for all three outcomes.
- Weather information integration.
- SHAP-based explanations for XGBoost predictions.
- Feature contribution explanations for Logistic Regression.
- Similar historical flight analysis using KNN.
- AI-generated prediction explanations using Groq API.
- Overall flight risk assessment.

## 🧠 Explainable AI

The application goes beyond simply displaying predictions.

It provides explanations to help users understand the factors influencing each model:

- **XGBoost:** SHAP values show how individual features influence the prediction.
- **Logistic Regression:** Feature contributions explain how input variables affect cancellation risk.
- **KNN:** Displays similar historical flights and their outcomes.

The Groq API is used to generate a readable analysis of the model outputs.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Groq API
- Joblib
- Open-Meteo weather API

## ⚙️ Running the Project Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/rameennadeem22/FlightDelayPredictor.git
   cd FlightDelayPredictor
   ```

2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure your Groq API key using Streamlit secrets or an environment variable.

4. Run the application:

   ```bash
   streamlit run app.py
   ```

## 🔐 API Configuration

The application uses a Groq API key for AI-generated explanations.

For local development, configure your key in `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_api_key_here"
```

Do not upload API keys or other private credentials to GitHub.

## ⚠️ Limitations

- Predictions are based on historical data and may not reflect sudden operational changes.
- Model explanations indicate feature influence, not causation.
- KNN explanations use a limited number of similar historical flights.
- Predicted probabilities are statistical estimates, not guaranteed outcomes.
- The application models departure-side outcomes and does not represent actual live flight status.

## 📊 Disclaimer

This application is an educational and predictive analytics project. Its predictions should be treated as statistical estimates rather than definitive flight-status information.
