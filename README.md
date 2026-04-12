# FakeRadar

FakeRadar is a Streamlit web app for detecting fake news using a machine learning model trained on verified news articles. The app predicts whether a news article is "FAKE" or "REAL" using a calibrated logistic regression pipeline and TF-IDF text features.

## Project Structure

- `app.py` - Streamlit application entrypoint.
- `news_pipeline.joblib` - Serialized machine learning pipeline used for prediction.
- `news_model.joblib` - Serialized trained model artifact.
- `tfidf_vectorizer.joblib` - Serialized TF-IDF vectorizer artifact.
- `news.csv` - Dataset of labeled news articles used for analysis and display.
- `model.ipynb` - Notebook for model exploration, training, or experimentation.

## Features

- Predicts news authenticity from headline and article text.
- Uses a calibrated prediction threshold for better fake/real balance.
- Displays dataset statistics and model information in the sidebar.
- Provides a polished dark-themed UI via custom Streamlit styling.

## Requirements

- Python 3.8+
- `streamlit`
- `pandas`
- `numpy`
- `joblib`

## Installation

1. Create a virtual environment:

```bash
python -m venv .venv
```

2. Activate the environment:

- Windows:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- macOS / Linux:
  ```bash
  source .venv/bin/activate
  ```

3. Install dependencies:

```bash
pip install streamlit pandas numpy joblib
```

## Running the App

From the project directory, run:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal to use the app.

## Notes

- Ensure `news_pipeline.joblib` is present in the same folder as `app.py`.
- The model was trained on US political news and may perform differently on other domains.

## License

This project is provided as-is for demonstration and experimentation.
