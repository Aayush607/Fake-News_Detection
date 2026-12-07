# Fake News Detector

A small Streamlit web application that classifies pasted English news text as **REAL** or **FAKE** using a pre-trained machine learning model.

> **Important:** This is a text-style classifier, not a fact-checking service. Its prediction is not proof that an article is true or false. Verify claims with reliable, independent sources before sharing them.

## Features

- Paste a news title and article into the app.
- Try the built-in real-style and fake-style sample texts.
- Get a REAL or FAKE prediction and the model's probability for that prediction.
- See a warning when the model's fake probability is between 35% and 65%.
- Receive a prompt when the input is shorter than the app's 30-word minimum.

## Requirements

- Python 3.9 or newer (Python 3.13 is also suitable if compatible packages are available)
- The packages listed in `requirements.txt`
- The model file `fake_news_model.joblib`, included in this repository

## Setup

Run these commands from the project directory. Creating a virtual environment is recommended.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

Streamlit prints a local URL in the terminal (usually `http://localhost:8501`). Open it in a browser, paste an English news article, and select **Check karein**. The app expects at least 30 whitespace-separated words for a prediction.

## How it works

1. `app.py` loads `fake_news_model.joblib` with Joblib and caches the loaded model while the Streamlit app is running.
2. The user-provided text is passed to the model's `predict_proba` method.
3. The app interprets the returned values as `[P(real), P(fake)]` and uses 0.5 as the decision threshold:
   - Fake probability at least 50%: **FAKE**
   - Otherwise: **REAL**
4. The fake probability is also shown as a progress bar. Results from 35% through 65% receive an uncertainty notice.

The model is described in the app as using **TF-IDF** features and **Logistic Regression**, trained on the **WELFake dataset**. `text_utils.py` defines the `clean_text` preprocessing function referenced by the serialized model. Keep this module alongside the model and app so Joblib can load the model successfully.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, model loading, input checks, and prediction display |
| `fake_news_model.joblib` | Pre-trained serialized classifier and its associated pipeline |
| `text_utils.py` | Text-cleaning function used by the model pipeline |
| `requirements.txt` | Python package dependencies |
| `README.md` | Project setup and usage documentation |

## Limitations

- The classifier learns patterns in text; it does not look up sources, verify quotes, or check whether an event happened.
- A confident prediction can still be wrong. Writing style, topic, language, or data distribution may affect results.
- The interface and preprocessing are intended for English text. Other languages may produce unreliable output.
- The repository does not include the model training script, dataset, or evaluation metrics, so its accuracy and training process cannot be independently assessed from these files.
- Only use model files from a trusted source. Loading serialized Joblib/pickle artifacts can execute code during deserialization.

## Dependencies

The current `requirements.txt` lists `streamlit`, `scikit-learn`, `joblib`, and `numpy`.

## License

No license is specified in the repository. Add a `LICENSE` file if you intend to grant others permission to use, modify, or distribute this project.
