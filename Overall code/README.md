## Project Overview

This project converts the notebook-based implementation and the conference paper *“Deep Learning-Based Sentiment Analysis in English Literature”* [`file:///c%3A/Users/shabn/OneDrive/Documents/Final%20Paper.pdf`] into a production-ready full‑stack web application.

- **Backend**: FastAPI (Python) with classical ML (Naive Bayes, Logistic Regression, SVM) and deep learning models (CNN, LSTM, BiLSTM, CNN+LSTM, Attention‑LSTM).
- **Frontend**: Plain HTML + CSS + JavaScript using the Fetch API.
- **Final prediction model**: Automatically selected best model based on accuracy / F1; in practice, this will typically be the **Attention‑LSTM**, reflecting the paper’s results.

---

## Project Structure

- `backend/`
  - `main.py` – FastAPI app (`/predict`, `/model-info`) and inference logic.
  - `preprocessing.py` – Text cleaning, label preparation, classical feature utilities.
  - `models.py` – Keras model builders (CNN, LSTM, BiLSTM, CNN+LSTM, Attention‑LSTM).
  - `train.py` – Training pipeline, evaluation, best‑model selection, artifact saving.
- `frontend/`
  - `index.html` – Academic‑style UI.
  - `style.css` – Layout and styling.
  - `script.js` – Fetch‑based integration with FastAPI.
- `models/` (created after training)
  - `best_model.h5` – Best Keras deep learning model (typically Attention‑LSTM).
  - `label_encoder.pkl` – Scikit‑learn LabelEncoder for `negative/neutral/positive`.
  - `tokenizer.pkl` – Keras Tokenizer for sequence preparation.
  - `model_info.json` – Model metrics and metadata.
- `requirements.txt` – Python dependencies.

---

## 1. Setup & Installation

1. **Create and activate a virtual environment (recommended)**  
   From the project root (`raji_final_year`):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   ```

2. **Install dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Prepare the dataset**

   Place your preprocessed CSV (e.g. `Customer_Reviews.csv`) under a `data` folder:

   ```text
   data/Customer_Reviews.csv
   ```

   The CSV must include at least:

   - `review description` – text of the review
   - either `sentiment` (values: `positive`, `negative`, `neutral`) **or** `reviewer rating` (1–5), which will be mapped to sentiment as in the notebook and paper.

---

## 2. Train Models & Save Best Model

From the project root, run a small helper script (you can run this in a Python shell):

```bash
python -c "from backend.train import train_and_select_best; best, info = train_and_select_best('data/Customer_Reviews.csv', model_dir='models'); print(best)"
```

This will:

- Train **Naive Bayes, Logistic Regression, SVM** (TF‑IDF).
- Train **CNN, LSTM, BiLSTM, CNN+LSTM, Attention‑LSTM** (Keras, TensorFlow).
- Evaluate each with accuracy and macro‑F1.
- **Select the best model** (highest F1, then accuracy; if tied, prefer Attention‑LSTM as in the paper).
- Save:
  - `models/best_model.h5`
  - `models/label_encoder.pkl`
  - `models/tokenizer.pkl`
  - `models/model_info.json`

---

## 3. Run the FastAPI Backend

From the project root:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The main endpoints:

- `GET /model-info`  
  Returns JSON:

  ```json
  {
    "model_name": "Attention-LSTM",
    "accuracy": 97.0,
    "f1_score": 97.0
  }
  ```

- `POST /predict`  
  Request body:

  ```json
  {
    "text": "A beautifully written, emotionally rich novel.",
    "review_length_type": "medium",
    "rating": 5
  }
  ```

  Response:

  ```json
  {
    "sentiment": "positive",
    "confidence": 97.42,
    "keywords": ["beautifully", "emotionally", "rich"],
    "model_name": "Attention-LSTM"
  }
  ```

---

## 4. Run the Frontend

1. Open `frontend/index.html` directly in your browser, or serve the `frontend/` folder with a lightweight static server.

2. Ensure the FastAPI backend is running on `http://127.0.0.1:8000` (the URL used in `script.js`).

3. In the UI:

   - Paste a **book review / literary paragraph / excerpt** into the main text area.
   - Optionally choose **Review Length Type** (Short / Medium / Long).
   - Optionally enter a **Rating (1–5)**.
   - Click **“Analyze Sentiment”**.

4. The output card will display:

   - **Predicted sentiment** (Positive / Neutral / Negative)
   - **Confidence score** (%)
   - **Model used** (e.g., Attention‑LSTM)
   - **Highlighted keywords** derived from the attention mechanism when the selected model supports it.

---

## 5. Notes on Methodology Alignment

- Classical baselines (Naive Bayes, Logistic Regression, SVM) and deep models (CNN, LSTM, BiLSTM, CNN+LSTM, Attention‑LSTM) follow the structure and hyperparameters of the notebook and the paper [`file:///c%3A/Users/shabn/OneDrive/Documents/Final%20Paper.pdf`].
- The preprocessing pipeline:
  - lowercasing, removal of non‑alphabetic characters
  - stopword removal using NLTK
  - sentiment mapping from 1–5 rating where applicable
- Word2Vec embeddings are trained (via Gensim) to reflect the paper’s methodology, and the deep models learn task‑specific embeddings via Keras.
- An attention‑based BiLSTM model is used to surface **interpretable keyword highlights**, consistent with the paper’s emphasis on attention mechanisms for literary sentiment.

