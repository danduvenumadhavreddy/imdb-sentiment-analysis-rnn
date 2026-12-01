# 🎬 IMDB Movie Review Sentiment Analysis using RNN (PyTorch)

A binary sentiment classifier that labels IMDB movie reviews as **positive** or **negative**. It combines an NLTK text-preprocessing pipeline, **TF-IDF** vectorization and a **PyTorch RNN**.

## 📌 Overview

| Item | Detail |
|---|---|
| Task | Binary text classification (sentiment analysis) |
| Framework | PyTorch, scikit-learn, NLTK |
| Dataset | IMDB Dataset of 50K Movie Reviews (not included, see below) |
| Samples after de-duplication | 49,582 |
| Features | TF-IDF, top 5,000 terms |
| Test accuracy | **85.16%** |

## 📊 Dataset

> ⚠️ The dataset is **not included** in this repository because of its size (~65 MB).

**Download it from Kaggle:**
[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

**Option 1: Manual**
1. Download the zip from the link above
2. Extract `IMDB Dataset.csv`
3. Place it in the project root, next to the notebook

**Option 2: Kaggle CLI**
```bash
pip install kaggle
kaggle datasets download -d lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
unzip imdb-dataset-of-50k-movie-reviews.zip
```

| Column | Description |
|---|---|
| `review` | Raw movie review text (contains HTML tags) |
| `sentiment` | Label: `positive` / `negative` |

- 50,000 reviews originally, 49,582 after removing duplicates
- No missing values
- Train/test split: 39,665 / 9,917 (80/20, `random_state=42`)

## 🧹 Preprocessing Pipeline

1. Drop duplicate rows
2. Lowercase conversion
3. URL removal (regex)
4. Punctuation and special-character removal (regex)
5. HTML tag removal (regex)
6. Stopword removal (NLTK)
7. Stemming (NLTK `PorterStemmer`)
8. Label encoding (`negative → 0`, `positive → 1`)
9. TF-IDF vectorization (`max_features=5000`)

## 🧠 Model Architecture

```
Input (TF-IDF, 5000) → reshape (batch, 1, 5000) → RNN(hidden=128, 1 layer) → Linear(1) → Sigmoid
```

- **Loss:** Binary Cross-Entropy (`BCELoss`)
- **Optimizer:** Adam
- **Batch size:** 64
- **Epochs:** 10
- **Decision threshold:** 0.5

## 📈 Results

| Metric | Value |
|---|---|
| Test accuracy | **85.16%** |

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/danduvenumadhavreddy/imdb-sentiment-analysis-rnn.git
cd imdb-sentiment-analysis-rnn
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Follow the steps in the [Dataset](#-dataset) section and place `IMDB Dataset.csv` in the project root.

### 4. Run the notebook
```bash
jupyter notebook RNN_for_sentimentanalysis.ipynb
```
NLTK resources (`punkt`, `punkt_tab`, `stopwords`) are downloaded inside the notebook.

## 📁 Project Structure

```
├── RNN_for_sentimentanalysis.ipynb   # Preprocessing, training & evaluation
└── README.md
# IMDB Dataset.csv  <- download separately (see Dataset section)
```

## ⚠️ Known Limitations

- Each TF-IDF vector is fed to the RNN as a **sequence of length 1**, so the recurrent connection is not exploited. The model behaves like a feed-forward network.
- Stopword removal uses substring replacement, which can corrupt words (e.g. "wonderful" → "wderful").
- The test loader is shuffled and accuracy is the only metric reported.

## 🔮 Future Improvements

- Fix stopword removal to filter on whole tokens
- Use real sequences: tokenize, embed (`nn.Embedding`) and feed word order to an RNN/LSTM/GRU
- Add precision, recall, F1 and a confusion matrix
- Compare against Logistic Regression + TF-IDF and a fine-tuned transformer (e.g. DistilBERT)
- Add validation split, early stopping and a prediction function for custom text

## 📚 Dataset Source

IMDB Dataset of 50K Movie Reviews (Maas et al., 2011), available on Kaggle.



MIT (code only; the dataset has its own terms on Kaggle)
MIT
