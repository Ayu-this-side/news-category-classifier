# News Category Classifier

A multi-class text classification project that predicts the category of a news article (e.g. POLITICS, SPORTS, ENTERTAINMENT) from its headline and short description.

## Problem Statement

**Input:** News headline + short description (text)
**Output:** One predicted category out of 35 classes

This is a multi-class text classification problem, built and explored as a learning project to go from classic NLP techniques (TF-IDF, Naive Bayes) to more modern approaches (word embeddings).

## Dataset

**[News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset)** by Rishabh Misra (Kaggle) — ~210,000 HuffPost news headlines across 42 original categories, collected 2012–2022.

Not included in this repo due to size. Download it from the link above and place it in `data/raw/`.

| Column | Used? |
|---|---|
| `headline` | ✅ used |
| `short_description` | ✅ used |
| `category` | ✅ target label |
| `link`, `authors`, `date` | ❌ dropped — no predictive value for text-based classification |

## Project Journey

### 1. EDA
- 210k rows, 42 categories, heavily imbalanced (e.g. POLITICS ~35k vs some categories <1000)
- 13 exact duplicate rows found and dropped
- ~19.7k rows had empty `short_description`
- Several near-duplicate categories identified (e.g. `ARTS`, `ARTS & CULTURE`, `CULTURE & ARTS`)

### 2. Data Cleaning & Preprocessing
- Combined `headline` + `short_description` into a single `text` column
- Built a `clean_text()` pipeline: lowercase → remove URLs/HTML → remove punctuation → remove stopwords → stemming (Porter Stemmer)
- Merged overlapping categories (e.g. `PARENTS` → `PARENTING`, `STYLE` → `STYLE & BEAUTY`) — reduced 42 → 35 categories
- Split data 80/20 with stratification to preserve category proportions in both sets

### 3. Baseline Models (TF-IDF features)
Trained and compared three classical models on TF-IDF (unigrams, 5000 features):

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Multinomial Naive Bayes | 0.556 | 0.35 | 0.50 |
| Logistic Regression (balanced) | 0.550 | 0.48 | 0.57 |
| Linear SVM (balanced) | 0.567 | 0.47 | 0.58 |

**Key finding:** Naive Bayes had the highest raw accuracy but performed very poorly on minority categories (several got 0.00 recall). Adding `class_weight='balanced'` (Logistic Regression, SVM) sacrificed a little accuracy on majority classes but dramatically improved fairness across all categories — a much more meaningful trade-off than accuracy alone suggests.

### 4. N-gram Experiment
Retrained SVM with TF-IDF (unigrams + bigrams, 10,000 features):

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Linear SVM + bigrams | **0.586** | **0.49** | **0.60** |

Bigrams (e.g. "white house", "climate change") captured phrase-level meaning that unigrams missed, improving results consistently across almost all categories. **This is the best-performing model in this project.**

### 5. Word Embeddings Experiment (GloVe)
Tried pre-trained GloVe embeddings (100d), averaging word vectors per article, with the same SVM classifier:

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| GloVe (averaged) + SVM | 0.495 | 0.38 | 0.49 |

**Key finding:** Underperformed TF-IDF+bigrams. Simple vector averaging discards word order and sentence structure entirely, diluting the sharp, category-specific word signals that TF-IDF captures well. Also discovered that **stemmed text doesn't match GloVe's vocabulary** (e.g. "football" → "footbal" doesn't exist in GloVe), requiring a separate unstemmed cleaning pipeline for this experiment.

## Best Model

**TF-IDF (unigrams + bigrams, 10,000 features) + Linear SVM (class_weight='balanced')**
- Accuracy: 0.586
- Macro F1: 0.49
- Weighted F1: 0.60

## Key Learnings
- Accuracy alone is misleading on imbalanced datasets — macro F1 reveals how a model treats minority classes.
- `class_weight='balanced'` is a simple, effective way to improve fairness across imbalanced categories.
- Bigrams give classical TF-IDF models a meaningful boost with minimal pipeline changes.
- Naive embedding averaging is a known weak baseline for combining word vectors — it loses word order/structure, and isn't guaranteed to beat well-tuned TF-IDF, especially on short, distinctive text like news headlines.
- Preprocessing must match the downstream technique — stemmed text works fine for TF-IDF but breaks pre-trained embedding lookups.

## Project Structure
```
news-category-classifier/
├── data/
│   ├── raw/            # place downloaded dataset here
│   └── embeddings/      # GloVe vectors (not included, download separately)
├── notebooks/
│   └── news.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
```bash
git clone https://github.com/AyushGond/news-category-classifier.git
cd news-category-classifier
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Status
Exploratory phase complete — classical ML (TF-IDF + Naive Bayes/Logistic Regression/SVM) and word embeddings (GloVe) have been tested and compared. No production model has been packaged/deployed yet, as current accuracy did not meet the bar for deployment. Potential next steps: sequence-aware models (LSTM), transformer-based fine-tuning (e.g. DistilBERT), or further feature engineering.

## Author
Ayush Gond
