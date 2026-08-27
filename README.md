# News Category Classifier

A machine learning project that classifies news headlines/articles into their respective categories using NLP techniques.

## Problem Statement

Given the text of a news article (headline and/or short description), predict which category it belongs to (e.g. Politics, Sports, Entertainment, Business, etc.) — a multi-class text classification problem.

## Dataset

This project uses the **[News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset)** by Rishabh Misra, available on Kaggle.

- **Size:** ~210,000 news headlines
- **Categories:** 42 categories (e.g. POLITICS, WELLNESS, ENTERTAINMENT, TRAVEL, STYLE & BEAUTY, PARENTING, etc.)
- **Time period:** 2012–2022
- **Source:** Collected from HuffPost
- **Format:** JSON Lines (`.json`, one JSON object per line)

### Columns

| Column              | Description                                  |
|---------------------|-----------------------------------------------|
| `category`          | Category of the article (target label)       |
| `headline`           | Headline of the article                      |
| `short_description` | Short description/summary of the article     |
| `authors`            | Author(s) of the article                     |
| `link`               | URL to the original article                  |
| `date`               | Date the article was published               |

### How to get the dataset

The dataset is **not included in this repository** due to its size. To use this project:

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/rmisra/news-category-dataset)
2. Place the downloaded `News_Category_Dataset_v3.json` file inside the `data/raw/` folder

## Project Structure

```
news-category-classifier/
├── data/
│   ├── raw/            # place downloaded dataset here
│   └── processed/      # cleaned/processed data
├── notebooks/          # exploration and experimentation
├── src/                # pipeline source code
├── models/             # saved trained models
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
# Clone the repo
git clone https://github.com/<your-username>/news-category-classifier.git
cd news-category-classifier

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Status

🚧 Work in progress — currently in the data preprocessing phase.

## Author

Built and maintained by Ayush Gond.
