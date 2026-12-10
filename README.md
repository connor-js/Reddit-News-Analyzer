# Reddit News Analyzer

Measures the overall mood of the comment section on the day's top **r/news** post. Comments are scored by a
custom **LSTM sentiment classifier** (*happy / neutral / unhappy*). It was trained on a dataset of ~9,000 Reddit
comments that I labeled automatically with GPT-4o-mini.

*Built October 2024 (personal project).*

## How it works
```
 r/news top posts ──► PRAW scraper ──► GPT-4o-mini labels each comment ──► SQLite dataset (~9k comments)
                                                                                 │ 80/20 split
                                                                                 ▼
 today's top post ──► comments ──► trained LSTM ──► per-comment sentiment + overall breakdown (CSV)
```

| Stage | Folder | What it does |
|---|---|---|
| 1. Data collection | repo root (`generate_dataset.py`, `reddit_api_functions.py`, `data_split.py`) | Pulls top r/news posts and their first-level comments with PRAW. Asks GPT-4o-mini to label each comment in the context of the post title. Stores everything in `reddit_posts.db`, then splits it 80/20 into training and test tables (`reddit_posts_split.db`). |
| 2. Model training | `model_training/` | Cleans and tokenizes title + comment, builds a vocabulary and pads sequences to 200 tokens. Trains a 2-layer LSTM (400-d embeddings, 256 hidden units, dropout 0.5) for 5 epochs. Labels from GPT are normalized (trailing spaces, numbering) before training. `testing.py` reports test accuracy next to the majority-class baseline, per-class precision/recall/F1 and a confusion matrix. Current model: 54.8% accuracy, macro-F1 0.42 (majority baseline 58.0%). |
| 3. Analyzer | `runnable_analyzer/` | Fetches today's top r/news post, runs up to 500 comments through the trained model, and writes `sentiment_analysis_results.csv` plus a summary. |

## Setup
```bash
pip install -r requirements.txt
export REDDIT_CLIENT_ID=...        # https://www.reddit.com/prefs/apps (script app)
export REDDIT_CLIENT_SECRET=...
export OPENAI_API_KEY=...          # only needed to regenerate the dataset
```

## Usage
```bash
# Run the analyzer with the included pre-trained model
cd runnable_analyzer && python reddit_sentiment_analysis.py

# Retrain from the included dataset
cp reddit_posts_split.db model_training/reddit_posts.db
cd model_training && python trainer.py && python testing.py

# Rebuild the dataset from scratch (uses the OpenAI API)
python generate_dataset.py && python data_split.py
```

## Tech
Python · PyTorch (LSTM) · PRAW (Reddit API) · OpenAI API · pandas · scikit-learn · SQLite
