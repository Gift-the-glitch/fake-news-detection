# 📰 Fake News Detection with NLP and Machine Learning

Fake news (fabricated stories with no real facts or sources, spread by people or bots with hidden agendas) makes online communication more confusing. This project builds classifiers that learn language patterns separating fake content from real news.

The dataset is a small English corpus of **50 fake tweets and 50 real news articles**. Text is cleaned, converted to **TF-IDF** vectors, and used to train and compare four classic models.

## Models

- Logistic Regression
- Decision Tree
- Random Forest
- k-Nearest Neighbors (cosine distance)

## How It Works

1. **Load and label:** combine the real and fake datasets, then keep only the article text and the label (`date`, `title` and `subject` are dropped so the model learns from the text alone)
2. **Clean:** strip wire-service source tags such as "(Reuters) -" when present, keep letters only, lowercase, remove stopwords, lemmatize
3. **Remove** empty and duplicate articles so the same text can't land in both train and test
4. **Split:** 80/20 train/test, stratified so both classes are represented
5. **Vectorize:** TF-IDF, fitted on the training set only
6. **Evaluate:** accuracy, macro F1, confusion matrix and a classification report for each model
7. **Save** the best model (by macro F1) as a scikit-learn pipeline, ready for predictions

In the confusion-matrix output, **"true" news is the positive class**: a True Positive is a real article correctly identified as real.

## Tech Stack

Python · scikit-learn · NLTK · Pandas · joblib

## Getting Started

```bash
git clone https://github.com/Gift-the-glitch/fake-news-detection.git
cd fake-news-detection
pip install -r requirements.txt

# Train, compare the four models, and save the best one
python fake_news_detection.py

# Classify an article with the saved model
python fake_news_detection.py --predict "Paste the article text here"
```

## Results

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Logistic Regression | _fill in_ | _fill in_ |
| Decision Tree | _fill in_ | _fill in_ |
| Random Forest | _fill in_ | _fill in_ |
| k-NN | _fill in_ | _fill in_ |

*(Copy these from the script's "Model comparison" output after running it.)*

## Limitations

- **Very small dataset.** With about 100 samples, the test set has only around 20 articles, so one extra mistake moves accuracy by about 5 points. Treat the numbers as indicative, not definitive.
- **Tweets vs. articles.** Fake items are tweets and real items are news articles, so a model can partly learn *style and length* rather than *truthfulness*. High accuracy here doesn't guarantee it will catch fake news written in a formal article style.
- The model detects **patterns in writing**, not facts. It does not verify claims against real sources.

## Possible Improvements

- Cross-validation instead of a single split
- A larger, more balanced dataset (fake and real in the same format)
- Hyperparameter tuning with `GridSearchCV`
- Word embeddings or transformer models (e.g. BERT)
- A small web app with Streamlit or Flask for live predictions

## Author

Created by [Gift-the-glitch](https://github.com/Gift-the-glitch)
