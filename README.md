# Text Mining & Sentiment Analysis of Obama's Tweets

An end-to-end natural language processing (NLP) pipeline that turns raw social-media text into quantified sentiment scores, using NLTK — the standard Python toolkit for text mining.

## Business Problem

Communications teams and brand managers need to understand the tone of public messaging: what themes a public figure or brand emphasizes, and whether each message lands as positive or negative with an audience. Doing this by hand doesn't scale — this project demonstrates the automated pipeline that does, applied to real tweets from President Barack Obama's account.

## Data

Tweets from Barack Obama's official Twitter/X account (May 2022), loaded directly from a [public GitHub dataset](https://github.com/kirenz/twitter-tweepy) — no local data file needed. The corpus is deliberately small, which makes every transformation step visible and verifiable; the identical pipeline scales to thousands of documents unchanged.

## Approach

The classic text-mining workflow, step by step:

1. **Normalize** — lowercase all text and strip URLs with regular expressions
2. **Tokenize** — split each tweet into individual words (`word_tokenize`)
3. **Remove stop words** — drop common filler words ("the", "and") that carry no signal
4. **Lemmatize** — reduce words to their dictionary root ("shootings" → "shooting") so variants count as one theme
5. **Visualize** — word cloud and top-10 frequency chart of the dominant themes
6. **Sentiment analysis** — score every tweet with **VADER** (negative / neutral / positive / compound), a lexicon model tuned specifically for social media
7. **Business metric** — rescale the compound score into an intuitive 0–100 "popularity score" for non-technical reporting

## Key Findings

- The dominant themes surface immediately: *need*, *proud*, and *american* are the most repeated lemmas — a mix of calls to action and affirmation
- VADER correctly separates tone: tweets about the Buffalo shootings score strongly **negative** (compound −0.65), while the scholarship announcement scores strongly **positive** (+0.93)
- Compressed to the 0–100 popularity scale, the tweets average **63** — usable at a glance by a communications team tracking message tone over time

**Business value:** the same pipeline applies directly to brand mentions, product reviews, and customer-support tickets — anywhere a company needs to turn unstructured text into a trackable metric.

## Tools & Skills

**Python** · pandas · NLTK (tokenization, stop words, WordNet lemmatizer, VADER sentiment) · WordCloud · Matplotlib · regular expressions

Text preprocessing, natural language processing, sentiment analysis, feature engineering from unstructured data, data visualization.

## Files

- `tweet_sentiment_analysis_nltk.ipynb` — the notebook with all steps and outputs
- `tweet_sentiment_analysis.py` — the same pipeline as a runnable standalone script

## How to Run

```bash
pip install pandas nltk wordcloud matplotlib jupyter
jupyter notebook tweet_sentiment_analysis_nltk.ipynb
```

The notebook downloads the required NLTK resources (tokenizer, stop words, VADER lexicon) automatically on first run.
