# Text Mining and Sentiment Analysis
# Analyzing President Barack Obama's Tweets with NLTK

import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.probability import FreqDist
from nltk.sentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

# Download NLTK resources (only downloads once)
for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4", "vader_lexicon"]:
    nltk.download(pkg, quiet=True)

# ---------- Step 1: Import the tweets ----------
url = "https://raw.githubusercontent.com/kirenz/twitter-tweepy/main/tweets-obama.csv"
df = pd.read_csv(url)
print("STEP 1: Import the tweets")
print("Number of tweets:", len(df))
print(df[["created_at", "text"]])

# ---------- Step 2: Lowercase ----------
df["text_lower"] = df["text"].str.lower()
df["text_clean"] = df["text_lower"].apply(lambda t: re.sub(r"http\S+", "", t))
print("\nSTEP 2: Lowercase")
print(df["text_lower"].head())

# ---------- Step 3: Tokenize ----------
df["tokens"] = df["text_clean"].apply(word_tokenize)
all_tokens = [tok for tokens in df["tokens"] for tok in tokens]
words = [tok for tok in all_tokens if tok.isalpha()]
print("\nSTEP 3: Tokenize")
print("Total tokens:", len(all_tokens), "| Alphabetic:", len(words))
print(df["tokens"].iloc[0])

# ---------- Step 4: Remove stop words ----------
stop_words = set(stopwords.words("english"))
words_nostop = [w for w in words if w not in stop_words]
print("\nSTEP 4: Remove stop words")
print("Tokens remaining:", len(words_nostop))
print(words_nostop)

# ---------- Step 5: Remove infrequent words ----------
fdist_raw = FreqDist(words_nostop)
frequent_words = [w for w in words_nostop if fdist_raw[w] >= 2]
print("\nSTEP 5: Remove infrequent words (freq < 2)")
print("Tokens remaining:", len(frequent_words))
print(sorted(set(frequent_words)))

# ---------- Step 6: Lemmatize ----------
lemmatizer = WordNetLemmatizer()
lemmas = [lemmatizer.lemmatize(w) for w in words_nostop]
print("\nSTEP 6: Lemmatize")
print(lemmas)

# ---------- Step 7: Word cloud ----------
wc_text = " ".join(lemmas)
wordcloud = WordCloud(width=1000, height=600, background_color="white",
                      colormap="viridis", random_state=42).generate(wc_text)
plt.figure(figsize=(12, 7))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud - Most Frequent Words in Obama's Tweets")
plt.show()
print("\nSTEP 7: Word cloud displayed")

# ---------- Step 8: Most frequent words ----------
fdist = FreqDist(lemmas)
top10 = fdist.most_common(10)
print("\nSTEP 8: Most frequent words")
for word, count in top10:
    print(f"{word:15s} {count}")

plt.figure(figsize=(10, 6))
plt.bar([w for w, c in top10], [c for w, c in top10], color="steelblue")
plt.title("Top 10 Most Frequent Words in Obama's Tweets")
plt.xlabel("Word")
plt.ylabel("Frequency")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ---------- Step 9: Sentiment analysis ----------
sia = SentimentIntensityAnalyzer()
df["sentiment"] = df["text"].apply(lambda t: sia.polarity_scores(t))
df["neg"]      = df["sentiment"].apply(lambda s: s["neg"])
df["neu"]      = df["sentiment"].apply(lambda s: s["neu"])
df["pos"]      = df["sentiment"].apply(lambda s: s["pos"])
df["compound"] = df["sentiment"].apply(lambda s: s["compound"])

def label(c):
    if c >=  0.05: return "Positive"
    if c <= -0.05: return "Negative"
    return "Neutral"

df["sentiment_label"] = df["compound"].apply(label)
print("\nSTEP 9: Sentiment analysis")
print(df[["text", "neg", "neu", "pos", "compound", "sentiment_label"]])

# ---------- Step 10: Popularity score ----------
df["popularity_score"] = ((df["compound"] + 1) / 2 * 100).round(1)
print("\nSTEP 10: Popularity score")
print(df[["text", "compound", "sentiment_label", "popularity_score"]])
print("Average popularity score:", round(df["popularity_score"].mean(), 1))
