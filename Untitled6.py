#!/usr/bin/env python
# coding: utf-8

# 
# ---
# ## step 1-Understand the problem
# |Question|Answer|
# |---|---|
# |**Target**| (what we predict)	Category of the SMS message|
# |**Task**	|Classification – 2 categories (Binary Classification)|
# |**Features** (clues)	|Words in the SMS message|
# |**Measure**	|Accuracy, Precision, Recall and F1-score|
# |**User**	|A user or organization that wants to identify spam messages and separate them from genuine messages|

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
sns.set_style("whitegrid")


# In[3]:


import pandas as pd

df = pd.read_csv(
    r"C:\Users\Dell\Downloads\archive (1)\spam.csv",
    encoding="latin-1"
)

df = df.drop(["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], axis=1)

print(df.head())


# ---
# ## step3-Explore the data

# In[4]:


df.info()


# In[5]:


print("\nMissing value:\n",df.isnull().sum())
print("\n Duplicate rows",df.duplicated().sum())


# In[6]:


print(df["label"].value_counts())
df["label"].value_counts().plot(kind="bar",title="spam detection")
plt.show()


# In[7]:


print(df["label"].value_counts())


# In[8]:


df["text"] = df["text"].fillna("").astype(str).str.strip()


# In[9]:


print(df["label"].value_counts(dropna=False))


# In[10]:


df = df.dropna(subset=["label"])


# In[11]:


print(df["label"].unique())


# In[12]:


print(df["label"].unique())


# In[13]:


from sklearn.feature_extraction.text import CountVectorizer

for category in df["label"].unique():
    data = df.loc[df["label"] == category, "text"].dropna()

    cv = CountVectorizer(stop_words="english", max_features=8)

    cv.fit(data)

    print(f"{str(category):9s}: {', '.join(cv.get_feature_names_out())}")


# ---
# ## clean the data

# In[14]:


import re


df = df.dropna(subset=["text", "label"])


df = df.drop_duplicates(subset="text")


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean_text"] = df["text"].apply(clean_text)


df = df[df["clean_text"] != ""]


df[["text", "clean_text", "label"]].head()


# In[20]:


from sklearn.model_selection import train_test_split

from sklearn.model_selection import train_test_split

x = df["clean_text"]
y = df["label"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

print("Training data:", len(x_train))
print("Testing data:", len(x_test))

# Split the SMS dataset into training and testing data
# 80% for training and 20% for testing
# x = SMS messages and y = ham/spam labels
# stratify=y maintains the proportion of ham and spam messages


# ---
# ## step 6-turn text into number

# In[21]:


from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)

x_train_vec = tfidf.fit_transform(x_train)
x_test_vec = tfidf.transform(x_test)

print("Each SMS is a row of", x_train_vec.shape[1], "numbers")



# ---
# ## step 7-Train model

# In[23]:


from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Create models to classify SMS messages as ham or spam
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC()
}


# In[24]:


results = []

for name, model in models.items():
    model.fit(x_train_vec, y_train)
    pred = model.predict(x_test_vec)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="binary", pos_label="spam", zero_division=0),
        "Recall": recall_score(y_test, pred, average="binary", pos_label="spam", zero_division=0),
        "F1 Score": f1_score(y_test, pred, average="binary", pos_label="spam", zero_division=0)
    })

results = pd.DataFrame(results).round(3).sort_values(
    "F1 Score", ascending=False
)

results


# In[25]:


from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Select the best model
best_name = results.iloc[0]["Model"]
best_model = models[best_name]

# Predict SMS messages
pred = best_model.predict(x_test_vec)

# Display results
print("Best Model:", best_name)
print(classification_report(y_test, pred))

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, ax=ax, cmap="Blues"
)

plt.title("SMS Spam Detection - " + best_name)
plt.show()


# In[26]:


# Predict training SMS messages
train_pred = best_model.predict(x_train_vec)

# Calculate training F1 score
print("Training F1 Score:",
      round(f1_score(y_train, train_pred, average="macro"), 3))

# Calculate testing F1 score
print("Testing F1 Score:",
      round(f1_score(y_test, pred, average="macro"), 3))


# In[27]:


# New SMS messages
new = [
    "Congratulations! You won a free prize",
    "Hey, how are you?",
    "URGENT! Claim your cash reward now",
    "I will meet you tomorrow"
]

# Predict SMS messages
for sentence, p in zip(
    new,
    best_model.predict(tfidf.transform([clean_text(s) for s in new]))
):
    print(f"{p:9s} <- {sentence}")


# In[ ]:




