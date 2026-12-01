#!/usr/bin/env python
# coding: utf-8

# import sys
# 
# !{sys.executable} -m pip install pandas numpy matplotlib seaborn nltk wordcloud
# 

# In[23]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import re

from collections import Counter
from wordcloud import WordCloud
from nltk.corpus import stopwords

sns.set_style("whitegrid")

print("All libraries imported successfully!")


# In[24]:


nltk.download('stopwords')


# In[25]:


df = pd.read_csv(
    r"C:\Users\Dell\Downloads\archive (1)\spam.csv",
    encoding="latin-1"
)

df.head()


# In[26]:


print("First five rows:")
display(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()

print("\nColumn names:")
print(df.columns)

print("\nStatistical description:")
display(df.describe(include='all'))


# In[27]:


df = df[['v1', 'v2']]

df.columns = ['label', 'message']

df.head()


# In[28]:


print("Missing values in each column:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())


# In[30]:


print("Total duplicate records:", df.duplicated().sum())


# In[31]:


df.drop_duplicates(inplace=True)

df.reset_index(drop=True, inplace=True)

print("Dataset shape after removing duplicates:", df.shape)


# In[32]:


print(df['label'].value_counts())


# label_counts = df['label'].value_counts()
# 
# display(label_counts.to_frame(name='Count'))

# In[34]:


plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x='label',
    hue='label',
    palette='Set2',
    legend=False
)

plt.title("Spam vs Ham Message Count", fontsize=15)
plt.xlabel("Message Type")
plt.ylabel("Number of Messages")

plt.show()


# In[35]:


plt.figure(figsize=(7,7))

plt.pie(
    df['label'].value_counts(),
    labels=df['label'].value_counts().index,
    autopct='%1.1f%%',
    colors=['skyblue', 'salmon'],
    startangle=90
)

plt.title("Spam vs Ham Percentage")

plt.show()


# In[36]:


df['message_length'] = df['message'].astype(str).apply(len)

df[['label', 'message', 'message_length']].head()


# In[37]:


print("Average message length:")
print(df.groupby('label')['message_length'].mean())


# In[38]:


print("Maximum message length:")
print(df['message_length'].max())

print("\nMinimum message length:")
print(df['message_length'].min())


# In[39]:


plt.figure(figsize=(10,5))

sns.histplot(
    data=df,
    x='message_length',
    hue='label',
    bins=40,
    kde=True,
    palette='Set1'
)

plt.title("Distribution of SMS Message Length")
plt.xlabel("Message Length (Characters)")
plt.ylabel("Frequency")

plt.show()


# In[40]:


plt.figure(figsize=(8,5))

sns.boxplot(
    data=df,
    x='label',
    y='message_length',
    hue='label',
    palette='Set2',
    legend=False
)

plt.title("Message Length Distribution: Spam vs Ham")
plt.xlabel("Message Type")
plt.ylabel("Message Length")

plt.show()


# df['word_count'] = df['message'].apply(
#     lambda x: len(str(x).split())
# )
# 
# df[['message', 'word_count']].head()

# In[42]:


print(df.groupby('label')['word_count'].mean())


# In[43]:


plt.figure(figsize=(8,5))

sns.boxplot(
    data=df,
    x='label',
    y='word_count',
    hue='label',
    palette='pastel',
    legend=False
)

plt.title("Word Count: Spam vs Ham")
plt.xlabel("Message Type")
plt.ylabel("Number of Words")

plt.show()


# In[44]:


stop_words = set(stopwords.words('english'))

all_words = []

for message in df['message']:

    words = re.findall(
        r'\b[a-zA-Z]+\b',
        str(message).lower()
    )

    words = [
        word for word in words
        if word not in stop_words
    ]

    all_words.extend(words)

common_words = Counter(all_words).most_common(15)

common_words_df = pd.DataFrame(
    common_words,
    columns=['Word', 'Frequency']
)

display(common_words_df)


# In[45]:


plt.figure(figsize=(12,6))

sns.barplot(
    data=common_words_df,
    x='Frequency',
    y='Word',
    hue='Word',
    palette='viridis',
    legend=False
)

plt.title("Top 15 Most Common Words in SMS Messages")
plt.xlabel("Frequency")
plt.ylabel("Words")

plt.show()


# In[46]:


spam_messages = df[df['label'] == 'spam']['message']

spam_words = []

for message in spam_messages:

    words = re.findall(
        r'\b[a-zA-Z]+\b',
        str(message).lower()
    )

    words = [
        word for word in words
        if word not in stop_words
    ]

    spam_words.extend(words)

spam_common = Counter(spam_words).most_common(15)

spam_common_df = pd.DataFrame(
    spam_common,
    columns=['Word', 'Frequency']
)

display(spam_common_df)


# In[47]:


plt.figure(figsize=(12,6))

sns.barplot(
    data=spam_common_df,
    x='Frequency',
    y='Word',
    hue='Word',
    palette='Reds_r',
    legend=False
)

plt.title("Top 15 Most Common Words in Spam Messages")
plt.xlabel("Frequency")
plt.ylabel("Words")

plt.show()


# In[48]:


ham_messages = df[df['label'] == 'ham']['message']

ham_words = []

for message in ham_messages:

    words = re.findall(
        r'\b[a-zA-Z]+\b',
        str(message).lower()
    )

    words = [
        word for word in words
        if word not in stop_words
    ]

    ham_words.extend(words)

ham_common = Counter(ham_words).most_common(15)

ham_common_df = pd.DataFrame(
    ham_common,
    columns=['Word', 'Frequency']
)

display(ham_common_df)


# In[49]:


plt.figure(figsize=(12,6))

sns.barplot(
    data=ham_common_df,
    x='Frequency',
    y='Word',
    hue='Word',
    palette='Blues_r',
    legend=False
)

plt.title("Top 15 Most Common Words in Ham Messages")
plt.xlabel("Frequency")
plt.ylabel("Words")

plt.show()


# In[50]:


spam_text = ' '.join(spam_messages.astype(str))

spam_wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color='white',
    stopwords=stop_words,
    colormap='Reds',
    max_words=100
).generate(spam_text)

plt.figure(figsize=(12,6))

plt.imshow(spam_wordcloud, interpolation='bilinear')

plt.axis('off')

plt.title("Spam Messages Word Cloud")

plt.show()


# In[51]:


ham_text = ' '.join(ham_messages.astype(str))

ham_wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color='white',
    stopwords=stop_words,
    colormap='Blues',
    max_words=100
).generate(ham_text)

plt.figure(figsize=(12,6))

plt.imshow(ham_wordcloud, interpolation='bilinear')

plt.axis('off')

plt.title("Ham Messages Word Cloud")

plt.show()


# In[52]:


df['label_num'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

correlation_data = df[
    ['label_num', 'message_length', 'word_count']
]

plt.figure(figsize=(8,6))

sns.heatmap(
    correlation_data.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.show()


# In[53]:


print("================ EDA SUMMARY ================")

print("Total messages:", len(df))

print("\nSpam messages:",
      len(df[df['label'] == 'spam']))

print("Ham messages:",
      len(df[df['label'] == 'ham']))

print("\nDuplicate messages:", df.duplicated().sum())

print("\nMissing values:")
print(df.isnull().sum())

print("\nAverage message length:")
print(df.groupby('label')['message_length'].mean())

print("\nAverage word count:")
print(df.groupby('label')['word_count'].mean())

print("\nTop 10 common words:")
print(Counter(all_words).most_common(10))

print("\nEDA COMPLETED SUCCESSFULLY!")


# In[54]:


df.to_csv(
    "sms_spam_eda.csv",
    index=False
)

print("EDA dataset saved successfully!")


# In[ ]:




