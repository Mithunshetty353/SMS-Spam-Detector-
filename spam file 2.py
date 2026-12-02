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

# In[7]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
sns.set_style("whitegrid")


# In[8]:


import pandas as pd

df = pd.read_csv(
    r"C:\Users\Dell\Downloads\archive (1)\spam.csv",
    encoding="latin-1"
)

df = df.drop(["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], axis=1)

print(df.head())


# ---
# ## step3-Explore the data

# In[9]:


df.info()


# In[10]:


print("\nMissing value:\n",df.isnull().sum())
print("\n Duplicate rows",df.duplicated().sum())


# In[11]:


print(df["label"].value_counts())
df["label"].value_counts().plot(kind="bar",title="spam detection")
plt.show()


# In[12]:


print(df["label"].value_counts())


# In[13]:


df["text"] = df["text"].fillna("").astype(str).str.strip()


# In[14]:


print(df["label"].value_counts(dropna=False))


# In[15]:


df = df.dropna(subset=["label"])


# In[16]:


print(df["label"].unique())


# In[17]:


print(df["label"].unique())


# In[18]:


from sklearn.feature_extraction.text import CountVectorizer

for category in df["label"].unique():
    data = df.loc[df["label"] == category, "text"].dropna()

    cv = CountVectorizer(stop_words="english", max_features=8)

    cv.fit(data)

    print(f"{str(category):9s}: {', '.join(cv.get_feature_names_out())}")


# ---
# ## clean the data

# In[21]:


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


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




