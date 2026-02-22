import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

dataset = pd.read_csv("train.txt", sep=";", header=None, names=["text","emotion"])

print(dataset.head())
print(dataset.isnull().sum())
print(dataset.info())
print(dataset.columns.tolist())
unique_emotions = dataset["emotion"].unique()
print(unique_emotions)

# sns.countplot(x="emotion", data=dataset)
# plt.title("Distribution of Emotions")
# plt.xlabel("Emotion")
# plt.ylabel("Count")
# plt.xticks(rotation=45)
# plt.show()

unique_number={}
i=0
for emotion in unique_emotions:
    unique_number[emotion]=i
    i+=1

dataset["emotion"]=dataset["emotion"].map(unique_number)


# Lower case in converting txt
dataset['text'] = dataset['text'].apply(lambda x: x.lower())
# how to print
print(dataset.head())
# Removing punctuation
import string
def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))

dataset['text'] = dataset[ 'text'].apply(remove_punctuation)
print(dataset.head())

# Remove the numbers
def remove_numbers(text):
    new= " "
    for i in text:
        if not i.isdigit():
            new+=i
    return new

dataset['text'] = dataset['text'].apply(remove_numbers)
print(dataset.head())

# Remove the urls
import re
def remove_urls(text):
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return url_pattern.sub(r'', text)
dataset['text'] = dataset['text'].apply(remove_urls)
print(dataset.head())

# Remove the HTML TAGs
def remove_html_tags(text):
    html_pattern = re.compile(r'<.*?>')
    return html_pattern.sub(r'', text)
dataset['text'] = dataset['text'].apply(remove_html_tags)
print(dataset.head())

# remove Emojis and Special Characters
def remove_emojis(text):
    new=" "
    for i in text:
        if i.isascii():
            new+=i
    return new
dataset['text'] = dataset['text'].apply(remove_emojis)
print(dataset.head())

# Remove the stopwords
# NLTK --> Natural language toolkit
# spacy--> library for advanced natural language processing
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
# stop_words
len(stop_words)
dataset.loc[1]['text']

# covert in array
def remove(text):
    words = text.split()
    cleaned=[]
    for i in words:
        if not i in stop_words:
            cleaned.append(i)
    return " ".join(cleaned)

dataset['text'] = dataset['text'].apply(remove)
dataset.loc[1]['text']
# print(dataset.head())

# train_test_split
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(dataset['text'], dataset['emotion'], test_size=0.2, random_state=42)
print(x_train.shape)
print(x_test.shape)

# Vectoerization
# from sklearn.feature_selection.text import CountVectorizer,TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
vectorizer = CountVectorizer()
x_train_bow=vectorizer.fit_transform(x_train)
x_test_bow=vectorizer.transform(x_test)
print(x_train_bow.shape)
print(x_test_bow.shape)


#  classification  logistic method
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
nb_model= MultinomialNB()
nb_model.fit(x_train_bow, y_train)
pred_nb= nb_model.predict(x_test_bow)
print("Naive Bayes Classification Report:\n", classification_report(y_test, pred_nb))
print("Naive Bayes Confusion Matrix:\n", confusion_matrix(y_test, pred_nb))


# TF-IDE Vectorizer
tfidf_vectorizer = TfidfVectorizer()
x_train_tfidf = tfidf_vectorizer.fit_transform(x_train)
x_test_tfidf = tfidf_vectorizer.transform(x_test)

# Logistic Regression
nb2_model = MultinomialNB()
nb2_model.fit(x_train_tfidf, y_train)
pred_nb2 = nb2_model.predict(x_test_tfidf)
print("Naive Bayes with TF-IDF Classification Report:\n", classification_report(y_test, pred_nb2))
print("Naive Bayes with TF-IDF Confusion Matrix:\n", confusion_matrix(y_test, pred_nb2))

# Logistic Regression
from sklearn.linear_model import LogisticRegression
logistic_model= LogisticRegression(max_iter=1000)
logistic_model.fit(x_train_tfidf, y_train)
pred_logistic= logistic_model.predict(x_test_tfidf)
print("Logistic Regression Classification Report:\n", classification_report(y_test, pred_logistic))
print("Logistic Regression Confusion Matrix:\n", confusion_matrix(y_test, pred_logistic))


