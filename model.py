import pandas as pd
import pickle  #tosave py objecs into filest
from sklearn.model_selection import train_test_split   #spliting data into training and testing
from sklearn.feature_extraction.text import TfidfVectorizer     #converting text into numbers
# tf = count of word in document​ / total words in doc
# idf = Inverse Document Frequency
# tf-idf = final score

from sklearn.linear_model import LogisticRegression  #for classification [ real or fake, yes or no]
from sklearn.metrics import accuracy_score  #check model accuracy

import re


# --------------------------Load datasets--------------------------

fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# --------------------------- Add labels--------------------------------------

# Adding lables that this data is fake and real

fake["label"] = "FAKE"
true["label"] = "REAL"

# ------------------------------ Combine datasets----------------------------------
# merge both datasets into one single dataset.

df=pd.concat([fake, true], axis=0)

# ---------------------Use only required column--------------------------------------
# text → news content
# label → FAKE/REAL

df=df[["text", "label"]]


# ---------------------------- Remove null values -----------------------------

df=df.dropna()

# -----------------------------clean text ----------------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\(.*?\)", "", text)   # 🔥 remove (Reuters)
    text = re.sub(r"http\S+", "", text)          # remove URLs
    text = re.sub(r"[^a-zA-Z ]", "", text)       # remove special characters
    text = re.sub(r"\s+", " ", text)             # remove extra spaces
    return text.strip()

df["text"] = df["text"].apply(clean_text)


# -------------------------------- Shuffle data ---------------------------------
# Shuffle the dataset randomly and reset row numbers cleanly

df = df.sample(frac=1,random_state=42).reset_index(drop=True)

# ---------------------------Features & labels -----------------------
# x → input (news text)
# y → output (FAKE/REAL)

x=df["text"]
y=df["label"]


# -----------------------------------test and train----------------------------------

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2,stratify=y,random_state=42)
# same proportion of FAKE and REAL in both train & test
# Controls randomness (so results are reproducible)


# -----------------------------Vectorization---------------------------------------

vectorizer = TfidfVectorizer(stop_words='english',max_df=0.7) # ,ngram_range=(1,2)  #converts words into numbers   
# # Removes words that appear in more than 70% of documents

x_train_vec = vectorizer.fit_transform(x_train)   #fit -- Learns from the training data
                                                   #transform -- text to num
x_test_vec=vectorizer.transform(x_test)  # only tranform no fit




model = LogisticRegression(max_iter=1000)       #,class_weight='balanced')    # This fixes bias toward REAL
model.fit(x_train_vec, y_train)


y_pred=model.predict(x_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))

# ------------------------Save---------------------------------

pickle.dump(model, open("model.pkl", "wb"))                    # dump -- save an object into a file
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))           #wb - write binary


print("\nModel trained successfully ")


while True:
    news=input("\nEnter news or type 'exit': ")

    if news.lower() == "exit":
        break
    news_clean = clean_text(news)
    vec = vectorizer.transform([news_clean])
    result = model.predict(vec)

    # Output
    if result[0] == "FAKE":
        print(" Fake News")
    else:
        print(" Real News")








