from flask import Flask, request, render_template
#used to build web applications, user input from webpage, to display html page
import pickle    #to load saved model
import re

app=Flask(__name__)   #tells flask where app is running,, routing and templates


# ==========loading model and vectorizer=================

model=pickle.load(open("model.pkl","rb"))
vectorizer=pickle.load(open("vectorizer.pkl","rb"))

# ======================================================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@app.route("/",methods=["GET","POST"])
def home():
    if request.method=="POST":   #Data is sent from HTML form
        news=request.form["news"]   # gets user input
        
        news_clean=clean_text(news)
        vec=vectorizer.transform([news_clean])  # convert user text to numbers
        
        result=model.predict(vec)    # predicts result
        print("Prediction:", result)
        output="Fake news" if result[0] == "FAKE" else "Real news"  # Converts model output into readable text
        return render_template("index.html",prediction=output)    # Send result to HTML
    return render_template("index.html",prediction="")    # When user first opens page:No prediction yet So empty string


if __name__== "__main__":
    app.run(debug=True)  # auto reloads







