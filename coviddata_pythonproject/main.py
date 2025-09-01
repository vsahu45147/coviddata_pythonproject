from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)
f = open("coviddata_pythonproject.pkl", 'rb')
k = pickle.load(f)


@app.route("/")
def show():
    return render_template('index.html')


@app.route('/predict', methods=['POST', 'GET'])
def predict():
    print(request.form)
    features = [int(x) for x in request.form.values()]
    # or

    final_features = [np.array(features)]
    print(final_features)
    result = k.predict(final_features)
    if result[0]==0:
        predicted= " You Are Absolutely OKAY"
    else:
         predicted = "You May Be Suffering From COVID-19"
    return render_template('index.html',COVID_Prediction = "COVID-19 Prediction is that "+predicted)
     # COVID_Prediction is  a variable is a variable which is
    # also defined in HTML as following--><h1><font color="red">{{COVID_Prediction}}</font> </h1>

app.run(debug=True)