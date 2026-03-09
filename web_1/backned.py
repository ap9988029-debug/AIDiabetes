from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
f1score=pickle.load(open('f1score.pkl','rb'))
accuracy=pickle.load(open('accuracy.pkl','rb'))
recallscore=pickle.load(open('recallscore.pkl','rb'))

features = [
    'Pregnancies','Glucose','BloodPressure','SkinThickness',
    'Insulin','BMI','DiabetesPedigreeFunction','Age'
]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    message = None

    if request.method == "POST":

        gender = request.form['gender']
        pregnancies = 0 if gender == "male" else int(request.form['pregnancies'])

        Age = int(request.form['age'])
        weight = float(request.form['weight'])
        height = float(request.form['height'])
        BMI = weight / (height * height)

        Glucose = int(request.form['glucose'])
        BloodPressure = int(request.form['bloodpressure'])
        SkinThickness = float(request.form['skinthickness'])
        Insulin = int(request.form['insulin'])
        DiabetesPedigreeFunction = float(request.form['dpf'])

        user_input = pd.DataFrame([[pregnancies, Glucose, BloodPressure,
                                    SkinThickness, Insulin, BMI,
                                    DiabetesPedigreeFunction, Age]],
                                  columns=features)

        user_scaled = scaler.transform(user_input)

        prob = model.predict_proba(user_scaled)[0][1]
        probability = round(prob * 100, 2)

        if prob > 0.5:
            prediction = "Diabetic 😢"
            message = """Please consult a diabetes specialist.
                I think you may have diabetes and should get a proper medical checkup."""

        elif prob >= 0.4:
            prediction = "High Risk ⚠️"
            message = """Please go for a medical checkup.
            This condition may affect your health.
            Consider starting regular exercise and following a balanced diet."""

        elif prob >= 0.3:
            prediction = "Moderate Risk 😟"
            message = """Take care of your health.
            This may indicate a prediabetic condition that could affect your health in the long term."""

        else:
            prediction = "Non-Diabetic 😄"
            message = """You appear healthy.
            Keep maintaining a balanced diet and regular exercise to stay fit."""

    return render_template(
        "check.html",
        prediction=prediction,
        probability=probability,
        message=message,
        recallscore=recallscore,
        accuracy=accuracy,
        f1score=f1score
    )

if __name__ == "__main__":
    app.run()
