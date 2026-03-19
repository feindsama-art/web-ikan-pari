from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

# load model dan encoder
model = joblib.load("../machine_learning/model/model.pkl")
encoder = joblib.load("../model/station_encoder.pkl")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    station1 = data["station1"]
    event = data["event"]

    # ubah station menjadi angka
    station_code = encoder.transform([station1])[0]

    input_data = pd.DataFrame(
        [[station_code, event]],
        columns=["STATIONNAME1", "NONRESIDENCEEVENT"]
    )

    # prediksi
    prediction = model.predict(input_data)

    # ubah kembali ke nama station
    predicted_station = encoder.inverse_transform(prediction)[0]

    return jsonify({
        "predict_station": predicted_station
    })


if __name__ == "__main__":
    app.run(debug=True)
