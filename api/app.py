from flask import Flask
from flask import request
import subprocess
import sys

app = Flask(__name__)


@app.route("/")
def home():
    return (
        "Weather API is running. Use /predict?district_id=1&forecast_hours=24 or /predict to run all districts."
    )

@app.route("/predict")
def predict():
    district_id = request.args.get("district_id")
    forecast_hours = request.args.get("forecast_hours")
    command = [sys.executable, "model/predict.py"]
    if district_id:
        command.extend(["--district-id", district_id])
    if forecast_hours:
        command.extend(["--forecast-hours", forecast_hours])

    result = subprocess.check_output(command)
    return result.decode()

if __name__ == "__main__":
    app.run()