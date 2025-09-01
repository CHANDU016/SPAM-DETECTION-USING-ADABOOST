from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import joblib, numpy as np
from pathlib import Path

model = joblib.load("adaboost_model.pkl")

class InputFeatures(BaseModel):
    features: list

app = FastAPI(title="Spam Detection API with AdaBoost")


app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=FileResponse)
def home_page():
    return FileResponse(Path("static/index.html"))


@app.post("/predict")
def predict(data: InputFeatures):
    x = np.array(data.features, dtype=float).reshape(1, -1)
    pred = model.predict(x)[0]
    proba = model.predict_proba(x).tolist()
    return {"prediction": int(pred), "probabilities": proba}
