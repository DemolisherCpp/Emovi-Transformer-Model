from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from inference import predict




class Landmark(BaseModel):
    x: float
    y: float

class Frame(BaseModel):
    leftHandLandmarks: list[Landmark]
    rightHandLandmarks: list[Landmark]
    nose: Landmark

class RequestBody(BaseModel):
    frames: list[Frame]

class Message(BaseModel):
    text: str

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for development only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict")
def root(data: RequestBody):
    prediction = predict(data.frames)
    print(prediction)
    return Message(text=prediction[1])

    
    