# start the app

import logging
from fastapi import FastAPI
from routers import predict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),  # prints to terminal
        logging.FileHandler("app.log"),  # saves to app.log
    ],
)

app = FastAPI(
    title="ML Pipeline API",
    description="Upload data or send values → get predictions",
)

app.include_router(predict.router, prefix="/predict", tags=["Predict"])


@app.get("/")
def home():
    return {
        "message": "ML Pipeline API is running",
        "docs": "http://localhost:8000/docs",
    }
