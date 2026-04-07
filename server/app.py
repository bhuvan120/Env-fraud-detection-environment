from fastapi import FastAPI, Body, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from server.env import env_instance, ObservationModel

app = FastAPI(
    title="OpenEnv Fraud Detection Environment",
    description="A production-ready financial fraud detection environment with OpenEnv-compatible agent APIs.",
    version="1.0.0"
)

class ResetRequest(BaseModel):
    difficulty: Literal["easy", "medium", "hard"] = "hard"

class ActionRequest(BaseModel):
    action: Literal["analyze_order", "flag_fraud", "approve_order", "reject_order", "request_more_info"]

@app.post("/reset", response_model=ObservationModel)
def reset(request: ResetRequest = Body(default=ResetRequest())):
    observation = env_instance.reset(request.difficulty)
    return observation

@app.post("/step")
def step(request: ActionRequest):
    if env_instance.state is None:
        raise HTTPException(status_code=400, detail="Environment has not been initialized. Call /reset first.")

    step_result = env_instance.step(request.action)
    return step_result

@app.get("/state", response_model=ObservationModel)
def state():
    if env_instance.state is None:
        raise HTTPException(status_code=400, detail="Environment has not been initialized. Call /reset first.")
    return env_instance.state

@app.get("/")
def root():
    return {"message": "OpenEnv Fraud Detection Environment is ready", "status": "ok"}
