from fastapi import FastAPI
from pydantic  import BaseModel
from model_manager import ModelManager
from model import StudentMarksPredictorModel
import torch

class StudentInput(BaseModel):
    number_courses: float
    time_study: float

app = FastAPI()

model = StudentMarksPredictorModel()
model.load_state_dict(torch.load("models/student_marks_model.pth", map_location="cpu"))
model.eval()

@app.post("/predict")
def predict_marks(request: StudentInput):
    input_tensor = torch.tensor(
        [[request.number_courses, request.time_study]],
        dtype=torch.float32
    )

    with torch.no_grad():
        prediction = model(input_tensor)

    return {
        "number_courses": request.number_courses,
        "time_study": request.time_study,
        "predicted_marks": round(prediction.item(), 2)
    }
