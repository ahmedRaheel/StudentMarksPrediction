import torch

from model import StudentMarksPredictorModel
from model_manager import ModelManager

def predict(
        number_courses = 2, 
        time_study =10):
    model = ModelManager.load_model()
    model.eval()

    student = torch.tensor(
        [[number_courses, time_study]],
        dtype=torch.float32
    )

    with torch.no_grad():
        logits = model(student)
        probability = torch.sigmoid(logits)
        approved = probability >= 0.5

    print("Marks Probability:", round(probability.item(), 4))
    print("Marks:", float(approved.item()))


if __name__ == "__main__":
    predict()

