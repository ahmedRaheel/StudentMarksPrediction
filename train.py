import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import StudentMarksPredictorModel
from dataset import StudentMarksPredictor
from model_manager import ModelManager


def train():
    data = StudentMarksPredictor("data/Student_Marks.csv")

    loader = DataLoader(
        data,
        batch_size=16,
        shuffle=True
    )

    model = StudentMarksPredictorModel()

    loss_fn = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    epochs = 1000

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for features, targets in loader:
            predictions = model(features)

            loss = loss_fn(predictions, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if epoch % 50 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss:.4f}")

        if epoch % 100 == 0 and epoch > 0:
            ModelManager.save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                loss=total_loss
            )

    ModelManager.save_model(model)

    print("Training completed.")


if __name__ == "__main__":
    train()