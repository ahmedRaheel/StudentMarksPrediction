# model_manager.py

import os
import joblib
import torch

from model import StudentMarksPredictorModel


class ModelManager:
    MODEL_DIR = "models"
    MODEL_PATH = os.path.join(MODEL_DIR, "student_marks_model.pth")
    SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
    CHECKPOINT_PATH = os.path.join(MODEL_DIR, "checkpoint.pth")

    @staticmethod
    def ensure_model_dir():
        os.makedirs(ModelManager.MODEL_DIR, exist_ok=True)

    @staticmethod
    def save_model(model: StudentMarksPredictorModel, path: str = None):
        ModelManager.ensure_model_dir()

        save_path = path or ModelManager.MODEL_PATH

        torch.save(
            model.state_dict(),
            save_path
        )

        print(f"Model saved: {save_path}")

    @staticmethod
    def load_model(path: str = None, device: str = "cpu") -> StudentMarksPredictorModel:
        load_path = path or ModelManager.MODEL_PATH

        model = StudentMarksPredictorModel()

        model.load_state_dict(
            torch.load(
                load_path,
                map_location=torch.device(device)
            )
        )

        model.to(device)
        model.eval()

        return model

    @staticmethod
    def save_scaler(scaler, path: str = None):
        ModelManager.ensure_model_dir()

        save_path = path or ModelManager.SCALER_PATH

        joblib.dump(
            scaler,
            save_path
        )

        print(f"Scaler saved: {save_path}")

    @staticmethod
    def load_scaler(path: str = None):
        load_path = path or ModelManager.SCALER_PATH

        return joblib.load(load_path)

    @staticmethod
    def save_checkpoint(
        model: StudentMarksPredictorModel,
        optimizer,
        epoch: int,
        loss: float,
        path: str = None
    ):
        ModelManager.ensure_model_dir()

        save_path = path or ModelManager.CHECKPOINT_PATH

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        }

        torch.save(
            checkpoint,
            save_path
        )

        print(f"Checkpoint saved: {save_path}")

    @staticmethod
    def load_checkpoint(
        model: StudentMarksPredictorModel,
        optimizer,
        path: str = None,
        device: str = "cpu"
    ):
        load_path = path or ModelManager.CHECKPOINT_PATH

        checkpoint = torch.load(
            load_path,
            map_location=torch.device(device)
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        model.to(device)

        epoch = checkpoint["epoch"]
        loss = checkpoint["loss"]

        print(f"Checkpoint loaded from epoch {epoch}")

        return model, optimizer, epoch, loss

    