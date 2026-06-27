import torch
from torch.utils.data import Dataset
import pandas as pd

class StudentMarksPredictor(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)

        self.X = torch.tensor(
            df[["number_courses", "time_study"]].values,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            df[["Marks"]].values,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]