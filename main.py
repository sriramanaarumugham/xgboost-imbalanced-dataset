from src.data_preprocessing import load_and_preprocess_data
from src.model import get_xgb_model
from src.train import train_model
from src.evaluate import evaluate_model
import numpy as np

X_train, X_test, y_train, y_test = load_and_preprocess_data("data/data.csv")

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = get_xgb_model(scale_pos_weight)

best_model = train_model(model, X_train, y_train)

evaluate_model(best_model, X_test, y_test)
