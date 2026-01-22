import xgboost as xgb

def get_xgb_model(scale_pos_weight):
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight,
        random_state=42
    )
    return model
