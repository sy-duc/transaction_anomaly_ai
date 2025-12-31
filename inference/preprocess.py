import pandas as pd
from inference.schema import FEATURE_ORDER

def preprocess(features, scaler):
    df = pd.DataFrame([features], columns=FEATURE_ORDER)
    x_scaled = scaler.transform(df)
    return x_scaled
