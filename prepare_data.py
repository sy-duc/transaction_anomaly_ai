import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

df = pd.read_csv("data/creditcard.csv")

# Chia dữ liệu thành tập training, tập validation và tập test
train_df, temp_df = train_test_split(
    df,
    test_size=0.3,  # 70% dữ liệu cho tập training, 30% để dành cho tập validation và test (temp)
    random_state=SEED,
    stratify=df["Class"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,  # 50% dữ liệu của temp cho tập validation, 50% cho tập test
    random_state=SEED,
    stratify=temp_df["Class"]
)

# Lưu các tập dữ liệu đã chia vào file CSV
train_df.to_csv("data/train.csv", index=False)
val_df.to_csv("data/val.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print("Data prepared.")
