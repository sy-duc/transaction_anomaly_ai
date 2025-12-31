# Demo AI Phát hiện giao dịch bất thường / bình thường

## 1️⃣ Phân tích bài toán

- Input: Thông tin giao dịch
- Output: Phát hiện giao dịch bình thường / bất thường

## 2️⃣ Dataset mẫu

- [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## 3️⃣ Structure project

- ```
  transaction_anomaly/
  │
  ├─ data
  │   ├─ creditcard.csv  # Dữ liệu mẫu
  ├─ prepare_data.py     # Chia dữ liệu train, validation, test
  ├─ fit_scaler.py.py    # Chuẩn hóa dữ liệu
  ├─ dataset.py          # Định nghĩa Dataset
  ├─ model.py            # Định nghĩa Model
  ├─ train.py            # Học
  ├─ validation.py       # Validation
  ├─ test.py             # Test
  ├─ inference           # Sử dụng
  ├─ artifacts
  │   ├─ config.json     # Lưu threshold sau khi validation
  │   ├─ model.pth       # Model chỉ sinh ra sau khi chạy training
  │   ├─ scaler.pkl      # Lưu scaler - thông tin chuẩn hóa dữ liệu
  ├─ main.py             # Triển khai sử dụng thực tế
  └─ requirements.txt
  ```

## 4️⃣ Installation

- ❶ Cài Python chính thức

- ❷ Vào folder project

- ❸ Tạo môi trường ảo

  ```bash
  python -m venv venv
  ```

- ❹ Active môi trường ảo

  ```bash
  venv\Scripts\activate
  ```

- ❺ Cài thư viện bổ sung

  ```bash
  pip install -r requirements.txt
  ```

## 6️⃣ Run Train (chỉ chạy lần đầu để sinh ra `model.pth`)

- ❶ Chia dữ liệu train, validation, test

  ```bash
  python prepare_data.py
  ```

- ❷ Chuẩn hóa dữ liệu

  ```bash
  python fit_scaler.py
  ```

- ❸ Chạy TRAIN tạo model phán đoán giao dịch bình thường / bất thường

  ```bash
  python train.py
  ```

- ❹ Chạy Validation

  ```bash
  python validation.py
  ```

- ❺ Chạy Test đánh giá

  ```bash
  python test.py
  ```

## 5️⃣ Sử dụng

- ❶ Sửa giá trị feature cần phán đoán giao dịch bình thường / bất thường tại `main.py`

- ❷ Chạy phán đoán giao dịch bình thường / bất thường

  ```bash
  python main.py
  ```
