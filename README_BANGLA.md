# CIFAR-10 Streamlit Run-Ready Project (ML + CNN)

## এই Project-এ Run করার ফাইল কোথায়?
- `app.py` = Streamlit-এর main application file
- `setup_and_run_windows.bat` = Windows-এ প্রথমবার setup + run (double-click)
- `run_app_windows.bat` = পরেরবার শুধু app চালানোর জন্য
- `run_app_mac_linux.sh` = macOS/Linux launcher
- `requirements.txt` = প্রয়োজনীয় Python packages
- `ml_utils.py` = HOG feature extraction helper
- `models/` = Colab-এ train করা model files রাখার জায়গা

## সবচেয়ে গুরুত্বপূর্ণ: Colab-এর কোন ফাইলগুলো লাগবে?
Notebook-এর শেষের দিকে:
1. `Save all deployment artifacts to Google Drive`
2. `Package trained models into one ZIP`
3. `Optional: download trained model ZIP to your computer`

এই cell-গুলো run করুন। `trained_models_for_streamlit.zip` download হবে। ZIP extract করে তার `models/` folder-এর ভিতরের ফাইলগুলো এই project-এর `models/` folder-এ copy করুন।

Expected files:
```text
models/
  cnn_model.keras
  ml_hog_svm.joblib
  class_names.json
  metrics.json
```

**শুধু accuracy/precision/recall result text বা screenshot paste করলে app prediction করতে পারবে না।** Actual `.keras` এবং `.joblib` model artifacts লাগবে।

## Windows: এক ক্লিকে প্রথমবার চালানো
1. Python 3.11 (64-bit) install করুন।
2. ZIP extract করুন।
3. Trained artifacts `models/` folder-এ copy করুন।
4. `setup_and_run_windows.bat` double-click করুন।
5. Browser-এ Streamlit app খুলবে (সাধারণত `http://localhost:8501`)।

পরেরবার শুধু `run_app_windows.bat` double-click করুন।

## Windows: manual commands
```bat
cd CIFAR10_Streamlit_Run_Ready
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python check_models.py
streamlit run app.py
```

## macOS / Linux
```bash
chmod +x run_app_mac_linux.sh
./run_app_mac_linux.sh
```

## Online deployment: Streamlit Community Cloud
1. GitHub-এ নতুন repository তৈরি করুন।
2. `app.py`, `ml_utils.py`, `requirements.txt`, `check_models.py` এবং trained `models/` folder upload করুন।
3. Streamlit Community Cloud-এ GitHub দিয়ে sign in করুন: https://share.streamlit.io/
4. Create app → repository/branch নির্বাচন → Main file path `app.py` দিন।
5. Advanced settings-এ Python 3.11 নির্বাচন করুন (যদি option থাকে), তারপর Deploy করুন।
6. CIFAR-10 dataset archive upload করার দরকার নেই; prediction-এর জন্য trained model artifacts-ই যথেষ্ট।

## যদি app চালু না হয়
- `check_models.py` চালিয়ে missing model file আছে কি না দেখুন।
- Python 3.11 64-bit ব্যবহার করুন।
- `requirements.txt` install শেষ হয়েছে কি না দেখুন।
- Streamlit command অবশ্যই project root folder থেকে চালান।
