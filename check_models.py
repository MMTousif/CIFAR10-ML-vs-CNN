from pathlib import Path
import sys

model_dir = Path(__file__).resolve().parent / "models"
required = ["cnn_model.keras", "ml_hog_svm.joblib", "class_names.json"]
missing = [name for name in required if not (model_dir / name).is_file()]

if missing:
    print("\n[MODEL FILES MISSING]")
    for name in missing:
        print(" -", name)
    print("\nColab notebook-এর শেষের দিকে trained_models_for_streamlit.zip তৈরি/download করুন।")
    print("ZIP extract করে তার models/ folder-এর files এই project's models/ folder-এ copy করুন.")
    print("Accuracy/metrics text বা screenshot model artifact-এর বিকল্প নয়.\n")
    sys.exit(1)

print("[OK] Required trained model files are present.")
print("You can now run: streamlit run app.py")
