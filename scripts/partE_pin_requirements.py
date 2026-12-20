"""Write requirements.txt with exact versions of every third-party package this project imports (from the ACTIVE environment).
Run:  python scripts/partE_pin_requirements.py     then re-run the whole project once in a fresh environment to confirm.
"""
from importlib import metadata

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap", "torch", "joblib", "fastapi",
            "uvicorn", "pydantic", "httpx", "chromadb", "sentence-transformers", "transformers"]
lines = ["--extra-index-url https://download.pytorch.org/whl/cpu"]
missing = []
for name in PACKAGES:
    try:
        lines.append(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        missing.append(name)
open("requirements.txt", "w").write("\n".join(lines) + "\n")
print("wrote requirements.txt with", len(lines) - 1, "pinned packages")
if missing:
    print("NOT INSTALLED in this environment (install them, then re-run):", ", ".join(missing))
