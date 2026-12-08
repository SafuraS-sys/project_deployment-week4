Week 4 — Capstone Deployment: Titanic Survival PredictionEnd-to-end deployment submission for Week 4 using cleaned_titanic.csv ($891$ rows, $11$ columns), serialized pipeline artifacts, and both Flask and FastAPI inference services.Folder Structureweek4/

├── artifacts/

│   │

│   ├── titanic_rf_pipeline.joblib

│   │

│   ├── titanic_rf_pipeline.pkl

│   │

│   └── model_metadata.json

│

├── app_fastapi.py

│

├── app_flask.py

│

├── cleaned_titanic.csv

│

├── week4_capstone_deployment.ipynb

│

├── week4_capstone_summary.png

│

├── week4_metrics_summary.json

│

├── week4_test_predictions.csv

│

├── Week4_Capstone_Deployment_Report_Verified.docx

│

└── README.md

Key Results & ArtifactsDataset & Features: cleaned_titanic.csv ($891$ modeling rows; target distribution {0: 549, 1: 342}), $7$ numeric features (Pclass, Age, SibSp, Parch, Fare, FamilySize, IsAlone), and Sex ({'female': 0, 'male': 1, 'f': 0, 'm': 1}).
Model Performance: Tuned Random Forest ({'rf__max_depth': None, 'rf__min_samples_leaf': 2, 'rf__min_samples_split': 2, 'rf__n_estimators': 100}) achieves $83.85\% \pm 1.90\%$ $5$-fold CV accuracy, $91.15\%$ train accuracy, $81.01\%$ test accuracy, $0.7778$ precision, $0.7101$ recall, $0.7424$ F1-score, $0.8344$ ROC-AUC, and confusion matrix [[96, 14], [20, 49]].
Serialized Artifacts: Saved in artifacts/ as titanic_rf_pipeline.joblib, titanic_rf_pipeline.pkl, and model_metadata.json.
Smoke Test Example: Local inference smoke test returned survived=0 with probability=0.3191.How to Run Locally
1. Notebook & ExportsOpen week4_capstone_deployment.ipynb and run all cells to verify artifacts/, week4_test_predictions.csv, week4_metrics_summary.json, and week4_capstone_summary.png.
2. Flask APIpython app_flask.py
3. FastAPI Serviceuvicorn app_fastapi:app --reload --port 8000
Visit http://127.0.0.1:8000/docs to test the API endpoints interactively.
