import os
import logging
from pathlib import Path

import pandas as pd 
from dotenv import load_dotenv
from joblib import dump

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    recall_score,
    f1_score
)



def train_model():
    try:
        # load env file content to env vars
        load_dotenv()

        PROJECT_ROOT=Path(os.getenv("PROJECT_ROOT")).resolve()

        DATASET_PATH=PROJECT_ROOT/os.getenv("DATASET_DIR")/os.getenv("DATASET_NAME")
        MODEL_PATH=PROJECT_ROOT/os.getenv("MODEL_DIR")/os.getenv("MODEL_NAME")
        LOG_PATH=PROJECT_ROOT/os.getenv("LOG_DIR")/os.getenv("LOG_NAME")

        TARGET_COL=os.getenv("TARGET_COL")
        TEST_SIZE=float(os.getenv("TEST_SIZE"))
        RANDOM_STATE=int(os.getenv("RANDOM_STATE"))

        MODEL_PATH.parent.mkdir(parents=True,exist_ok=True)
        LOG_PATH.parent.mkdir(parents=True,exist_ok=True)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s| %(levelname)s | %(message)s,",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(LOG_PATH)
            ]
        )

        # Load data
        df=pd.read_csv(DATASET_PATH)
        logging.info(f"Dataset Loaded with shape: {df.shape}")

        # seperate x and y
        x=df.drop(columns={TARGET_COL})
        y=df[TARGET_COL]

        #create a signature for each feature row tom prevent duplicete leakage to test set
        row_signature=pd.util.hash_pandas_object(x,index=False)

        # Group-based split (same logic as notebook)
        gss=GroupShuffleSplit(
            n_splits=1,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE
        )

        train_idx,test_idx=next(gss.split(x,y,groups=row_signature))
        x_train,x_test=x.iloc[train_idx],x.iloc[test_idx]
        y_train,y_test=y.iloc[train_idx],y.iloc[test_idx]

        logging.info(f"Train shape: {x_train.shape}, Test shape : {x_test.shape}")

        # Best params from note book tuning
        best_rf=RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1,
            bootstrap=True,
            ccp_alpha=0.0017,
            max_depth=5,
            max_features="sqrt",
            max_samples=0.6,
            min_samples_leaf=11,
            min_samples_split=30,
            n_estimators=1119
        )

        #keep scaler in pipline to match notebook structure
        pipeline=Pipeline(
            steps=[
                ("scaler",StandardScaler()),
                ("model",best_rf)
            ]
        )

        pipeline.fit(x_train,y_train)
        logging.info("Model training completed")

        #Evaluation 
        y_train_pred=pipeline.predict(x_train)
        y_test_pred=pipeline.predict(x_test)

        # accuracy
        train_acc=accuracy_score(y_train,y_train_pred)
        test_acc=accuracy_score(y_test,y_test_pred)

        train_recall=recall_score(y_train,y_train_pred)
        test_recall=recall_score(y_test,y_test_pred)

        train_f1=f1_score(y_train,y_train_pred)
        test_f1=f1_score(y_train,y_train_pred)

        logging.info(f"Train accuracy: {train_acc:.4f}| Recall: {train_recall:.4f}| f1:{train_f1:.4f}")
        logging.info(f"Train accuracy: {test_acc:.4f}| Recall: {test_recall:.4f}| f1:{test_f1:.4f}")

        logging.info("Train Classification report:\n"+ classification_report(y_train,y_train_pred))
        logging.info("Test Classification report:\n"+ classification_report(y_test,y_test_pred))

        # save trained model
        dump(pipeline,MODEL_PATH)
        logging.info(f"Model saved to: {MODEL_PATH}")
        logging.info("Training scripts completed ")
    except Exception as e:
        print(f"Training failed : {e}")
        logging.exception(f"Training Script Failed: {e}")

if __name__=="__main__":
    train_model()