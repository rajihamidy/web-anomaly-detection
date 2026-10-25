"""Train on CIC-IDS-2017 only; select threshold on validation data.
Run from project root: python realtime/feature_engineering.py
"""
import json, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
warnings.filterwarnings("ignore")
R=Path(__file__).resolve().parent.parent
P=R/"datasets"/"prepared"; M=R/"models"
XF=P/"CIC_IDS_2017_features.csv"; YF=P/"CIC_IDS_2017_labels.csv"
MODEL=M/"web_attack_detection_pipeline.joblib"; META=M/"model_features.json"
TH=M/"detection_threshold.json"; MET=M/"model_metrics.json"; SPL=M/"experiment_split_indices.npz"
SEED=42; MAX_ROWS=1_000_000

def scores(y,p,t):
    pred=(p>=t).astype(int); cm=confusion_matrix(y,pred,labels=[0,1])
    return {"threshold":float(t),"accuracy":float(accuracy_score(y,pred)),
      "precision":float(precision_score(y,pred,zero_division=0)),
      "recall":float(recall_score(y,pred,zero_division=0)),
      "f1_score":float(f1_score(y,pred,zero_division=0)),
      "roc_auc":float(roc_auc_score(y,p)),"confusion_matrix":cm.tolist()}

def main():
    M.mkdir(exist_ok=True)
    X=pd.read_csv(XF); y=pd.to_numeric(pd.read_csv(YF)["Binary_Label"],errors="coerce")
    if len(X)!=len(y): raise ValueError(f"Feature/label rows differ: {len(X)} vs {len(y)}")
    X.columns=X.columns.astype(str).str.strip()
    X.rename(columns={"Bwd Avg BulkRate":"Bwd Avg Bulk Rate"},inplace=True)
    if X.columns.duplicated().any(): raise ValueError("Duplicate feature names after column normalization.")
    valid=y.isin([0,1]); X=X.loc[valid].reset_index(drop=True); y=y.loc[valid].astype(int).reset_index(drop=True)
    for c in X: X[c]=pd.to_numeric(X[c],errors="coerce")
    X.replace([np.inf,-np.inf],np.nan,inplace=True)
    if y.nunique()!=2: raise ValueError("Both labels 0 and 1 must be present.")
    ids=np.arange(len(y),dtype=np.int64)
    if len(ids)>MAX_ROWS: ids,_=train_test_split(ids,train_size=MAX_ROWS,stratify=y,random_state=SEED); ids=np.sort(ids)
    tr,tmp=train_test_split(ids,test_size=.4,stratify=y.iloc[ids],random_state=SEED)
    va,te=train_test_split(tmp,test_size=.5,stratify=y.iloc[tmp],random_state=SEED)
    pipe=Pipeline([("preprocessing",Pipeline([("imputer",SimpleImputer(strategy="median")),("variance_filter",VarianceThreshold()),("scaler",StandardScaler())])),("classifier",RandomForestClassifier(n_estimators=200,criterion="gini",class_weight="balanced",random_state=SEED,n_jobs=-1))])
    print(f"Training on CIC-IDS-2017 only: train={len(tr):,}, validation={len(va):,}, test={len(te):,}")
    pipe.fit(X.iloc[tr],y.iloc[tr]); cls=list(pipe.named_steps["classifier"].classes_); ai=cls.index(1)
    pv=pipe.predict_proba(X.iloc[va])[:,ai]; tab=[]
    for t in np.round(np.arange(.01,1,.01),2):
        z=scores(y.iloc[va],pv,t); tab.append(z)
    best=max(tab,key=lambda z:(z["f1_score"],z["threshold"])); threshold=best["threshold"]
    joblib.dump(pipe,MODEL)
    vf=pipe.named_steps["preprocessing"].named_steps["variance_filter"]
    retained=[n for n,k in zip(X.columns,vf.get_support()) if k]; removed=[n for n,k in zip(X.columns,vf.get_support()) if not k]
    with open(META,"w",encoding="utf-8") as f: json.dump({"project_title":"ANOMALY DETECTION IN WEB APPLICATION TRAFFIC FOR REAL-TIME CYBERATTACK DETECTION","input_feature_count":len(X.columns),"input_features":list(X.columns),"retained_feature_count":len(retained),"retained_features":retained,"removed_feature_count":len(removed),"removed_features":removed,"classes":[int(c) for c in cls],"class_names":{"0":"NORMAL/BENIGN","1":"ATTACK"},"model":{"type":"RandomForestClassifier","n_estimators":200,"criterion":"gini","class_weight":"balanced","random_state":SEED},"preprocessing":["median_imputation","zero_variance_filter","standard_scaling"],"training_dataset":"CIC-IDS-2017 only","split":{"train":.6,"validation":.2,"test":.2},"split_random_state":SEED},f,indent=2)
    with open(TH,"w",encoding="utf-8") as f: json.dump({"threshold":threshold,"selection_metric":"F1","dataset_used_for_selection":"CIC-IDS-2017 validation partition","precision":best["precision"],"recall":best["recall"],"f1_score":best["f1_score"],"accuracy":best["accuracy"]},f,indent=2)
    np.savez_compressed(SPL,train_indices=tr,validation_indices=va,test_indices=te,original_row_count=np.array([len(y)]))
    pt=pipe.predict_proba(X.iloc[te])[:,ai]; result=scores(y.iloc[te],pt,threshold)
    with open(MET,"w",encoding="utf-8") as f: json.dump({"dataset":"CIC-IDS-2017","evaluation_type":"Held-out test partition","rows_evaluated":len(te),"threshold_source":"CIC-IDS-2017 validation partition","validation_threshold_metrics":best,"test_metrics":result,"split_sizes":{"train":len(tr),"validation":len(va),"test":len(te)},"note":"CIC-IDS-2018 was not used for training or threshold selection."},f,indent=2)
    print(f"Training complete. Threshold={threshold:.2f}; test F1={result['f1_score']:.4f}; test ROC-AUC={result['roc_auc']:.4f}")
    print(f"Saved model, metadata, threshold, split indices and metrics under {M}")
if __name__=="__main__": main()
