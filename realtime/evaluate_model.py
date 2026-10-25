"""Evaluate the exact saved CIC-IDS-2017 test partition."""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,classification_report
R=Path(__file__).resolve().parent.parent; P=R/"datasets"/"prepared"; M=R/"models"
def main():
    X=pd.read_csv(P/"CIC_IDS_2017_features.csv"); y=pd.read_csv(P/"CIC_IDS_2017_labels.csv")["Binary_Label"].astype(int)
    X.columns=X.columns.astype(str).str.strip(); X.rename(columns={"Bwd Avg BulkRate":"Bwd Avg Bulk Rate"},inplace=True)
    meta=json.loads((M/"model_features.json").read_text(encoding="utf-8")); th=json.loads((M/"detection_threshold.json").read_text(encoding="utf-8"))
    model=joblib.load(M/"web_attack_detection_pipeline.joblib")
    with np.load(M/"experiment_split_indices.npz") as z: idx=z["test_indices"]; n=int(z["original_row_count"][0])
    if len(X)!=n or len(y)!=n: raise ValueError("Prepared CSVs changed since training; restore matching data or retrain.")
    feats=meta["input_features"]; missing=[c for c in feats if c not in X]
    if missing: raise ValueError(f"Missing model features: {missing}")
    xt=X.iloc[idx][feats].copy()
    for c in xt: xt[c]=pd.to_numeric(xt[c],errors="coerce")
    xt.replace([np.inf,-np.inf],np.nan,inplace=True); yt=y.iloc[idx]
    cl=list(model.named_steps["classifier"].classes_); p=model.predict_proba(xt)[:,cl.index(1)]; t=float(th["threshold"]); pred=(p>=t).astype(int)
    cm=confusion_matrix(yt,pred,labels=[0,1]); res={"dataset":"CIC-IDS-2017","evaluation_type":"Held-out test partition","rows_evaluated":len(yt),"threshold":t,"threshold_source":th.get("dataset_used_for_selection"),"accuracy":float(accuracy_score(yt,pred)),"precision":float(precision_score(yt,pred,zero_division=0)),"recall":float(recall_score(yt,pred,zero_division=0)),"f1_score":float(f1_score(yt,pred,zero_division=0)),"roc_auc":float(roc_auc_score(yt,p)),"confusion_matrix":cm.tolist()}
    (M/"evaluation_metrics.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
    print("CIC-IDS-2017 held-out test results")
    for k in ("accuracy","precision","recall","f1_score","roc_auc"): print(f"{k}: {res[k]:.4f}")
    print("Threshold:",t,"\nConfusion matrix:\n",cm); print(classification_report(yt,pred,target_names=["NORMAL","ATTACK"],zero_division=0))
if __name__=="__main__": main()
