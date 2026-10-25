"""Independent CIC-IDS-2018 evaluation. Never tunes the threshold here."""
import json, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,classification_report
warnings.filterwarnings("ignore")
R=Path(__file__).resolve().parent.parent; M=R/"models"; DATA=R/"datasets"/"CIC-IDS-2018"/"cic.csv"
MAP={
"Dst Port":"Destination Port","Flow Duration":"Flow Duration","Tot Fwd Pkts":"Total Fwd Packets","Tot Bwd Pkts":"Total Backward Packets",
"TotLen Fwd Pkts":"Total Length of Fwd Packets","TotLen Bwd Pkts":"Total Length of Bwd Packets",
"Fwd Pkt Len Max":"Fwd Packet Length Max","Fwd Pkt Len Min":"Fwd Packet Length Min","Fwd Pkt Len Mean":"Fwd Packet Length Mean","Fwd Pkt Len Std":"Fwd Packet Length Std",
"Bwd Pkt Len Max":"Bwd Packet Length Max","Bwd Pkt Len Min":"Bwd Packet Length Min","Bwd Pkt Len Mean":"Bwd Packet Length Mean","Bwd Pkt Len Std":"Bwd Packet Length Std",
"Flow Byts/s":"Flow Bytes/s","Flow Pkts/s":"Flow Packets/s","Fwd IAT Tot":"Fwd IAT Total","Bwd IAT Tot":"Bwd IAT Total",
"Fwd Header Len":"Fwd Header Length","Bwd Header Len":"Bwd Header Length","Fwd Pkts/s":"Fwd Packets/s","Bwd Pkts/s":"Bwd Packets/s",
"Pkt Len Min":"Min Packet Length","Pkt Len Max":"Max Packet Length","Pkt Len Mean":"Packet Length Mean","Pkt Len Std":"Packet Length Std","Pkt Len Var":"Packet Length Variance",
"FIN Flag Cnt":"FIN Flag Count","SYN Flag Cnt":"SYN Flag Count","RST Flag Cnt":"RST Flag Count","PSH Flag Cnt":"PSH Flag Count","ACK Flag Cnt":"ACK Flag Count","URG Flag Cnt":"URG Flag Count","ECE Flag Cnt":"ECE Flag Count",
"Pkt Size Avg":"Average Packet Size","Fwd Seg Size Avg":"Avg Fwd Segment Size","Bwd Seg Size Avg":"Avg Bwd Segment Size",
"Fwd Byts/b Avg":"Fwd Avg Bytes/Bulk","Fwd Pkts/b Avg":"Fwd Avg Packets/Bulk","Fwd Blk Rate Avg":"Fwd Avg Bulk Rate",
"Bwd Byts/b Avg":"Bwd Avg Bytes/Bulk","Bwd Pkts/b Avg":"Bwd Avg Packets/Bulk","Bwd Blk Rate Avg":"Bwd Avg Bulk Rate",
"Subflow Fwd Pkts":"Subflow Fwd Packets","Subflow Fwd Byts":"Subflow Fwd Bytes","Subflow Bwd Pkts":"Subflow Bwd Packets","Subflow Bwd Byts":"Subflow Bwd Bytes",
"Init Fwd Win Byts":"Init_Win_bytes_forward","Init Bwd Win Byts":"Init_Win_bytes_backward","Fwd Act Data Pkts":"act_data_pkt_fwd","Fwd Seg Size Min":"min_seg_size_forward"
}
def main():
    meta=json.loads((M/"model_features.json").read_text(encoding="utf-8")); td=json.loads((M/"detection_threshold.json").read_text(encoding="utf-8"))
    if "CIC-IDS-2017" not in str(td.get("dataset_used_for_selection","")).upper(): raise ValueError("Threshold is not documented as selected on CIC-IDS-2017 validation. Run corrected training first.")
    model=joblib.load(M/"web_attack_detection_pipeline.joblib"); t=float(td["threshold"])
    df=pd.read_csv(DATA,low_memory=False); df.columns=df.columns.astype(str).str.strip()
    if "Label" not in df: raise ValueError("Label column missing in CIC-IDS-2018 file.")
    y=df["Label"].astype(str).str.strip().str.upper().map(lambda s: 0 if s in {"BENIGN","NORMAL","NORMAL/BENIGN"} else 1)
    df.rename(columns=MAP,inplace=True); df.rename(columns={"Bwd Avg BulkRate":"Bwd Avg Bulk Rate"},inplace=True)
    df.drop(columns=["Flow ID","Src IP","Dst IP","Src Port","Protocol","Timestamp","Label"],errors="ignore",inplace=True)
    feats=meta["input_features"]; missing=[c for c in feats if c not in df]
    if missing: raise ValueError("CIC-IDS-2018 feature mapping missing:\n"+", ".join(missing))
    X=df[feats].copy()
    for c in X: X[c]=pd.to_numeric(X[c],errors="coerce")
    X.replace([np.inf,-np.inf],np.nan,inplace=True)
    cl=list(model.named_steps["classifier"].classes_); p=model.predict_proba(X)[:,cl.index(1)]; pred=(p>=t).astype(int); cm=confusion_matrix(y,pred,labels=[0,1])
    res={"dataset":"CIC-IDS-2018","evaluation_type":"Independent external evaluation","rows_evaluated":len(X),"threshold":t,"threshold_source":td["dataset_used_for_selection"],"threshold_selection_performed_on_external_dataset":False,"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1_score":float(f1_score(y,pred,zero_division=0)),"roc_auc":float(roc_auc_score(y,p)),"confusion_matrix":cm.tolist(),"class_distribution":{"NORMAL":int((y==0).sum()),"ATTACK":int((y==1).sum())},"note":"Frozen threshold selected using CIC-IDS-2017 validation data; CIC-IDS-2018 labels were not used to tune it."}
    (M/"cic2018_evaluation_metrics.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
    print("CIC-IDS-2018 external results; frozen threshold:",t)
    for k in ("accuracy","precision","recall","f1_score","roc_auc"): print(f"{k}: {res[k]:.4f}")
    print("Confusion matrix:\n",cm); print(classification_report(y,pred,target_names=["NORMAL","ATTACK"],zero_division=0))
if __name__=="__main__": main()
