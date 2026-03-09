"""
train_model.py - DNN (MLP) for Inflammatory Myopathy Detection
Run once before starting app.py
"""
import numpy as np, pandas as pd, os, json, warnings, joblib
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; import seaborn as sns
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score)
np.random.seed(42)
os.makedirs("model", exist_ok=True); os.makedirs("static/plots", exist_ok=True); os.makedirs("data", exist_ok=True)

def gen_data(n=2500):
    rows=[]
    for _ in range(n):
        c=np.random.choice([0,1,2],p=[.40,.35,.25])
        if c==0:
            d=dict(ck_level=max(np.random.normal(100,30),10),aldolase=max(np.random.normal(5.5,1),1),
                   lactic_acid=max(np.random.normal(1.2,.3),.1),esr=max(np.random.normal(12,5),1),
                   crp=max(np.random.normal(.3,.1),.01),emg_amplitude=max(np.random.normal(2,.4),.05),
                   emg_duration=max(np.random.normal(10,1.5),1),emg_frequency=max(np.random.normal(50,8),5),
                   mri_oedema=float(np.clip(np.random.normal(.05,.03),0,1)),mri_fat_frac=float(np.clip(np.random.normal(.08,.03),0,1)),
                   muscle_strength=float(np.clip(np.random.normal(5,.3),0,5)),anti_jo1=float(np.clip(np.random.normal(.1,.05),0,1)),
                   troponin=max(np.random.normal(.01,.005),.001),ldh=max(np.random.normal(180,30),50),
                   age=float(np.clip(np.random.normal(45,15),18,90)),bmi=float(np.clip(np.random.normal(24,3),16,45)))
        elif c==1:
            d=dict(ck_level=max(np.random.normal(400,120),10),aldolase=max(np.random.normal(12,3),1),
                   lactic_acid=max(np.random.normal(2,.5),.1),esr=max(np.random.normal(35,10),1),
                   crp=max(np.random.normal(1.5,.5),.01),emg_amplitude=max(np.random.normal(.9,.3),.05),
                   emg_duration=max(np.random.normal(6.5,1.5),1),emg_frequency=max(np.random.normal(70,12),5),
                   mri_oedema=float(np.clip(np.random.normal(.35,.1),0,1)),mri_fat_frac=float(np.clip(np.random.normal(.18,.06),0,1)),
                   muscle_strength=float(np.clip(np.random.normal(3.5,.5),0,5)),anti_jo1=float(np.clip(np.random.normal(.55,.2),0,1)),
                   troponin=max(np.random.normal(.06,.02),.001),ldh=max(np.random.normal(350,80),50),
                   age=float(np.clip(np.random.normal(52,12),18,90)),bmi=float(np.clip(np.random.normal(26,4),16,45)))
        else:
            d=dict(ck_level=max(np.random.normal(1200,300),10),aldolase=max(np.random.normal(25,6),1),
                   lactic_acid=max(np.random.normal(3.5,.8),.1),esr=max(np.random.normal(65,15),1),
                   crp=max(np.random.normal(4.5,1),.01),emg_amplitude=max(np.random.normal(.4,.15),.05),
                   emg_duration=max(np.random.normal(4,1),1),emg_frequency=max(np.random.normal(90,15),5),
                   mri_oedema=float(np.clip(np.random.normal(.7,.12),0,1)),mri_fat_frac=float(np.clip(np.random.normal(.45,.1),0,1)),
                   muscle_strength=float(np.clip(np.random.normal(2,.5),0,5)),anti_jo1=float(np.clip(np.random.normal(.85,.15),0,1)),
                   troponin=max(np.random.normal(.18,.05),.001),ldh=max(np.random.normal(620,120),50),
                   age=float(np.clip(np.random.normal(58,10),18,90)),bmi=float(np.clip(np.random.normal(28,5),16,45)))
        d["label"]=c; rows.append(d)
    df=pd.DataFrame(rows); df.to_csv("data/myopathy_dataset.csv",index=False)
    print(f"Dataset: {len(df)} samples | {df['label'].value_counts().to_dict()}"); return df

def train_and_save():
    print("\nTraining Inflammatory Myopathy DNN...\n")
    df=gen_data(); FEAT=[c for c in df.columns if c!="label"]
    X=df[FEAT].values; y=df["label"].values
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    sc=StandardScaler(); Xtr=sc.fit_transform(Xtr); Xte=sc.transform(Xte)
    mdl=MLPClassifier(hidden_layer_sizes=(256,128,64,32),activation="relu",solver="adam",
                      alpha=.001,batch_size=32,learning_rate_init=.001,max_iter=300,
                      early_stopping=True,validation_fraction=.15,n_iter_no_change=20,random_state=42)
    print("Fitting..."); mdl.fit(Xtr,ytr); print("Done.")
    yp=mdl.predict(Xte); yprob=mdl.predict_proba(Xte)
    acc=accuracy_score(yte,yp); ytb=label_binarize(yte,classes=[0,1,2])
    auc=roc_auc_score(ytb,yprob,multi_class="ovr")
    print(f"\nAccuracy: {acc*100:.2f}%  |  AUC: {auc:.4f}")
    print(classification_report(yte,yp,target_names=["Normal","Early-Stage","Advanced"]))
    joblib.dump(mdl,"model/myopathy_dnn.pkl"); joblib.dump(sc,"model/scaler.pkl"); joblib.dump(FEAT,"model/features.pkl")
    json.dump({"accuracy":round(acc*100,2),"auc_roc":round(auc,4),"n_train":int(len(Xtr)),"n_test":int(len(Xte)),"n_iters":int(mdl.n_iter_)},open("model/metrics.json","w"))

    DARK="#0D1B40"
    plt.rcParams.update({"figure.facecolor":DARK,"axes.facecolor":DARK,"text.color":"white",
                         "axes.labelcolor":"white","xtick.color":"white","ytick.color":"white","axes.edgecolor":"#1A3A6B"})

    # Training curve
    fig,ax=plt.subplots(figsize=(9,4))
    ax.plot(mdl.loss_curve_,color="#14B8A6",lw=2,label="Train Loss")
    if mdl.validation_scores_ is not None:
        ax2=ax.twinx(); ax2.set_facecolor(DARK); ax2.spines[:].set_color("#1A3A6B")
        ax2.plot(mdl.validation_scores_,color="#F59E0B",lw=2,linestyle="--",label="Val Accuracy")
        ax2.set_ylabel("Validation Accuracy",color="#F59E0B"); ax2.tick_params(colors="#F59E0B")
        ax2.legend(loc="lower left",facecolor="#1A3A6B",labelcolor="white")
    ax.set_title("Training Loss Curve",fontsize=14); ax.set_xlabel("Iteration"); ax.set_ylabel("Loss")
    ax.legend(loc="upper right",facecolor="#1A3A6B",labelcolor="white"); plt.tight_layout()
    plt.savefig("static/plots/training_curves.png",dpi=120,bbox_inches="tight",facecolor=DARK); plt.close()

    # Confusion matrix
    cm=confusion_matrix(yte,yp); fig,ax=plt.subplots(figsize=(6,5))
    sns.heatmap(cm,annot=True,fmt="d",cmap="YlGnBu",xticklabels=["Normal","Early","Advanced"],
                yticklabels=["Normal","Early","Advanced"],ax=ax,linewidths=.5,linecolor=DARK,annot_kws={"size":14})
    ax.set_title("Confusion Matrix",fontsize=14,pad=12); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout(); plt.savefig("static/plots/confusion_matrix.png",dpi=120,bbox_inches="tight",facecolor=DARK); plt.close()

    # ROC
    CLASSES=["Normal","Early-Stage","Advanced"]; COLS=["#14B8A6","#F59E0B","#E11D48"]
    fig,ax=plt.subplots(figsize=(6,5))
    for i,(cn,col) in enumerate(zip(CLASSES,COLS)):
        fpr,tpr,_=roc_curve(ytb[:,i],yprob[:,i]); ai=roc_auc_score(ytb[:,i],yprob[:,i])
        ax.plot(fpr,tpr,color=col,lw=2,label=f"{cn} (AUC={ai:.2f})")
    ax.plot([0,1],[0,1],"--",color="gray",lw=1); ax.set_title("ROC Curves",fontsize=14)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(facecolor="#1A3A6B",labelcolor="white")
    plt.tight_layout(); plt.savefig("static/plots/roc_curves.png",dpi=120,bbox_inches="tight",facecolor=DARK); plt.close()

    plt.rcdefaults(); print("\nAll artifacts saved. Run: python app.py\n")

if __name__=="__main__": train_and_save()
