"""app.py – Flask app for Inflammatory Myopathy Detection"""
import os, json, traceback
import numpy as np, joblib
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
MODEL=SCALER=FEATURES=None; METRICS={}

def load_artifacts():
    global MODEL,SCALER,FEATURES,METRICS
    try:
        MODEL   =joblib.load("model/myopathy_dnn.pkl")
        SCALER  =joblib.load("model/scaler.pkl")
        FEATURES=joblib.load("model/features.pkl")
        with open("model/metrics.json") as f: METRICS=json.load(f)
        print("Model loaded OK.")
    except Exception as e:
        print(f"Could not load model: {e}\nRun: python train_model.py")

load_artifacts()

LABELS    =["Normal","Early-Stage Myopathy","Advanced Myopathy"]
RISK_COLOR=["#10B981","#F59E0B","#E11D48"]
RISK_ICON =["✅","⚠️","🔴"]
RISK_MSG  =[
    "No significant signs of inflammatory myopathy detected.",
    "Early indicators present. Prompt clinical evaluation recommended.",
    "Advanced myopathy markers detected. Immediate specialist referral advised.",
]
NORMAL_RANGES={
    "ck_level":(24,204,"U/L"),"aldolase":(1.0,7.5,"U/L"),"lactic_acid":(0.5,2.2,"mmol/L"),
    "esr":(0,20,"mm/hr"),"crp":(0,1.0,"mg/dL"),"emg_amplitude":(0.5,4.0,"mV"),
    "emg_duration":(5,15,"ms"),"emg_frequency":(20,80,"Hz"),"mri_oedema":(0,0.15,"ratio"),
    "mri_fat_frac":(0,0.12,"ratio"),"muscle_strength":(4,5,"/5 MRC"),"anti_jo1":(0,0.3,"index"),
    "troponin":(0,0.04,"ng/mL"),"ldh":(140,280,"U/L"),"age":(18,90,"years"),"bmi":(18.5,29.9,"kg/m²"),
}

@app.route("/")
def index(): return render_template("index.html",metrics=METRICS)

@app.route("/predict",methods=["GET","POST"])
def predict():
    if request.method=="GET":
        return render_template("predict.html",features=FEATURES,normal_ranges=NORMAL_RANGES)
    try:
        data=request.get_json(force=True)
        vals=[float(data.get(f,0)) for f in FEATURES]
        arr=np.array(vals).reshape(1,-1)
        arr_s=SCALER.transform(arr)
        probs=MODEL.predict_proba(arr_s)[0]
        cls=int(probs.argmax())
        flags=[]
        for feat,val in zip(FEATURES,vals):
            lo,hi,unit=NORMAL_RANGES[feat]
            if val<lo: flags.append({"name":feat.replace("_"," ").title(),"val":round(val,3),"unit":unit,"status":"low"})
            elif val>hi: flags.append({"name":feat.replace("_"," ").title(),"val":round(val,3),"unit":unit,"status":"high"})
        return jsonify({"label":LABELS[cls],"confidence":round(float(probs[cls])*100,1),
                        "color":RISK_COLOR[cls],"icon":RISK_ICON[cls],"message":RISK_MSG[cls],
                        "all_probs":{LABELS[i]:round(float(p)*100,1) for i,p in enumerate(probs)},
                        "flags":flags,"class_idx":cls})
    except Exception: return jsonify({"error":traceback.format_exc()}),500

@app.route("/dashboard")
def dashboard(): return render_template("dashboard.html",metrics=METRICS)

@app.route("/api/metrics")
def api_metrics(): return jsonify(METRICS)

if __name__=="__main__": app.run(debug=True,host="0.0.0.0",port=5000)
