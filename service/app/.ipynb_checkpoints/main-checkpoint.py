from fastapi import FastAPI, HTTPException
import joblib
import os
import math
import numpy as np
import pandas as pd
import uuid
from datetime import datetime
from service.app.schemas import loanRisk


from service.app.transformers import *
from service.app.monitoring import compute_metric

# ----------- HEALTH METADATA -----------
import time
# ----------- FOR HANDLING JSON -----------
import json
# ----------- LOGGING -----------
import logging
print(f"-------------- START --------------")

START_TIME = time.time()
app = FastAPI()
MODEL_VERSION = "loan_risk_v1"

# ----------- PATHS -----------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(BASE_DIR,'..','model','model.joblib')
)

PREDICTION_PATH = os.getenv(
    'PREDICTION_PATH',
    os.path.join(BASE_DIR,'..','logs','predictions.jsonl'))

THRESHOLD_PATH = os.path.join(BASE_DIR,'..','model','threshold.txt')


# ----------- ADDING BEST THRESHOLD TO FILE -----------
with open(THRESHOLD_PATH,'r') as f:
    threshold = float(f.read())
    
THRESHOLD = float(os.getenv('THRESHOLD',threshold))

print(f"BASE_DIR: {BASE_DIR}")
print(f"MODEL_PATH: {MODEL_PATH}")
print(f"PREDICTION_PATH: {PREDICTION_PATH}")
print(f"Path exists : {os.path.exists(MODEL_PATH)}")
print(f"Path exists : {os.path.exists(PREDICTION_PATH)}")
print(f"THREHSOLD: {THRESHOLD}")

# ----------- LOGGING -----------
logging.basicConfig(
    level = logging.INFO,
    format ="%(message)s"
)
logger = logging.getLogger()


# ----------- LOADING MODEL -----------
try:
    model = joblib.load(MODEL_PATH)
    MODEL_LOADED = True
except Exception:
    model = None
    MODEL_LOADED = False


# -------- CREATING LOGS DIRECTORY --------
os.makedirs(os.path.dirname(PREDICTION_PATH),exist_ok = True)

# -------- LOADING JSONL --------
def load_jsonl(PATH):
    records = []
    with open(PATH,'r') as f:
        for line in f:
            records.append(json.loads(line))
    return pd.DataFrame(records)

# -------- HANDLING NAN WHILE RETURNING JSON --------
# JSON cannot serialize NaN or infinity values. Replace them with None or finite numbers before dumping.
def safe_float(x):
    if isinstance(x,float) and (math.isnan(x) or math.isinf(x)):
        return None
    return float(x)

#----------- FEATURES -----------
features = ['annual_inc', 'revol_bal', 'tot_coll_amt', 'tot_cur_bal','total_bc_limit','total_bal_ex_mort','total_bal_ex_mort','dti','acc_now_delinq','chargeoff_within_12_mths','delinq_amnt', 'num_tl_120dpd_2m','num_tl_30dpd','num_tl_90g_dpd_24m','tax_liens','tot_hi_cred_lim','total_il_high_credit_limit','loan_amnt','delinq_2yrs', 'inq_last_6mths', 'mths_since_last_delinq', 'mths_since_last_record', 'open_acc', 'revol_util', 'total_acc', 'bc_util', 'num_accts_ever_120_pd', 'num_actv_bc_tl', 'num_actv_rev_tl', 'num_bc_sats', 'num_bc_tl', 'num_il_tl', 'num_op_rev_tl', 'num_rev_accts', 'num_rev_tl_bal_gt_0', 'num_sats', 'num_tl_op_past_12m', 'pct_tl_nvr_dlq', 'percent_bc_gt_75', 'pub_rec_bankruptcies']


#----------- MAIN CODE -----------

# -------- HEALTH ENDPOINT --------
@app.get('/health')
def health():
    return{
        "status" : 'OK' if MODEL_LOADED else 'ERROR',
        "model_version" : MODEL_VERSION,
        "model_loaded" : MODEL_LOADED,
        "uptime" : str(int(time.time() - START_TIME)) + "'s"
    }

# -------- METADATA ALSO GIVEN MEAN, MEDIAN, STD OF THE DATA --------
@app.get('/metadata')
def metadata():

    try:
        df = pd.read_json(PREDICTION_PATH,lines=True) # lines=True tells pandas the file is JSON Lines format, not a single JSON object
        mean_score = df['probability'].mean()
        std_score = df['probability'].std()
    except Exception as e:
        raise HTTPException(
            status_code = 503,
            detail = {
                'error' : str(e)
            }
        )
    return{
        "model_version":MODEL_VERSION,
        "model_loaded" : MODEL_LOADED,
        "threshold" :THRESHOLD, 
        "prob_mean" : float(mean_score),
        "prob_std" : float(std_score)
    }

@app.get('/predDistribution')
def calculate_distribution():
    
     # ------ RETURNING DISTRIBUTION OF EVERY FEATURE ------
    try:
        predictions_df = load_jsonl(PREDICTION_PATH)
        inputData = pd.json_normalize(predictions_df['inputData'])
        pred_distribution = {}
        for col in features:
            pred_distribution[col] = {
                'min':safe_float(inputData[col].min()),
                'max':safe_float(inputData[col].max()),
                'mean':safe_float(inputData[col].mean()),
                'std':safe_float(inputData[col].std())
            }
    except Exception as e:
        raise HTTPException(
            status_code = 503,
            detail = {
                 "error" : "Can't read prediction.json file",
            }
        )

    return{
        # ------ BOTH WORKS FINE ------
        #'pre_distribution':pred_distribution
        **{col: pred_distribution[col] for col in features}
    }
    

@app.get("/computeMetric")
def compute_monitoring():
    return compute_metric()

# -------- PREDICT ENDPOINT --------
@app.post("/predict")
def predict(request : loanRisk):
    # ----------- UNIQUE REQUEST ID FOR EVERY CALL -----------
    request_id = str(uuid.uuid4())
    
    if not MODEL_LOADED:
        raise HTTPException(
            status_code = 503,
            detail = {
                "error" : "MODEL NOT LOADED",
                "model_version" : MODEL_VERSION,
                "request_id" : request_id
            }
        ) 
    
    try :
        data = pd.DataFrame([request.dict()])
        prob = model.predict_proba(data)[:,1][0]
        prediction = int(prob >= threshold)

    # ----------- CREATING LOG DATA -----------
        log_data = {
            "event" : "Prediction",
            "timestamp" : datetime.utcnow().isoformat(),
            "request_id":request_id,
            "model_version" : MODEL_VERSION,
            "threshold" : THRESHOLD,
            "inputData" : request.dict(),
            "probability" : prob,
            "prediction":prediction
           
        }
        logger.info(json.dumps(log_data))
    # ----------- ADDING DATA TO PREDICTION FILE -----------
        print(f"----- ENTERING DATA TO PREDICTION.JSONL ------ ")
        try:
            with open(PREDICTION_PATH,'a') as f:
                f.write(json.dumps(log_data)+"\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            print(f"Exception entering logs : {str(e)}")
        
            
        return {
            "probability":prob,
            "prediction":prediction,
            "threshold":THRESHOLD,
            "request_id":request_id
        }

    # ----------- STATUS CODE: 500, HANDLING EXCEPTION -----------
    except Exception as e:
        logger.exception(
            json.dumps({
                'event' : 'prediction_error',
                'request_id' : request_id,
                'error' : str(e)
                
            })
        )
        raise HTTPException(
            status_code = 500,
            detail = {
                "error" : "INTERNAL PREDICTION FAILURE",
                "request_id" : request_id
            }
        )
print(f"-------------- END --------------")
        