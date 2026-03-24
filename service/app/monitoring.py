import os
import numpy as np
import pandas as pd
import json


features = ['annual_inc', 'revol_bal', 'tot_coll_amt', 'tot_cur_bal','total_bc_limit','total_bal_ex_mort','total_bal_ex_mort','dti','acc_now_delinq','chargeoff_within_12_mths','delinq_amnt', 'num_tl_120dpd_2m','num_tl_30dpd','num_tl_90g_dpd_24m','tax_liens','tot_hi_cred_lim','total_il_high_credit_limit','loan_amnt','delinq_2yrs', 'inq_last_6mths', 'mths_since_last_delinq', 'mths_since_last_record', 'open_acc', 'revol_util', 'total_acc', 'bc_util', 'num_accts_ever_120_pd', 'num_actv_bc_tl', 'num_actv_rev_tl', 'num_bc_sats', 'num_bc_tl', 'num_il_tl', 'num_op_rev_tl', 'num_rev_accts', 'num_rev_tl_bal_gt_0', 'num_sats', 'num_tl_op_past_12m', 'pct_tl_nvr_dlq', 'percent_bc_gt_75', 'pub_rec_bankruptcies']

# -------- CALCULATE PSI FUNCTION --------

def calculate_psi(expected,actual,bins = 10):
    breakpoints = np.linspace(0,100,bins+1)
    expected_perc = np.percentile(expected,breakpoints)


    expected_count, expected_bin = np.histogram(expected,bins = expected_perc)
    expected_count = expected_count/len(expected)

    actual_count, actual_bin = np.histogram(actual,bins = expected_perc)
    actual_count = actual_count / len(actual)

    psi = np.sum((actual_count - expected_count) * np.log((actual_count+1e-6) / (expected_count+1e-6)))
    return float(psi)


# -------- MAIN FUNCTION CALL --------
def compute_metric():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PREDICTION_PATH = os.path.join(BASE_DIR,'..','logs','predictions.jsonl')
    TRAINING_VALUE_PATH = os.path.join(BASE_DIR,'..','logs','training_values.json')

    print(f"BASE DIR: {BASE_DIR}")
    print(f"PREDICTION PATH: {PREDICTION_PATH}")
    print(f"TRAINING VALUE PATH: {TRAINING_VALUE_PATH}")
    records = []

    try:
        with open(PREDICTION_PATH,'r') as f:
            for line in f:
                records.append(json.loads(line))
        predictions = pd.DataFrame(records)
        inputData = pd.json_normalize(predictions['inputData'])
    except Exception as e:
        print(f"EXception Prediction: {str(e)}")
        inputData = pd.DataFrame()


    try:
        with open(TRAINING_VALUE_PATH,'r') as f:
            training_values = pd.DataFrame(json.load(f))
    except Exception as e:
        print(f"EXception Training: {str(e)}")
        training_values = pd.DataFrame()

    print(f"training_values.empty : {training_values.empty}")
    psi_score = {}
    if not training_values.empty:
        
        for col in features:
        
            # ------ HANDLING NAN SO THAT PSI FUNCTION DOESN'T BREAK ------ 
            expected = pd.Series(training_values[col])
            actual   = pd.Series(inputData[col])
        
            expected = expected.replace([np.inf, -np.inf], np.nan)
            actual   = actual.replace([np.inf, -np.inf], np.nan)
        
            expected = expected.fillna(-999999)
            actual   = actual.fillna(-999999)
            psi_score[col] = calculate_psi(
                expected = expected,
                actual = actual
            )
    return psi_score