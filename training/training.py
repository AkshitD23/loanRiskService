import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.impute import SimpleImputer
from service.app.transformers import *

# ----------- LOAD DATA FUNCTION -----------       
def load_data(data_path):
    df = pd.read_csv(data_path,low_memory = False)
    df = df[df['loan_status'].isin(["Fully Paid","Charged Off"])]
    feature_cols = ['home_ownership','loan_amnt','emp_length','annual_inc','verification_status','purpose','addr_state','delinq_2yrs','dti','fico_range_low','fico_range_high','inq_last_6mths','mths_since_last_delinq','mths_since_last_record','open_acc','revol_bal','revol_util','total_acc','application_type','tot_coll_amt','tot_cur_bal','acc_now_delinq','bc_util','chargeoff_within_12_mths','delinq_amnt','num_accts_ever_120_pd','num_actv_bc_tl','num_actv_rev_tl','num_bc_sats','num_bc_tl','num_il_tl','num_op_rev_tl','num_rev_accts','num_rev_tl_bal_gt_0','num_sats','num_tl_120dpd_2m','num_tl_30dpd','num_tl_90g_dpd_24m','num_tl_op_past_12m','pct_tl_nvr_dlq','percent_bc_gt_75','pub_rec_bankruptcies','tax_liens','tot_hi_cred_lim','total_bal_ex_mort','total_bc_limit','total_il_high_credit_limit','issue_d','loan_status']
    df = df[feature_cols].copy()
    df['default'] = (df['loan_status']=='Charged Off').astype(int)
    df['issue_d'] = pd.to_datetime(df['issue_d'])
    df = df.sort_values('issue_d').reset_index(drop=True)
    return df


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(BASE_DIR,"data/lending_accepted.csv")
    OUTPUT_PATH = os.path.join(BASE_DIR,"../service/model")

    TRAINING_DISTRUBUTION_PATH = os.path.join(BASE_DIR,"..","service","logs","training_distribution.json") 
    TRAINING_VALUES_PATH = os.path.join(BASE_DIR,'..','service','logs','training_values.json')

    

    os.makedirs(OUTPUT_PATH,exist_ok=True)
    print(f"------------------- LOADING DATA -----------------")
    df = load_data(DATA_PATH)
    print(f"------------------- DATA LOADED -----------------")

    # ----------- SPLITING DATA -----------
    n = len(df)
    train_end = int(0.6 * n)
    calib_end = int(0.8 * n)

    train_df = df.iloc[:train_end]
    calib_df = df.iloc[train_end:calib_end]
    test_df = df.iloc[calib_end:]

    x_train = train_df.drop(columns=['loan_status','issue_d','default'])
    y_train = train_df['default']

    x_calib = calib_df.drop(columns=['loan_status','issue_d','default'])
    y_calib = calib_df['default']

    x_test = test_df.drop(columns=['loan_status','issue_d','default'])
    y_test = test_df['default']


     # ----------- DIVINDING FEATURES -----------
    log_features = ['annual_inc', 'revol_bal', 'tot_coll_amt', 'tot_cur_bal','total_bc_limit','total_bal_ex_mort','total_bal_ex_mort','dti','acc_now_delinq','chargeoff_within_12_mths','delinq_amnt','num_tl_120dpd_2m','num_tl_30dpd','num_tl_90g_dpd_24m','tax_liens','tot_hi_cred_lim','total_il_high_credit_limit']
    cat_features = ['home_ownership','verification_status','purpose','addr_state','application_type']
    num_features = [col for col in x_train.columns 
                      if col not in log_features + cat_features + ["emp_length",
                                                    "fico_range_low",
                                                    "fico_range_high"]]
    
    # ----------- PIPELINES -----------
    cat_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy='most_frequent')),
        ("oneHot",OneHotEncoder(handle_unknown = 'ignore'))
    ])
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy ='median')),
        ("scaler",StandardScaler())
    ])
    log_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy = 'median')),
        ("log1p",FunctionTransformer(safe_log)),
        ("scaler",StandardScaler())
    ])


    # ----------- PREPROCESSOR -----------

    preprocess = ColumnTransformer([
        ("log",log_pipeline,log_features),
        ('num',num_pipeline,num_features),
        ('cat',cat_pipeline,cat_features),
        ('fico',Pipeline([
            ("transform",FicoTransformer()),
            ("scaler",StandardScaler())
        ]),['fico_range_low', 'fico_range_high']),
        ('emp',Pipeline([
            ("transform",EmpLengthTransformer()),
            ("scaler",StandardScaler())
        ]),['emp_length'])
    ])

    #  ----------- DEBUGGING STARTS -----------
    
    '''
    print(f""------------------- DEBUGGING STARTED "-------------------")
    Xt = preprocess.fit_transform(x_train)
    # convert to dense if sparse
    if not isinstance(Xt, np.ndarray):
        Xt = Xt.toarray()
    Xt_df = pd.DataFrame(Xt)
    max_vals = Xt_df.max()
    problem_cols = max_vals[max_vals>50]
    print(problem_cols.sort_values(ascending=False).head(10))
    
    print("Shape after preprocessing:", Xt.shape)
    print(f"NAN Count :- {np.isnan(Xt).sum()}")
    print(np.max(Xt), np.min(Xt))

    Xt_num = num_pipeline.fit_transform(x_train[num_features])
    print(f"Num Max: {np.max(Xt_num)}")

    xt_log = log_pipeline.fit_transform(x_train[log_features])
    print(f"Log Max: {np.max(xt_log)}")

    xt_emp = Pipeline([
        ('transform',EmpLengthTransformer()),
        ('scaler',StandardScaler())
    ]).fit_transform(x_train)
    print(f"Emp Max: {np.max(xt_emp)}")
    
    xt_fico = Pipeline([
        ('transform',FicoTransformer()),
        ('scaler',StandardScaler())
    ]).fit_transform(x_train)
    print(f"Fico Max: {np.max(xt_fico)}")

    for col in num_features:
        arr = num_pipeline.fit_transform(pd.DataFrame(x_train[col]))
        if np.max(arr) > 50:
            print(f"{col} : {np.max(arr)}")
    print(f"------------------- DEBUGGING END -------------------")
    return'''
    # ----------- DEBUGGING ENDS -----------
    
    # ----------- MAIN PIPELINE -----------
    print(f"------------------- BEFORE .FIT-----------------")
    pipe = Pipeline([
        ('preprocess',preprocess),
        ('model', LogisticRegression(
            max_iter = 1000,
            class_weight = 'balanced',
            random_state = 42
            
        ))
    ])
    # ----------- TRAINING MODEL -----------
    pipe.fit(x_train,y_train)
    print(f"------------------- AFTER .FIT -----------------")
    
    # ----------- CALIBRATING MODEL -----------
    calibrated_model = CalibratedClassifierCV(
        estimator = pipe,
        method = 'sigmoid',
        cv = 'prefit'
    )
    calibrated_model.fit(x_calib,y_calib)

    # ----------- THRESHOLD SELECTION -----------
    probs = calibrated_model.predict_proba(x_calib)[:,1]
    precision, recall, thresholds = precision_recall_curve(y_calib,probs)

    cost_fp = 1
    cost_fn = 3
    valid_threshold = []
    expected_loss = []

    print(f"------------------ CALCULATING BEST THRESHOLD -----------------")
    for t in thresholds:
        pred = (probs >= t).astype(int)
        if(pred.mean() > 0.5):
            continue
        valid_threshold.append(t)

        fp = ((pred == 1) & (y_calib == 0)).sum()
        fn = ((pred == 0) & (y_calib == 1)).sum()

        loss = (fp*cost_fp) + (fn*cost_fn)
        expected_loss.append(loss)
        
    best_threshold = valid_threshold[np.argmin(expected_loss)]
    print(f"BEST THRESHOLD :- {best_threshold}")


     # ----------- SAVING TRAINING DISTRIBUTION AND TRAINING VALUES -----------
    training_distribution = {}
    for col in num_features+log_features:
        training_distribution[col] = {
            "min":float(x_train[col].min()),
            "max":float(x_train[col].max()),
            "mean":float(x_train[col].mean()),
            "std":float(x_train[col].std())
        }

    with open(TRAINING_DISTRUBUTION_PATH,'w') as f:
        json.dump(training_distribution,f,indent = 2) #indent here means indentation
    x_train.to_json(TRAINING_VALUES_PATH,orient='records')

   
    # ----------- SAVING THRESHOLD -----------
    with open(os.path.join(BASE_DIR,'../service/model/threshold.txt'),"w") as f:
        f.write(str(best_threshold))

     # ----------- SAVING MODEL -----------
    model_output = os.path.join(OUTPUT_PATH,'model.joblib')
    joblib.dump(calibrated_model,model_output)

    print(f"Model saved at: {model_output}")

   
if __name__ == "__main__":
    main()
    