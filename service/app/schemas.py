from pydantic import BaseModel
from typing import Optional

class loanRisk(BaseModel):
    home_ownership:str
    loan_amnt:float
    emp_length:str
    annual_inc:float
    verification_status:str
    purpose:str
    addr_state:str
    delinq_2yrs:float
    dti:float
    fico_range_low:float
    fico_range_high:float
    inq_last_6mths:float
    mths_since_last_delinq: Optional[float] = None
    mths_since_last_record:Optional[float] = None
    open_acc:float
    revol_bal:float
    revol_util:float
    total_acc:float
    application_type:str
    tot_coll_amt:Optional[float] = None
    tot_cur_bal:Optional[float] = None
    acc_now_delinq:float
    bc_util:float
    chargeoff_within_12_mths:float
    delinq_amnt:float
    num_accts_ever_120_pd:float
    num_actv_bc_tl:float
    num_actv_rev_tl:float
    num_bc_sats:float
    num_bc_tl:float
    num_il_tl:float
    num_op_rev_tl:float
    num_rev_accts:float
    num_rev_tl_bal_gt_0:float
    num_sats:float
    num_tl_120dpd_2m:float
    num_tl_30dpd:float
    num_tl_90g_dpd_24m:float
    num_tl_op_past_12m:float
    pct_tl_nvr_dlq:float
    percent_bc_gt_75:float
    pub_rec_bankruptcies:float
    tax_liens:float
    tot_hi_cred_lim:float
    total_bal_ex_mort:float
    total_bc_limit:float
    total_il_high_credit_limit:float