import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# ----------- EMPLOYEE LENGTH TRANSFORMER -----------
class EmpLengthTransformer(BaseEstimator,TransformerMixin):
    def fit(self,x,y=None):
        return self
    def transform(self,x):
        x = x.copy()
        mapping = {
            "< 1 year" : 0,
            "1 year" : 1,
            "2 years" : 2,
            "3 years" : 3,
            "4 years" : 4,
            "5 years" : 5,
            "6 years" : 6,
            "7 years" : 7,
            "8 years" : 8,
            "9 years" : 9,
            "10+ years" : 10
        }

        x['emp_length'] = x['emp_length'].map(mapping).fillna(-1)
        return x[['emp_length']]

# ----------- TRANSFORMER TO CALCULATE FICO MEDIAN -----------
class FicoTransformer(BaseEstimator,TransformerMixin):
    def fit(self,x,y=None):
        return self
    def transform(self,x):
        x=x.copy()
        fico = (x['fico_range_low'] + x['fico_range_high'])/2
        return pd.DataFrame({"fico_socre":fico})

# ----------- SAFE LOG FUNCTION -----------
# This is to clip values such that log1P dont get 0 converting it to inf and creating an issue.
def safe_log(x):
    return np.log1p(np.clip(x,a_min=0,a_max=None))

