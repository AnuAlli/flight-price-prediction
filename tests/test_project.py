import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from flight_price.data import remove_price_outliers
from flight_price.modeling import design, rank_standardized_features
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
def test_outliers():
 d=pd.DataFrame({'price':[1,2,3,4,100]}); clean,info=remove_price_outliers(d); assert info['removed']>=1 and len(clean)<len(d)
def test_design_categoricals_and_flight():
 d=pd.DataFrame({'price':[1,2,3],'airline':['A','B','A'],'flight':['x','y','z'],'days_left':[1,2,3]}); x=design(d); assert 'flight' not in x and len(x.columns)==2

def test_standardized_ranking_not_raw_coefficients():
    training = pd.DataFrame({
        'high_variance': [0., 10, 20, 30, 40, 50, 60, 70],
        'low_variance': [0., 1, 0, 1, 0, 1, 0, 1],
    })
    y = pd.Series(0.5 * training['high_variance'] + 2.0 * training['low_variance'])
    model = sm.OLS(y, sm.add_constant(training, has_constant='add')).fit()
    ranks = rank_standardized_features(model, training, k=2)
    # The low-variance feature has the larger raw coefficient, but the
    # high-variance feature has the larger standardized effect (beta * sd).
    assert abs(model.params['low_variance']) > abs(model.params['high_variance'])
    assert ranks.index[0] == 'high_variance'
    assert ranks.index.tolist() == ['high_variance', 'low_variance']

def test_ols_and_sklearn_match_top_five_design():
 x=pd.DataFrame({'a':[0.,1,2,3,4,5,6,7], 'b':[2.,0,1,3,2,5,4,7], 'c':[1.,1,0,1,0,1,0,1], 'd':[0.,2,0,2,0,2,0,2], 'e':[3.,2,4,1,5,0,6,2]})
 y=2+3*x.a-2*x.b+4*x.c+x.d+.5*x.e
 ols=sm.OLS(y,sm.add_constant(x,has_constant='add')).fit()
 sk=LinearRegression().fit(x,y)
 assert np.allclose(ols.predict(sm.add_constant(x,has_constant='add')),sk.predict(x),atol=1e-8)
 assert np.allclose(ols.params.drop('const').to_numpy(),sk.coef_,atol=1e-8)
