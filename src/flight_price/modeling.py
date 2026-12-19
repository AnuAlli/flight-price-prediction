import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET='price'
def rank_standardized_features(model, training_x, k=5):
    std=training_x.std(axis=0,ddof=1)
    beta=model.params.drop('const',errors='ignore').reindex(training_x.columns)
    magnitude=(beta*std).abs().replace([np.inf,-np.inf],np.nan).dropna()
    magnitude=magnitude[std.reindex(magnitude.index)>0]
    return magnitude.sort_values(ascending=False,kind='stable').head(k)
def design(df):
    x=df.drop(columns=[TARGET,'flight'],errors='ignore')
    return pd.get_dummies(x,drop_first=True,dtype=float)
def fit_analysis(df):
    X=design(df); y=df[TARGET].astype(float)
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42)
    m1=sm.OLS(c,sm.add_constant(a,has_constant='add')).fit()
    magnitudes=rank_standardized_features(m1,a); top=list(magnitudes.index)
    m2=sm.OLS(c,sm.add_constant(a[top],has_constant='add')).fit()
    rows=[]
    for name, cols, model in [('statsmodels_m1',list(a.columns),m1),('statsmodels_m2',top,m2)]:
        pred=model.predict(sm.add_constant(b[cols],has_constant='add')); rows.append(metrics(name,d,pred,None,model.rsquared_adj))
    sk=LinearRegression().fit(a[top],c); rows.append(metrics('sklearn_linear_top5',d,sk.predict(b[top]),r2_score(d,sk.predict(b[top]))))
    nums=['duration','days_left'];
    for degree in (2,3):
        poly=PolynomialFeatures(degree,include_bias=False); pa=poly.fit_transform(a[nums]); pb=poly.transform(b[nums]); lm=LinearRegression().fit(pa,c); rows.append(metrics(f'polynomial_degree_{degree}',d,lm.predict(pb),r2_score(d,lm.predict(pb))))
    return m1,m2,top,pd.DataFrame(rows),X.columns,magnitudes
def metrics(name,y,pred,r2=None,adj=None):
    return {'model':name,'MAE':mean_absolute_error(y,pred),'RMSE':mean_squared_error(y,pred)**.5,'R2':r2_score(y,pred) if r2 is None else r2,'Adjusted_R2':adj}
