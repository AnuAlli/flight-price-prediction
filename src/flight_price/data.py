from pathlib import Path
import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith('Unnamed:')], errors='ignore')

def remove_price_outliers(df, multiplier=1.5):
    q1, q3 = df.price.quantile([.25, .75]); lo=q1-multiplier*(q3-q1); hi=q3+multiplier*(q3-q1)
    return df.loc[df.price.between(lo, hi)].copy(), {'lower':float(lo),'upper':float(hi),'removed':int((~df.price.between(lo,hi)).sum())}
