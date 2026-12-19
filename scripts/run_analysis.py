#!/usr/bin/env python3
import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from flight_price.data import load_data,remove_price_outliers
from flight_price.eda import make_figures
from flight_price.modeling import fit_analysis
ROOT=Path(__file__).resolve().parents[1]
def main():
 d=load_data(ROOT/'data/raw/Flight_Price_Prediction.csv.gz'); clean,rule=remove_price_outliers(d)
 make_figures(clean,ROOT/'reports/figures'); m1,m2,top,table,features,magnitudes=fit_analysis(clean)
 table.to_csv(ROOT/'reports/model_comparison.csv',index=False)
 def cell(v):
  return None if isinstance(v,float) and math.isnan(v) else v
 records=[{k:cell(v) for k,v in row.items()} for row in table.to_dict(orient='records')]
 payload={'rows_raw':len(d),'rows_clean':len(clean),'outliers':rule,'m1':{'r2':m1.rsquared,'adjusted_r2':m1.rsquared_adj},'m2':{'r2':m2.rsquared,'adjusted_r2':m2.rsquared_adj},'top_features':top,'standardized_magnitudes':magnitudes.to_dict(),'models':records}
 (ROOT/'reports/metrics.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
 def fmt(v):
  if isinstance(v,float):
   return '' if math.isnan(v) else f'{v:.6g}'
  return str(v)
 lines=['| '+' | '.join(table.columns)+' |','| '+' | '.join(['---']*len(table.columns))+' |']
 lines += ['| '+' | '.join(fmt(v) for v in row)+' |' for row in table.itertuples(index=False,name=None)]
 (ROOT/'reports/summary.md').write_text('# Flight price analysis\n\n'+f"Removed {rule['removed']:,} rows ({rule['lower']:.0f}–{rule['upper']:.0f} IQR bounds); retained {len(clean):,}.\n\nM1 R² {m1.rsquared:.4f}, adjusted R² {m1.rsquared_adj:.4f}. M2 R² {m2.rsquared:.4f}, adjusted R² {m2.rsquared_adj:.4f}.\n\nTop standardized features: {', '.join(top)}.\n\n"+'\n'.join(lines)+'\n')
if __name__=='__main__': main()
