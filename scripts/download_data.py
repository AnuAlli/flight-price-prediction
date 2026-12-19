from pathlib import Path
from urllib.request import urlretrieve
import gzip
import shutil
import tempfile

BASE='https://daxg39y63pxwu.cloudfront.net/hands-on-labs/2874/flight-price-prediction-using-machine-learning/datasets'

if __name__=='__main__':
    raw=Path(__file__).resolve().parents[1]/'data/raw'
    raw.mkdir(parents=True,exist_ok=True)
    dest=raw/'Flight_Price_Prediction.csv.gz'
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            csv=Path(tmp)/'Flight_Price_Prediction.csv'
            urlretrieve(f'{BASE}/Flight_Price_Prediction.csv',csv)
            with csv.open('rb') as source, dest.open('wb') as target:
                with gzip.GzipFile(fileobj=target,mode='wb') as zipped:
                    shutil.copyfileobj(source,zipped)
    dictionary=raw/'Data+Dictionary.xlsx'
    if not dictionary.exists():
        urlretrieve(f'{BASE}/Data+Dictionary.xlsx',dictionary)
