"""Print the SHA-256 checksum and basic description of the data file.   python src/make_checksum.py data/data.csv"""
import hashlib, sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else 'data/data.csv'
h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
df = pd.read_csv(path, parse_dates=['DATE'])
print('sha256 :', h)
print('rows   :', len(df), '| from', df['DATE'].min().date(), 'to', df['DATE'].max().date())
print('columns:', list(df.columns))
