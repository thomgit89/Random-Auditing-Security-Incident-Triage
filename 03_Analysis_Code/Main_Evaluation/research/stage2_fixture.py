"""Completely synthetic Stage 2 engineering fixture, NOT scientific evidence."""
from pathlib import Path
import numpy as np
import pandas as pd

def create_fixture(path):
    rng=np.random.default_rng(423)
    dates=pd.date_range('2024-05-20','2024-06-08')
    rows=[]
    for day in dates:
        n=50 if day<pd.Timestamp('2024-06-03') else 150
        for i in range(n):
            code=int(rng.integers(0,8));cat=['InitialAccess','Execution','Persistence','Collection'][code%4]
            prob=float(.08+.1*(code%4)+.05*(day.day%4))
            y=int(rng.random()<prob)
            rows.append((f'{day.date()}|{i}',str(i%25),(day+pd.Timedelta(minutes=i)).isoformat()+'Z',
                         'TruePositive' if y else 'BenignPositive',0,str(code),str(code+20),cat,'Device','Related',y,day.strftime('%Y-%m-%d')))
    columns=['incident_key','org_key','ts','grade','conflict','DetectorId','AlertTitle','Category','EntityType','EvidenceRole','y','week']
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=columns).to_csv(path,index=False,compression='gzip')
    return path
