"""Synthetic records ONLY for software validation; never research evidence."""
from pathlib import Path
import numpy as np
import pandas as pd

def create(path,n=4400,seed=991):
    rng=np.random.default_rng(seed);rows=[]
    for i in range(n):
        if i<800:
            day=pd.Timestamp('2024-05-20',tz='UTC')+pd.Timedelta(days=(i//100))
        elif i<1400:
            day=pd.Timestamp('2024-06-03',tz='UTC')
        else:
            day=pd.Timestamp('2024-06-04',tz='UTC')+pd.Timedelta(days=min(12,(i-1400)*13//max(1,n-1400)))
        time=day+pd.Timedelta(seconds=(i*149)%86400)
        attack=(rng.random() < (0.33 if i<1400 else .42))
        cat='HighRisk' if (attack and rng.random()<.68) else ('MediumRisk' if attack else 'Routine')
        grade='TruePositive' if attack else rng.choice(['FalsePositive','BenignPositive'])
        org=str(i%60)
        for repeat in range(1+(i%5==0)):
            rows.append(dict(OrgId=org,IncidentId=str(i),Timestamp=str(time+pd.Timedelta(minutes=repeat)),IncidentGrade=grade,DetectorId=str(i%13),AlertTitle='Title'+str(i%47),Category=cat,EntityType='Ip' if i%2 else 'Device',EvidenceRole='Related' if i%3 else 'Impacted',ActionGrouped='POST_OUTCOME_LEAKAGE_SENTINEL',LastVerdict='POST_OUTCOME_LEAKAGE_SENTINEL'))
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False)
    return str(path)
