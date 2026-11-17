import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
from gould_2026.datasets import Odoherty21Dataset


matplotlib.use('QtAgg')

try:
    from benchmark_single_trace import load_df
except ModuleNotFoundError:
    def load_df(file):
        df = pd.read_csv(file)
        stim_reg_updated = df['stim_reg_updated']
        df['autoreg_update'] = df.sr_update[stim_reg_updated == 0]
        df['stimreg_update'] = df.sr_update[stim_reg_updated != 0]
        df = df[df.columns[np.argsort(df.max(axis=0))[::-1]]]
        # df = df.loc[500:]
        return df

# %%
'''
in_sim_time
    the time within the simulation, in seconds
stim_design
    time spent in the stimulus design code block
dimension_reduction
    time spent in the dimension reduction code block
sr_update
    time spent in the dynamical model update code block; can be split into stimreg_update and autoreg_update
stimreg_update
    time spent updating the stimulation-response map; equal to sr_update when a new stimulus-response pair was learned
autoreg_update
    time spent updating the kalman filter; equal to sr_update when no new stimulus-response pair was learned
stim_reg_updated : bool
    whether a new stimulus-response pair was learned
per_loop
    time spent in the whole loop
'''
# %%
df = load_df('/home/jgould/Documents/gould_2026/code/output/benchmark_prosvd_kf.102008f904b74878892c4f7f04d3bccb.csv')

d = Odoherty21Dataset()

# %%
d.neural_data.t.max()/60

# %%
df['my_code_time'] = df['stim_design'] + df['dimension_reduction']+ df['sr_update']

# %%
fig, ax = plt.subplots()
columns = ['sr_update', 'autoreg_update']
ax.plot(df.loc[:, 'in_sim_time'], df.loc[:, columns])
ax.plot(df.loc[:, 'in_sim_time'], df.loc[:, 'stimreg_update'], '.')
ax.plot(df.loc[:, 'in_sim_time'], df.loc[:, 'stim_design'], '.')
ax.plot(df.loc[:, 'in_sim_time'], df.loc[:, 'dimension_reduction'])
ax.semilogy()
ax.axhline(d.neural_data.dt, color='k', linestyle='--')
ax.axhline(d.neural_data.dt*2, color='k')
ax.axhline(d.neural_data.dt*3, color='k')
ax.legend(columns + ['stimreg_update', 'stim_design', 'dimension_reduction', r'$\Delta t$'])
