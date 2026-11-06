import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd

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
        df = df.loc[500:]
        return df

# %%
df = load_df('output/benchmark_prosvd_kf.csv')



# %%
fig, ax = plt.subplots()
columns = ['stim_design',  'sr_update', 'autoreg_update']
ax.plot(df.loc[:, 'in_sim_time'], df.loc[:, columns])
ax.plot(df.loc[:, 'in_sim_time'], df.loc[:, 'stimreg_update'], '.')
# ax.semilogy()
ax.legend(columns + ['stimreg_update'])
