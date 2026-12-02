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
in_sim_time
    the time within the simulation, in seconds
per_loop
    time spent in the whole loop
'''
# %%
df = load_df('/home/jgould/Documents/gould_2026/code/output/benchmark_prosvd_kf.2f141850e38542febaaf161a4f8b1b5b.csv')
df['my_code_time'] = df['stim_design'] + df['dimension_reduction'] + df['sr_update']

df2 = load_df('/home/jgould/Documents/gould_2026/code/output/benchmark_prosvd_kf.db5d097a957d4d7e8531e711c1910e6f.csv')
df2['my_code_time'] = df2['stim_design'] + df2['dimension_reduction'] + df2['sr_update']

step_time_columns = ['stim_design', 'dimension_reduction', 'sr_update', 'autoreg_update', 'my_code_time', 'stimreg_update']
df[step_time_columns] = 1000 * df[step_time_columns]
df2[step_time_columns] = 1000 * df2[step_time_columns]

d = Odoherty21Dataset()

# %%
fig, ax = plt.subplots()

ax.scatter(df['stim_design'], df2['stim_design'])
ax.loglog()
ax.set_xlabel('stim_design time (ms) - run 1')
ax.set_ylabel('stim_design time (ms) - run 2')
# %%
fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
s = ~df['stim_reg_updated']
# ax.plot(df.loc[s, 'in_sim_time'], df.loc[s, 'sr_update'], '.C0', label='sr_update', ms=10)
ax.plot(df.loc[s, 'in_sim_time'], df.loc[s, 'autoreg_update'], '.C1', label='autoreg_update')
ax.plot(df.loc[s, 'in_sim_time'], df.loc[s, 'stimreg_update'], '.C2', label='stimreg_update')
ax.plot(df.loc[s, 'in_sim_time'], df.loc[s, 'stim_design'], '.C3', label='stim_design')
ax.plot(df.loc[s, 'in_sim_time'], df.loc[s, 'dimension_reduction'], '.C4', label='dimension_reduction')
ax.semilogy()
ax.axhline(d.neural_data.dt*1000, color='k', linestyle='--', label=r'$\Delta t$')
ax.axhline(d.neural_data.dt*2*1000, color='k')
ax.axhline(d.neural_data.dt*3*1000, color='k')
ax.legend()

#%%

renames = {
    'stim_design': 'Stimulation design',
    'dimension_reduction': 'Dimension reduction',
    'autoreg_update': 'Kalman filter update',
    'stimreg_update': 'Kernel regression update',
    'my_code_time': 'Full loop time'
}

burn_in_time = 60


def plot_pair(df, s, ax1, ax2, burn_in_time=60, plot_columns=None, bins=None, style=None, style_by_column=None):
    if style is None:
        style = {'.': True}
    if style_by_column is None:
        style_by_column = {}
    s = s & (df['in_sim_time'] > burn_in_time)

    sub_df = df.loc[s, list(plot_columns)]
    times = df.loc[s, 'in_sim_time']

    to_drop = times[(sub_df > 30).any(axis=1)]
    print('to drop:', to_drop)
    keep = ~times.isin(to_drop)
    sub_df = sub_df.loc[keep]
    times = times.loc[keep]

    if bins is None:
        bins = np.linspace(sub_df.min().min(), sub_df.max().max(), 100)
    for col in sub_df.columns:
        for k, v in style_by_column.get(col, style).items():
            style_mask = pd.Series(v, index=df.index).loc[sub_df.index]
            ax1.plot(times.loc[style_mask], sub_df.loc[style_mask, col], k, color=plot_columns[col], label=renames.get(col, col))
        ax2.hist(sub_df[col], bins=bins, alpha=.5, label=renames.get(col, col), color=plot_columns[col], orientation='horizontal', rwidth=1.0, linewidth=0)

    ax2.set_xlabel('Count')
    ax1.set_xlabel('Experiment time (s)')
    ax1.set_ylabel('Step time (ms)')

    ax2.legend()
    # ax2.semilogx()
    ax2.set_xlim(0, 100)

    return bins


fig = plt.figure(layout='constrained', figsize=(8, 12))
row_grid = fig.add_gridspec(3, 1)
axs = np.empty((3, 2), dtype=object)
row_labels = (
    'All timepoints',
    'Non-stimulation timepoints',
    'Stimulation timepoints',
)
for row, label in enumerate(row_labels):
    pair_grid = row_grid[row].subgridspec(2, 2, height_ratios=(0.08, 1))
    title_ax = fig.add_subplot(pair_grid[0, :])
    title_ax.set_axis_off()
    title_ax.text(0.5, 0.5, label, ha='center', va='center')
    axs[row, 0] = fig.add_subplot(
        pair_grid[1, 0],
        sharey=axs[0, 0] if row else None,
        sharex=axs[0, 0] if row else None,
    )
    axs[row, 1] = fig.add_subplot(
        pair_grid[1, 1],
        sharey=axs[0, 0],
        sharex=axs[0, 1] if row else None,
    )

bins = np.linspace(0, 20, 100)
plot_pair(df, True, axs[0, 0], axs[0, 1], plot_columns={'my_code_time': 'C0'}, bins=bins, style={'*': df['stim_reg_updated'], '.': ~df['stim_reg_updated']})
plot_pair(df, ~df['stim_reg_updated'], axs[1, 0], axs[1, 1], plot_columns={'dimension_reduction': 'C1', 'autoreg_update': 'C2'}, bins=bins)
plot_pair(df, df['stim_reg_updated'], axs[2, 0], axs[2, 1], plot_columns={'dimension_reduction': 'C1', 'stim_design': 'C3', 'stimreg_update': 'C4'}, bins=bins, style_by_column={'stim_design': {'*': df['stim_reg_updated']}})

# for ax in axs[:,0]:
#     ax.axhline(d.neural_data.dt * 1000, color='k', linestyle='--')


# %%
df.columns
# %%

fig, axs = plt.subplots(ncols=2, squeeze=False, layout='constrained', figsize=(8, 4), sharey=True)


df.sort_values('my_code_time', inplace=True)

colors = {
    'dimension_reduction': 'C1',
    'autoreg_update': 'C2',
    'stim_design': 'C3',
    'stimreg_update': 'C4',
}

ax = axs[0,0]
s = ~df['stim_reg_updated'] & (df['in_sim_time'] > burn_in_time)
columns = ['dimension_reduction', 'autoreg_update']
df.loc[s, columns].rename(columns=renames).plot(
    kind='bar', ax=ax, stacked=True, width=1, color=[colors[col] for col in columns]
)
ax.set_xticks([])
ax.set_ylim([0,20])
ax.set_title(f'Non-stimulation timepoints (N={s.sum()})')

ax = axs[0,1]
s = df['stim_reg_updated'] & (df['in_sim_time'] > burn_in_time)
columns = ['dimension_reduction', 'stim_design', 'stimreg_update']
df.loc[s, columns].rename(columns=renames).plot(
    kind='bar', ax=ax, stacked=True, width=1, color=[colors[col] for col in columns]
)
ax.set_xticks([])
ax.set_ylim([0,20])
ax.set_title(f'Stimulation timepoints (N={s.sum()})')


axs[0,0].set_ylabel('Time (ms)')
axs[0,0].set_xlabel('Samples')
axs[0,1].set_xlabel('Samples')

# %%
d.neural_data.dt
