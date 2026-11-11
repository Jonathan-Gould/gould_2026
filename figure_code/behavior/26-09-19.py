# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %%
import jax
jax.config.update('jax_platform_name', 'cpu')
jax.config.update("jax_enable_x64", True)

import numpy as np
import matplotlib.pyplot as plt
from tqdm.autonotebook import tqdm
from sklearn.linear_model import LinearRegression
import seaborn as sns
import pandas as pd

from gould_2026.datasets import Naumann24uDataset
from gould_2026.estimator import ArrayWithTime
from gould_2026.regression import KernelRegressor
from gould_2026.plotting import Palette, paper_plot_context, LINEWIDTH



# %%
d = Naumann24uDataset(1, beh_type='whole tail')


# %%

# %%
raw_behavior = d.behavioral_data.slice(slice(None,None, 1))

# %%
np.savez('26-10-05 tail data export.npz', raw_behavior=raw_behavior)

# %%
from sklearn.decomposition import PCA
from sklearn.manifold import LocallyLinearEmbedding, Isomap


# %%
d.end_of_visual_period_time

# %%
# %matplotlib inline
plt.plot(raw_behavior.t, raw_behavior.reshape(raw_behavior.shape[0], -1))
plt.xlabel('time (s)')
plt.ylabel('behavior')


# %%

for pos in raw_behavior.slice_by_time(slice(180, 182)):
    plt.plot(pos[:,0],pos[:,1])


# %%
pca = PCA(n_components=8)
pca.fit(raw_behavior.reshape(raw_behavior.shape[0], -1))
plt.plot(np.cumsum([0] + list(pca.explained_variance_ratio_)), '.-')
plt.axhline(1, color='k', linestyle='--')
plt.ylim(0,1.1)

# %%
pca = PCA(n_components=8)
b = pca.fit_transform(raw_behavior.reshape(raw_behavior.shape[0], -1))
b = ArrayWithTime.from_transformed_data(b, raw_behavior)



# %%
# %matplotlib inline
fig, ax = plt.subplots(constrained_layout=True, figsize=(5,5), subplot_kw=dict(projection='3d'))

spontaneous_slice = b.slice_by_time(slice(None, d.end_of_visual_period_time))
stim_slice = b.slice_by_time(slice(d.end_of_visual_period_time, None))

ax.plot(stim_slice[:,0], stim_slice[:,1], stim_slice[:,2])
# ax.plot(spontaneous_slice[:,0], spontaneous_slice[:,1], spontaneous_slice[:,2],'.')
ax.axis('equal');


# %%
# %matplotlib inline
fig, ax = plt.subplots(constrained_layout=True, figsize=(5,5))

spontaneous_slice = b.slice_by_time(slice(None, d.end_of_visual_period_time))
stim_slice = b.slice_by_time(slice(d.end_of_visual_period_time, None))

ax.plot(stim_slice[:,0], stim_slice[:,1])
ax.axis('equal');


delay = 0
for t in d.opto_stimulations.time:
    idx = b.time_to_sample(t + delay)
    plt.plot(b[idx,0], b[idx,1], 'ro')

plt.title(f'Behavior, points {delay}s after stim')


# %%
# %matplotlib inline
plt.plot(b.t,b)

for t in d.opto_stimulations.time:
    plt.axvline(t, color='r', alpha=0.5)


# %%
# %matplotlib inline
fig, ax = plt.subplots(constrained_layout=True, figsize=(5,5))

for t in d.opto_stimulations.time:
    b_slice = b.slice_by_time(slice(t-.5, t + 10))
    ax.plot(b_slice.t - t, b_slice)
ax.axvline(0, color='r', linewidth=4, linestyle='--')


# %%
def get_unique_rows(data, r, show_tqdm=True):
    selected_rows = []
    iterator = tqdm(data.reshape(data.shape[0], -1)) if show_tqdm else data.reshape(data.shape[0], -1)
    for row in iterator:
        for selected_row in selected_rows:
            if np.linalg.norm(row - selected_row) < r:
                break
        else:
            selected_rows.append(ArrayWithTime(row, row.t))
    return ArrayWithTime.from_list(selected_rows)

selected_rows = get_unique_rows(raw_behavior, 140)
len(selected_rows)

fig, ax = plt.subplots()

for pos in selected_rows:
    pos = pos.reshape(raw_behavior.shape[1:])
    ax.plot(pos[:,0],pos[:,1], 'k')


# %%
# %matplotlib inline
fig, axs = plt.subplots(nrows=2, ncols=4, constrained_layout=True, figsize=np.array([4,2])*2.5, squeeze=False)

for i, ax in enumerate(axs.flatten()):
    n_components = 1 + i
    pca = PCA(n_components=n_components)
    b = pca.fit_transform(raw_behavior.reshape(raw_behavior.shape[0], -1))
    b = ArrayWithTime.from_transformed_data(b, raw_behavior)

    for pos in selected_rows:
        pos = pos.reshape(raw_behavior.shape[1:])
        ax.plot(pos[:,0],pos[:,1], 'k')

    for pos in pca.inverse_transform(b.slice_by_time(selected_rows.t)):
        pos = pos.reshape(raw_behavior.shape[1:])
        ax.plot(pos[:,0],pos[:,1], 'r')
    ax.set_title(f'PCA {n_components} components ({np.sum(pca.explained_variance_ratio_):.3f})')





# %%
from gould_2026.estimator import Pipeline, CenteringEstimator
from gould_2026.dimension_reduction.prosvd import proSVD

p = Pipeline([
    CenteringEstimator(init_size=100),
    proSVD(k=10, init_size=100),
])

neural_data = d.neural_data
neural_data[np.isnan(neural_data)] = 0
latents = p.offline_fit_then_transform(neural_data)




# %%

# %%
# %matplotlib inline
poses = get_unique_rows(b, 600, show_tqdm=True)

fig, ax = plt.subplots()
for frame in poses:
    pos = pca.inverse_transform(frame)
    pos = pos.reshape(raw_behavior.shape[1:])
    ax.plot(pos[:,0],pos[:,1], 'k')



# %%
from scipy.spatial.distance import cdist

def show_poses(ax1, ax2):
    for frame in poses:
        pos = pca.inverse_transform(frame)
        pos = pos.reshape(raw_behavior.shape[1:])
        ax1.plot(pos[:,0],pos[:,1], 'k')

    classes = np.argmin(cdist(b, poses), axis=1)
    for i in range(len(poses)):
        ax2.scatter(b[classes == i, 0], b[classes == i, 1])


fig, axs = plt.subplots(ncols=2, nrows=2, constrained_layout=True, figsize=(9,7))

show_poses(axs[0,0], axs[0,1])

for _ in range(10):
    classes = np.argmin(cdist(b, poses), axis=1)
    for i in range(len(poses)):
        poses[i] = b[classes == i].mean(axis=0)


show_poses(axs[1,0], axs[1,1])




# %%

classes = np.argmin(cdist(b, poses), axis=1)
classes = ArrayWithTime(classes, b.t)
plt.plot(classes.t, classes, '.')


# %%
stim_t = d.opto_stimulations['time']
i = 16
t1, t2 = stim_t[i], stim_t[i+1]


sub_b = b.slice_by_time(slice(t1, t2))
sub_c = classes.slice_by_time(slice(t1, t2))

hit = np.zeros(len(poses))
hit[np.unique(sub_c)] = 1

fig, axs = plt.subplots(ncols=3, constrained_layout=True, figsize=(12,3.5))


axs[0].plot(sub_b.t, sub_b)
axs[0].set_title('reduced-d behavior')


for frame in sub_b:
    pos = pca.inverse_transform(frame)
    pos = pos.reshape(raw_behavior.shape[1:])
    axs[1].plot(pos[:,0],pos[:,1], 'k')
axs[1].set_title('continuous poses')


axs[2].plot(sub_c.t, sub_c, '.')
axs[2].set_title(f'discrete poses: {hit}')
axs[2].set_yticks(np.arange(len(poses)))



# %%

d.opto_stimulations['hit'] = None
for idx, t1, t2 in zip(d.opto_stimulations.index, stim_t, list(stim_t[1:]) + [stim_t.iloc[-1] + np.mean(np.diff(stim_t))]):
    hit = np.zeros(len(poses))
    sub_c = classes.slice_by_time(slice(t1, t2))
    hit[np.unique(sub_c)] = 1
    d.opto_stimulations.at[idx, 'hit'] = hit


# %%

# %%
# %matplotlib inline

fig, ax = plt.subplots()

v1 = np.zeros(latents.shape[1])
v2 = np.zeros(latents.shape[1])
v1[1] = 1
v2[2] = 1

ax.scatter(latents[:]@v1, latents[:]@v2, color='k', s=2, alpha=0.1)
latents_at_stims = latents.slice_by_time(stim_t)
hits = np.vstack(d.opto_stimulations['hit'])
s = hits[:,1:].any(axis=1)
# s = hits[:,4] == 1
ax.scatter(latents_at_stims[~s] @ v1,latents_at_stims[~s]@v2, s=20)
ax.scatter(latents_at_stims[s]@v1,latents_at_stims[s]@v2, s=20)
# ax.scatter(latents_at_stims[:,0],latents_at_stims[:,1], c=stim_t, s=40)


# for hit in np.unique(hits, axis=0):
#     s = (hits == hit).all(axis=1)
#     ax.scatter(latents_at_stims[s,0],latents_at_stims[s,1], s=10)



# %%
latents.slice(d.opto_stimulations['sample']).t, d.opto_stimulations['time']

# %%
hits

# %%
fig, axs = plt.subplots(ncols=4, nrows=1, figsize=(16,4), squeeze=False)


d.opto_stimulations['hemisphere_0'] = (d.neuron_df.loc[d.opto_stimulations.target_neuron, 'x'] < 200).values

targets = d.neuron_df.loc[d.opto_stimulations.target_neuron, ['x', 'y']].values


hits = np.vstack(d.opto_stimulations['hit'])

i = 1
s = hits[:,i] == 1

ax = axs[0,1]
ax.matshow(d.background_image, vmin=np.quantile(d.background_image.flatten(), .1), vmax=np.quantile(d.background_image.flatten(), .95), cmap='gray', alpha=1)
ax.scatter(targets[:,0], targets[:,1], c=s, alpha=0.5, vmin=0, vmax=1)

ax = axs[0,2]
ax.matshow(d.background_image, vmin=np.quantile(d.background_image.flatten(), .1), vmax=np.quantile(d.background_image.flatten(), .95), cmap='gray', alpha=0)
ax.scatter(targets[s,0], targets[s,1], alpha=0.5)

ax = axs[0,3]
ax.matshow(d.background_image, vmin=np.quantile(d.background_image.flatten(), .1), vmax=np.quantile(d.background_image.flatten(), .95), cmap='gray', alpha=0)
ax.scatter(targets[~s,0], targets[~s,1], alpha=0.5)


ax = axs[0,0]
for j, pose in enumerate(poses):
    pos = pca.inverse_transform(pose)
    pos = pos.reshape(raw_behavior.shape[1:])
    c = 'r' if j == i else 'k'
    ax.plot(pos[:,0],pos[:,1], c=c)



# %%
d.opto_stimulations['down'] = np.vstack(d.opto_stimulations.hit)[:,[1,4]].any(axis=1)
d.opto_stimulations['up'] = np.vstack(d.opto_stimulations.hit)[:,[2,3]].any(axis=1)
d.opto_stimulations['any'] = np.vstack(d.opto_stimulations.hit)[:,1:].any(axis=1)


# %%
print(pd.crosstab([d.opto_stimulations['down'], d.opto_stimulations['up']], d.opto_stimulations['hemisphere_0'], rownames=['up', 'down'], colnames=['hemisphere_0']))

# %%
d.opto_stimulations

# %%

np.savez('26-10-05 tail data export.npz', latents=np.array(latents), latents_t=latents.t, raw_behavior=np.array(raw_behavior), raw_behavior_t=raw_behavior.t, stim_times=d.opto_stimulations['time'])


# %%
fig, ax = plt.subplots()

stim_idx = latents.time_to_sample(stim_t)
latents_at_stims = latents.slice(stim_idx)
latents_after_stims = latents.slice(stim_idx + 12)

ax.scatter(latents[:]@v1, latents[:]@v2, color='k', s=2, alpha=0.1)

ax.plot(latents_at_stims[:]@v1, latents_at_stims[:]@v2, 'r.')
ax.plot(latents_after_stims[:]@v1, latents_after_stims[:]@v2, 'b.')




# %%
stim_norms = np.linalg.norm(latents_after_stims - latents_at_stims, axis=1)

fig, ax = plt.subplots()
sns.stripplot(x=hits[:,1:].any(axis=1), y = stim_norms, ax=ax)
sns.boxplot(x=hits[:,1:].any(axis=1), y = stim_norms, ax=ax)


# %%

# %%
l1 = LinearRegression()
l1.fit(latents_at_stims, d.opto_stimulations['up'])

l2 = LinearRegression()
l2.fit(latents_at_stims, d.opto_stimulations['down'])

pca = PCA(n_components=7)
pca.fit(latents_at_stims)

q, r = np.linalg.qr(np.vstack([l1.coef_, l2.coef_]))
v1, v2 = r
v1 = v1 / np.linalg.norm(v1)
v2 = v2 / np.linalg.norm(v2)


fig, ax = plt.subplots()


ax.scatter(latents[:]@v1, latents[:]@v2, color='k', s=2, alpha=0.1)
latents_at_stims = latents.slice_by_time(stim_t)
hits = np.vstack(d.opto_stimulations['hit'])
s = hits[:,1:].any(axis=1)
ax.scatter(latents_at_stims[~s] @ v1,latents_at_stims[~s]@v2, s=20)
ax.scatter(latents_at_stims[s]@v1,latents_at_stims[s]@v2, s=20)
# ax.axis('equal')

x_range = ax.get_xlim()
y_range = ax.get_ylim()



# %%
reg = KernelRegressor(length_scales=np.exp([-20, -1, -20]), reweight_every=np.inf)

for row in d.opto_stimulations.iloc[2:].itertuples():
    stim = np.array(row.stim_vector)
    time = np.array(row.time)
    state = latents.slice_by_time(time)
    state_proj = np.array([state @ v1, state @ v2])
    reg.observe(x=[stim, state_proj[:2], time], y=row.hit[1:].any())




# %%

depth = 100

f_evaluated = np.zeros((depth, depth))
XX = np.linspace(*x_range, depth)
YY = np.linspace(*y_range, depth)
XX, YY = np.meshgrid(XX, YY)

f = reg.make_jax_pred_f()

for i in range(depth):
    for j in range(depth):
        state = np.array([XX[i,j] ,  YY[i,j]])
        f_evaluated[i,j] = np.squeeze(f([stim, state, time]))


# %%
sub_cmap, new_norm, cmap_f = Palette.draelos_25_cmap()

# %%
type(sub_cmap)

# %%
with paper_plot_context():
    fig, ax = plt.subplots(figsize=(1.5, 1.5), layout='constrained')

    ax.contourf(XX,YY, f_evaluated, cmap=sub_cmap)


    size = 15 * LINEWIDTH/1.5
    ax.scatter(latents_at_stims[~s]@v1,latents_at_stims[~s]@v2, s=size, color='k')
    ax.scatter(latents_at_stims[s]@v1,latents_at_stims[s]@v2, s=size, color='k')

    size = 5* LINEWIDTH/1.5
    ax.scatter(latents_at_stims[~s] @ v1,latents_at_stims[~s]@v2, color=sub_cmap(0.), s=size)
    ax.scatter(latents_at_stims[s]@v1,latents_at_stims[s]@v2, color=sub_cmap(1.), s=size)

    ax.axis('off')

    fig.savefig('/home/jgould/Downloads/beh.svg')


# %%
vs = [v1, v2]
for i in range(len(v1)):
    v = v1 * 0
    v[i] = 1
    vs.append(v)



fig, axs = plt.subplots(nrows=int(len(vs)/2), ncols=len(vs)-1, layout='constrained', figsize=np.array((len(vs)-1,len(vs)/2))*1.5)

included_stims = np.ones(len(d.opto_stimulations)).astype(bool)
included_stims[:2] = False

count = 0
for i in range(len(vs)):
    for j in range(i):
        ax = axs.flatten()[count]

        vv1 = vs[i]
        vv2 = vs[j]

        reg = KernelRegressor(length_scales=np.exp([-20, -1, -20]), reweight_every=np.inf)

        for row in d.opto_stimulations.iloc[included_stims].itertuples():
            stim = np.array(row.stim_vector)
            time = np.array(row.time)
            state = latents.slice_by_time(time)
            state_proj = np.array([state @ vv1, state @ vv2])
            reg.observe(x=[stim, state_proj[:2], time], y=row.hit[1:].any())



        ax.scatter(latents_at_stims@vv1, latents_at_stims@vv2)
        ax.axis('equal')
        x_range = ax.get_xlim()
        y_range = ax.get_ylim()

        depth = 100




        f_evaluated = np.zeros((depth, depth))
        XX = np.linspace(*x_range, depth)
        YY = np.linspace(*y_range, depth)
        XX, YY = np.meshgrid(XX, YY)

        f = reg.make_jax_pred_f()

        for ii in range(depth):
            for jj in range(depth):
                state = np.array([XX[ii, jj], YY[ii, jj]])
                f_evaluated[ii, jj] = np.squeeze(f([stim, state, time]))

        ax.pcolormesh(XX,YY, f_evaluated, cmap=sub_cmap)

        size = 15 * LINEWIDTH/1.5
        ax.scatter(latents_at_stims[included_stims & ~s]@vv1,latents_at_stims[included_stims &~s]@vv2, s=size, color='k')
        ax.scatter(latents_at_stims[included_stims &s]@vv1,latents_at_stims[included_stims &s]@vv2, s=size, color='k')

        size = 5* LINEWIDTH/1.5
        ax.scatter(latents_at_stims[included_stims &~s] @ vv1,latents_at_stims[included_stims &~s]@vv2, color=sub_cmap(0.), s=size)
        ax.scatter(latents_at_stims[included_stims &s]@vv1,latents_at_stims[included_stims &s]@vv2, color=sub_cmap(1.), s=size)



        count += 1

for ax in axs.flatten():
        ax.axis('off')


# %%
fig, ax = plt.subplots()

vv1 = vs[i]
vv2 = vs[j]

reg = KernelRegressor(length_scales=np.exp([-20, -1, -20]), reweight_every=np.inf)

for row in d.opto_stimulations.iloc[included_stims].itertuples():
    stim = np.array(row.stim_vector)
    time = np.array(row.time)
    state = latents.slice_by_time(time)
    state_proj = np.array([state @ vv1, state @ vv2])
    reg.observe(x=[stim, state_proj[:2], time], y=row.hit[1:].any())



ax.scatter(latents_at_stims@vv1, latents_at_stims@vv2)
ax.axis('equal')
x_range = ax.get_xlim()
y_range = ax.get_ylim()

depth = 100




f_evaluated = np.zeros((depth, depth))
XX = np.linspace(*x_range, depth)
YY = np.linspace(*y_range, depth)
XX, YY = np.meshgrid(XX, YY)

f = reg.make_jax_pred_f()

for ii in range(depth):
    for jj in range(depth):
        state = np.array([XX[ii, jj], YY[ii, jj]])
        f_evaluated[ii, jj] = np.squeeze(f([stim, state, time]))

ax.pcolormesh(XX,YY, f_evaluated, cmap=sub_cmap)

size = 15 * LINEWIDTH/1.5
ax.scatter(latents_at_stims[included_stims & ~s]@vv1,latents_at_stims[included_stims &~s]@vv2, s=size, color='k')
ax.scatter(latents_at_stims[included_stims &s]@vv1,latents_at_stims[included_stims &s]@vv2, s=size, color='k')

size = 5* LINEWIDTH/1.5
ax.scatter(latents_at_stims[included_stims &~s] @ vv1,latents_at_stims[included_stims &~s]@vv2, color=sub_cmap(0.), s=size)
ax.scatter(latents_at_stims[included_stims &s]@vv1,latents_at_stims[included_stims &s]@vv2, color=sub_cmap(1.), s=size)

