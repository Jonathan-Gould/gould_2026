import jax
import optax
import numpy as np
from scipy.stats import special_ortho_group


def center(K):
    return K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()

def cka(X, Y):
    # TODO: extend to nonlinear kernels (at least a circular kernel for the orientation data)
    K = X @ X.T
    L = Y @ Y.T

    K = center(K)
    L = center(L)
    return (K*L).sum() / (np.linalg.norm(K) * np.linalg.norm(L))


def find_cka_subspace(X, Y, d=2, rng=None, n_iter=200, adam_step_size=1e-2, y_kernel='linear', x_kernel='linear'):
    if rng is None:
        rng = np.random.default_rng(0)

    if x_kernel == 'linear':
        pass
    elif x_kernel == 'cos':
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
    else:
        raise ValueError()

    if y_kernel == 'linear':
        pass
    elif y_kernel == 'cos':
        Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    else:
        raise ValueError()

    L = Y @ Y.T
    L = center(L)

    @jax.jit
    @jax.value_and_grad
    def get_loss(Q):
        K = X @ Q @ Q.T @ X.T
        K = K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()
        score = (K * L).sum() / (jax.numpy.linalg.norm(K) * jax.numpy.linalg.norm(L))  # maximize this
        return -score + 1 # ADAM minimizes the objective, and the + 1 makes the loss nonnegative

    Q = special_ortho_group.rvs(X.shape[1], random_state=rng)[:, :d]
    solver = optax.adam(adam_step_size)
    opt_state = solver.init(Q)

    losses = []
    qs = [Q]
    for i in range(n_iter):
        loss, grad = get_loss(Q)
        losses.append(loss)
        grad = grad - Q @ (Q.T @ grad) # only keep parts orthogonal to Q
        updates, opt_state = solver.update(grad, opt_state, Q)
        Q = optax.apply_updates(Q, updates)
        Q, R = jax.numpy.linalg.qr(Q)
        Q = Q * jax.numpy.sign(jax.numpy.diag(R))
        qs.append(Q)

    loss, grad = get_loss(Q)
    losses.append(loss)
    losses = np.array(losses)

    return Q, losses, np.array(qs)
