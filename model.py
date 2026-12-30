import jax
import jax.numpy as jnp
import jax.random as jrd
from time import time_ns

def SiLU(x):
    return x / (1 + jnp.exp(-x))


def SwiGLU(x, Wup, Wdown, Wgate):
    return (SiLU(x @ Wgate) * (x @ Wup)) @ Wdown


def SwiGLUbackward(x, Wup, Wdown, Wgate):
    Xg, Xu = (x @ Wgate, x @ Wup)
    siluxg = SiLU(Xg)
    return ((siluxg * Xu) @ Wdown, Xg, Xu, siluxg)


def Sigmoid(x):
    return 1 / (1 + jnp.exp(-x))


def VJPSwiGLU(x, Wup, TWdown, Wgate, y):
    Xu = x @ Wup
    Xg = x @ Wgate
    Siluxg = SiLU(Xg)
    Silupxg = Siluxg + Sigmoid(Xg) * (1 - Siluxg)
    SilupxgXu = Xu * Silupxg
    TWdy = y @ TWdown

    hup = jnp.outer(x, Siluxg * TWdy)
    #htdown = jnp.outer(Siluxg * Xu, y)
    htdown = jnp.outer(y, Siluxg * Xu)
    hgate = jnp.outer(x, SilupxgXu * TWdy)
    hx = (Siluxg * TWdy) @ jnp.transpose(Wup) + (SilupxgXu * TWdy) @ jnp.transpose(Wgate)

    return (hx, hup, htdown, hgate)

def VJPSwiGLUBatched(X, Wup, TWdown, Wgate, Y):
    Xu = X @ Wup
    Xg = X @ Wgate
    Siluxg = SiLU(Xg)
    Silupxg = Siluxg + Sigmoid(Xg) * (1 - Siluxg)
    SilupxgXu = Xu * Silupxg
    TWdy=Y@TWdown

    dUp = Siluxg * TWdy
    dGate = SilupxgXu * TWdy

    hup = X.T @ dUp
    htdown = Y.T @ (Siluxg * Xu)
    hgate = X.T @ dGate
    hX = dUp @ Wup.T + dGate @ Wgate.T  # (M, D)

    return hX, hup, htdown, hgate

def RMSNorm(x, g, e=1e-6):
    return g * x / jnp.sqrt(jnp.dot(x, x) / x.size + e)


def VJPRMSNorm(x, g, y, e=1e-6):

    L = jnp.sqrt(jnp.dot(x, x) / x.size + e)
    xbarre = x / L
    hg = y * xbarre
    hx = g * y / L - jnp.dot(g, hg) * xbarre / (x.size * L)
    return (hx, hg)


def Rotation(vec, cos, sin):
    return jnp.array([[cos, -sin], [sin, cos]]) @ vec


def RoPE(vec, L):
    vec1 = vec.reshape(-1, 2)
    funv = jax.vmap(Rotation, in_axes=(0, 0, 0))
    A = funv(vec1, L[::2], L[1::2])
    return A.reshape(-1)


def VJPRoPE(y, L):
    vec1 = y.reshape(-1, 2)
    funv = jax.vmap(Rotation, in_axes=(0, 0, 0))
    A = funv(vec1, L[::2], -L[1::2])
    return A.reshape(-1)


def Softmax(vec):
    L = jnp.exp(vec - jnp.max(vec))  # to avoid overflow
    return L / jnp.sum(L)


def VJPSoftmax(a, y):
    # a here is already the softmaxed version of the real original input vector
    # a=Softmax(vec)
    r = a * (y - jnp.dot(a, y))
    return r


def AttentionHead(X, Wq, Wk, Wv, Wo, Wrot, gq, gk, Mask, c=30):
    # X de taille (M,D) donc chaque ligne represente un token !!!
    # Wrot de taille (M,d) pour les sin et cos
    RMSnormFam = jax.vmap(RMSNorm, in_axes=(0, None))
    Softmaxline = jax.vmap(Softmax)
    RoPEfam = jax.vmap(RoPE)
    Qtild = RMSnormFam(X @ Wq, gq)
    Ktild = RMSnormFam(X @ Wk, gk)
    Q = RoPEfam(Qtild, Wrot)
    K = RoPEfam(Ktild, Wrot)
    V = X @ Wv
    S = Q @ jnp.transpose(K) / jnp.sqrt(Q.shape[1])
    L = c * jnp.tanh(S / c) + Mask
    Z = Softmaxline(L) @ V
    Y = Z @ Wo
    return Y


def AttentionHeadtraining(X, Wq, Wk, Wv, Wo, Wrot, gq, gk, Mask, c=30):
    # X de taille (M,D) donc chaque ligne represente un token !!!
    # Wrot de taille (M,d) pour les sin et cos
    RMSnormFam = jax.vmap(RMSNorm, in_axes=(0, None))
    Softmaxline = jax.vmap(Softmax)
    RoPEfam = jax.vmap(RoPE)
    Qtild0, Ktild0 = (X @ Wq, X @ Wk)
    Qtild = RMSnormFam(Qtild0, gq)
    Ktild = RMSnormFam(Ktild0, gk)
    Q = RoPEfam(Qtild, Wrot)
    K = RoPEfam(Ktild, Wrot)
    V = X @ Wv
    S = Q @ jnp.transpose(K) / jnp.sqrt(Q.shape[1])
    tanhSc = jnp.tanh(S / c)
    L = c * tanhSc + Mask
    A = Softmaxline(L)
    Z = A @ V
    Y = Z @ Wo
    return (Y, Qtild0, Ktild0, Q, K, V, tanhSc, A, Z)


def VJPAttentionHead(X, Wq, Wk, Wv, Wo, Wrot, gq, gk, Qtild0, Ktild0, Q, K, V, tanhSc, A, Z, Y):

    hWo = jnp.transpose(Z) @ Y
    hZ = Y @ jnp.transpose(Wo)
    hV = jnp.transpose(A) @ hZ
    hWv = jnp.transpose(X) @ hV
    hX1 = hV @ jnp.transpose(Wv)  # premier diff de X qui vient du X@Wv de la fin
    VJPSoftmaxline = jax.vmap(VJPSoftmax, in_axes=(0, 0))
    hL = VJPSoftmaxline(A, hZ @ jnp.transpose(V))
    hS = (hL * (1 - tanhSc**2))  # no need to reaply the mask since the vjpsoftmax already takes the softmaxed one making zeros all the -inf
    hQ = hS @ K / jnp.sqrt(Q.shape[1])
    hK = jnp.transpose(hS) @ Q / jnp.sqrt(Q.shape[1])
    VJPRoPEFam = jax.vmap(VJPRoPE, in_axes=(0, 0))
    hQtild = VJPRoPEFam(hQ, Wrot)
    hKtild = VJPRoPEFam(hK, Wrot)
    VJPRMSNormFam = jax.vmap(VJPRMSNorm, in_axes=(0, None, 0))
    hQ0, LhgQ = VJPRMSNormFam(Qtild0, gq, hQtild)
    hK0, LhgK = VJPRMSNormFam(Ktild0, gk, hKtild)
    hgQ = jnp.sum(LhgQ, axis=0)
    hgK = jnp.sum(LhgK, axis=0)
    hX2 = hQ0 @ jnp.transpose(Wq)
    hX3 = hK0 @ jnp.transpose(Wk)
    hWq = jnp.transpose(X) @ hQ0
    hWk = jnp.transpose(X) @ hK0
    hX = hX1 + hX2 + hX3
    
    return (hX, hWq, hWk, hWv, hWo, hgQ, hgK)


@jax.tree_util.register_pytree_node_class
class Transformer_QGA_SwiGLU:
    def __init__(self, depth, trans_hidden_dim, input_dim, out_dim, MLP_hidden_dim, Hq, Hkv, key):
        assert trans_hidden_dim % 2 == 0, ("The hidden Transformer dimension must be even for RoPE !")
        assert Hq % Hkv == 0, "Hkv must divide Hq to get proper grouping !"
        k_param_trans, k_param_swiglu, k_param_qknorm, k_param_rmsnorm, k_out_matrix = (jrd.split(key, 5))
        self.Trans_params = jrd.normal(shape=(depth, 2 * (Hq + Hkv), input_dim, trans_hidden_dim),key=k_param_trans) / jnp.sqrt(input_dim)  # this is for Wq, Wk, Wv, Wo (which is put as its transpose to have continuous block)
        #self.qk_norml_params = jrd.normal(shape=(depth, Hq + Hkv, trans_hidden_dim), key=k_param_qknorm)
        self.qk_norml_params = jnp.ones(shape=(depth, Hq + Hkv, trans_hidden_dim))
        #self.rmsnorm_params = jrd.normal(shape=(depth, 2, input_dim), key=k_param_rmsnorm) # normalisation vector gatt and gmlp
        self.rmsnorm_params = jnp.ones(shape=(depth, 2, input_dim))
        self.SwiGLU_params = jrd.normal(shape=(depth, 3, input_dim, MLP_hidden_dim), key=k_param_swiglu) /jnp.sqrt(input_dim)
        self.out_matrix = jrd.normal(shape=(input_dim, out_dim), key=k_out_matrix) / jnp.sqrt(input_dim)
        self.Hq = Hq
        self.Hkv = Hkv

    def tree_flatten(self):
        children = (self.Trans_params, self.qk_norml_params, self.rmsnorm_params, self.SwiGLU_params, self.out_matrix)
        staticdata = (self.Hq, self.Hkv)
        return children, staticdata

    @classmethod
    def tree_unflatten(cls, staticdata, children):
        network = cls.__new__(cls)

        network.Hq, network.Hkv = staticdata
        network.Trans_params, network.qk_norml_params, network.rmsnorm_params, network.SwiGLU_params, network.out_matrix = children

        return network

    def size(self):
        return ((self.Trans_params.size + self.qk_norml_params.size + self.rmsnorm_params.size + self.SwiGLU_params.size + self.out_matrix.size)*4/(1024**2))

    @jax.jit
    def __call__(self, X):
        M = X.shape[0]
        d = self.Trans_params.shape[-1]

        # Causal mask: lower-triangular 0.0, upper-triangular -inf
        Mask = jnp.where(jnp.tril(jnp.ones((M, M), dtype=bool)), 0.0, -jnp.inf)

        pos = jnp.arange(M)[:, None]
        freqs = 10000.0 ** (-2.0 * jnp.arange(d // 2)[None, :] / d)
        angles = pos * freqs
        Wrot = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1).reshape(M, d)

        RMSNormFam = jax.vmap(RMSNorm, in_axes=(0, None))
        # AttentionHead(X, Wq, Wk, Wv, Wo, Wrot, gq, gk, Mask, c = 30)
        AttentionHeadQGA = jax.vmap(AttentionHead, in_axes=(None, 0, 0, 0, 0, None, 0, 0, None))
        SwiGLUFam = jax.vmap(SwiGLU, in_axes=(0, None, None, None))

        Hq = self.Hq
        Hkv = self.Hkv

        def step_fn(X, params):
            transparam, swigluparam, qkparam, rmsnormparam = params
            LWq = transparam[0:Hq]
            Lgq = qkparam[0:Hq]
            Lgk = qkparam[Hq:]
            Lgk_rep = jnp.repeat(Lgk, Hq // Hkv, axis=0)
            LWk = transparam[Hq : Hq + Hkv]
            LWv = transparam[Hq + Hkv : Hq + 2 * Hkv]
            LTWo = transparam[Hq + 2 * Hkv :]
            LWk_rep = jnp.repeat(LWk, Hq // Hkv, axis=0)
            LWv_rep = jnp.repeat(LWv, Hq // Hkv, axis=0)
            Xbarreatt = RMSNormFam(X, rmsnormparam[0])
            Output = X + jnp.sum(AttentionHeadQGA(Xbarreatt, LWq, LWk_rep, LWv_rep, jnp.swapaxes(LTWo, -1, -2), Wrot, Lgq, Lgk_rep, Mask), axis=0)
            outfinal = Output + SwiGLUFam(RMSNormFam(Output, rmsnormparam[1]), swigluparam[0], jnp.transpose(swigluparam[1]), swigluparam[2])
            return outfinal, None

        Y, _ = jax.lax.scan(step_fn, init=X, xs=(self.Trans_params, self.SwiGLU_params, self.qk_norml_params, self.rmsnorm_params))
        return Y @ self.out_matrix

    def forward_training(self, X):

        M = X.shape[0]
        d = self.Trans_params.shape[-1]

        # Causal mask: lower-triangular 0.0, upper-triangular -inf
        Mask = jnp.where(jnp.tril(jnp.ones((M, M), dtype=bool)), 0.0, -jnp.inf)

        pos = jnp.arange(M)[:, None]
        freqs = 10000.0 ** (-2.0 * jnp.arange(d // 2)[None, :] / d)
        angles = pos * freqs
        Wrot = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1).reshape(M, d)

        RMSNormFam = jax.vmap(RMSNorm, in_axes=(0, None))
        # AttentionHead(X, Wq, Wk, Wv, Wo, Wrot, gq, gk, Mask, c = 30)
        AttentionHeadQGA = jax.vmap(AttentionHeadtraining, in_axes=(None, 0, 0, 0, 0, None, 0, 0, None))
        SwiGLUFam = jax.vmap(SwiGLU, in_axes=(0, None, None, None))

        Hq = self.Hq
        Hkv = self.Hkv

        def step_fn(X, params):
            transparam, swigluparam, qkparam, rmsnormparam = params
            LWq = transparam[0:Hq]
            Lgq = qkparam[0:Hq]
            Lgk = qkparam[Hq:]
            Lgk_rep = jnp.repeat(Lgk, Hq // Hkv, axis=0)
            LWk = transparam[Hq : Hq + Hkv]
            LWv = transparam[Hq + Hkv : Hq + 2 * Hkv]
            LTWo = transparam[Hq + 2 * Hkv :]
            LWk_rep = jnp.repeat(LWk, Hq // Hkv, axis=0)
            LWv_rep = jnp.repeat(LWv, Hq // Hkv, axis=0)
            Xbarreatt = RMSNormFam(X, rmsnormparam[0])
            LYtrans, LQtild0, LKtild0, LQ, LK, LV, LtanhSc, LA, LZ = AttentionHeadQGA(Xbarreatt, LWq, LWk_rep, LWv_rep, jnp.swapaxes(LTWo, -1, -2), Wrot, Lgq, Lgk_rep, Mask)
            Output = X + jnp.sum(LYtrans, axis=0)
            Ubarre = RMSNormFam(Output, rmsnormparam[1])
            outfinal = Output + SwiGLUFam(Ubarre, swigluparam[0], jnp.transpose(swigluparam[1]), swigluparam[2])
            return outfinal, (X, LQtild0, LKtild0, LQ, LK, LV, LtanhSc, LA, LZ, Xbarreatt, Output, Ubarre)

        Y, history = jax.lax.scan(step_fn, init=X, xs=(self.Trans_params, self.SwiGLU_params, self.qk_norml_params, self.rmsnorm_params))
        return (Y @ self.out_matrix, Y, history)

    def VJPLayer(self, y, params, history, Wrot):  # this one is for interior layers where we have transformers (y is a token sequence)
        Xin, LQtild0, LKtild0, LQ, LK, LV, LtanhSc, LA, LZ, Xbarreatt, Outputtransformer, Ubarre = history
        Hq, Hkv = self.Hq, self.Hkv

        transparam, swigluparam, qkparam, rmsnormparam = params        

        Wup, TWdown, Wgate = swigluparam
        gatt, gmlp = rmsnormparam
        LWq = transparam[0:Hq]
        Lgq = qkparam[0:Hq]
        Lgk = qkparam[Hq:]
        LWk = transparam[Hq : Hq + Hkv]
        LWv = transparam[Hq + Hkv : Hq + 2 * Hkv]
        Lgk = jnp.repeat(a=Lgk, repeats=Hq // Hkv, axis=0)
        LWk = jnp.repeat(a=LWk, repeats=Hq // Hkv, axis=0)
        LWv = jnp.repeat(a=LWv, repeats=Hq // Hkv, axis=0)
        LTWo = transparam[Hq + 2 * Hkv :]
        LWo= jnp.swapaxes(LTWo, -1, -2)

        hUbarre, hup, htdown, hgate = VJPSwiGLUBatched(Ubarre, Wup, TWdown, Wgate, y)

        VJPRMSNormtoksequence = jax.vmap(VJPRMSNorm, in_axes=(0, None, 0))

        hU, Lhgmlp = VJPRMSNormtoksequence(Outputtransformer, gmlp, hUbarre)
        hX2 = hU
        hX1 = y
        VJPAttentionHeadQGA = jax.vmap(VJPAttentionHead, in_axes=(None, 0, 0, 0, 0, None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None))
        # for attendtion heads we have some gradients for Wk and Wv more than one times (since it's QGA) so we need to properly sum them to get the right amount
        LhXatt, LhWq, LhWk, LhWv, LhWo, LhgQ, LhgK = VJPAttentionHeadQGA(Xbarreatt, LWq, LWk, LWv, LWo, Wrot, Lgq, Lgk, LQtild0, LKtild0, LQ, LK, LV, LtanhSc, LA, LZ, hU+y)
        #LhXatt2, LhWq2, LhWk2, LhWv2, LhWo2, LhgQ2, LhgK2 = VJPAttentionHeadQGA(Xbarreatt, LWq, LWk, LWv, LWo, Wrot, Lgq, Lgk, LQtild0, LKtild0, LQ, LK, LV, LtanhSc, LA, LZ, y)

        hX3, Lhgatt = VJPRMSNormtoksequence(Xin, gatt, jnp.sum(LhXatt, axis=0))  # Xin is the layer input
        #hX4, Lhgatt2 = VJPRMSNormtoksequence(Xin, gatt, jnp.sum(LhXatt2, axis=0))

        hX = hX1 + hX2 + hX3
        Lhq = LhWq  # the gradients for the Hq heads
        Lho = jnp.swapaxes(LhWo, -1, -2)

        hgatt = jnp.sum(Lhgatt, axis=0)

        Lhgq = LhgQ  # the gradients for the Hq heads
        Ltemphgk = LhgK  # will be properly parsed like Wk and Wv

        r = Hq // Hkv

        # we propely concat the gradients for LhWk and LhWV

        LtemphWk = LhWk
        LtemphWv = LhWv

        Lhgk = Ltemphgk.reshape(Hkv, r, *Ltemphgk.shape[1:]).sum(axis=1)
        LhWk = LtemphWk.reshape(Hkv, r, *LtemphWk.shape[1:]).sum(axis=1)
        LhWv = LtemphWv.reshape(Hkv, r, *LtemphWv.shape[1:]).sum(axis=1)
        hgmlp = jnp.sum(Lhgmlp, axis=0)

        hTrans = jnp.concatenate([Lhq, LhWk, LhWv, Lho], axis=0)
        hSwiGLU = jnp.stack([hup, htdown, hgate], axis=0)
        hQK = jnp.concatenate([Lhgq, Lhgk], axis=0)
        hRMS = jnp.stack([hgatt, hgmlp], axis=0)

        return hX, (hTrans, hSwiGLU, hQK, hRMS)

    def backwardgrad(self, err_grad, Y_final ,history):
        # return gradient for final output matrix and a list of the gradients for each layer before
        # y represente le gradient de notre fonction de perte et le history bah l'ensemble des valeurs qu'on a eu durant le forward pass
        #err_grad est une matrice de forme (M, out_dim) pour un gradient selon chaque token d'entrée
        
        d=self.qk_norml_params.shape[-1]
        M=Y_final.shape[0]
        pos = jnp.arange(M)[:, None]
        freqs = 10000.0 ** (-2.0 * jnp.arange(d // 2)[None, :] / d)
        angles = pos * freqs
        Wrot = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1).reshape(M, d)

        hY = err_grad @ jnp.transpose(self.out_matrix)
        houtmatrix = jnp.transpose(Y_final) @ err_grad
        def step_fn(carry, x):
            params, history = x
            S=self.VJPLayer(carry, params, history, Wrot)
            return S[0], S[1]

        _, Lgrad = jax.lax.scan(step_fn, init=hY, xs=((self.Trans_params, self.SwiGLU_params, self.qk_norml_params, self.rmsnorm_params), history), reverse=True)

        return houtmatrix, Lgrad


def AttentionHeadQGAfused(X, LWq, LWk, LWv, LWo, Wrot, Lgq, Lgk, Mask, c=30):
    Hq=LWq.shape[0]
    Hkv=LWk.shape[0]

    RMSnormFam = jax.vmap(RMSNorm, in_axes=(0, None))
    RMSnormFamdouble = jax.vmap(RMSnormFam, in_axes=(0, 0))

    LQtild0=X@LWq
    LKtild0=X@LWk

    LQtild = RMSnormFamdouble(LQtild0, Lgq)
    LKtild = RMSnormFamdouble(LKtild0, Lgk)

    Softmaxline = jax.vmap(Softmax)
    RoPEfam = jax.vmap(RoPE)
    
    LQ = jax.vmap(RoPEfam, in_axes=(0, None))(LQtild, Wrot)
    LK = jax.vmap(RoPEfam, in_axes=(0, None))(LKtild, Wrot)

    LV = X @ LWv
    S = LQ @ jnp.transpose(LK) / jnp.sqrt(LQ.shape[-1])
    L = c * jnp.tanh(S / c) + Mask
    #Z = Softmaxline(L) @ V
    #Y = Z @ Wo
    return None #Y