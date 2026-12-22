import numpy as np
from scipy.linalg import expm
from scipy.special import log_softmax
from design import pack, response, rotate, features
from train import forward


def test():
    rng = np.random.default_rng(17)
    p = [rng.normal(scale=.05,size=s) for s in ((256,784),256,(256,256),256,(10,256),10)]
    x,y = rng.normal(size=(16,784)), rng.integers(10,size=16)
    for i,k in ((0,48),(2,32)):
        Q = np.linalg.qr(rng.normal(size=(256,k)))[0]
        z = features(p,i,x)
        def loss(q):
            a = list(p)
            a[i] = q @ (q.T @ p[i])
            return -log_softmax(forward(a,x)[2],axis=1)[np.arange(len(y)),y].mean()
        B = response(p,i,z,Q,y)
        K = B @ Q.T - Q @ B.T
        h=1e-5
        slope=(loss(expm(h*K)@Q)-loss(expm(-h*K)@Q))/(2*h)
        np.testing.assert_allclose(slope,2*np.sum(B**2),atol=1e-8)
        q=rotate(Q,B,1e-4)
        assert loss(q) < loss(Q)
        R=q.T@p[i]
        rows, coef, order=pack(q,R)
        np.testing.assert_allclose(np.vstack((rows, coef @ rows))[order],q @ R,atol=1e-11)
        print('FC',i//2+1,'passed slope, descent, packing')


if __name__ == '__main__':
    test()
