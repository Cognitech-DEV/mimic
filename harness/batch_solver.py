"""Batched ALS solver over a clip's frames (same math as FastSolver)."""
import numpy as np
from fast_solver import FastSolver
class BatchSolver(FastSolver):
    def solve_batch(self, lm, var, iters=2, warm=False):
        # lm (N,729,2) var (N,729,1)
        y=lm.astype(np.float64); N=len(y)
        w=1.0/(var.reshape(N,-1).astype(np.float64)+1.0); w=w/w.mean(1,keepdims=True)
        basis=self.basis  # (F,729,2)
        F=basis.shape[0]
        B=basis.reshape(F,-1)  # (F,1458)
        c=np.zeros((N,F))
        T=np.tile(np.array([800.,0,224,224]),(N,1))
        for it in range(iters):
            V=self.template[None]+np.einsum('nf,fij->nij',c,basis)
            vx,vy=V[:,:,0],V[:,:,1]; yx,yy=y[:,:,0],y[:,:,1]
            S=w.sum(1); Svx=(w*vx).sum(1); Svy=(w*vy).sum(1)
            Svv=(w*(vx*vx+vy*vy)).sum(1)
            M=np.zeros((N,4,4))
            M[:,0,0]=Svv; M[:,1,1]=Svv; M[:,0,2]=Svx; M[:,0,3]=Svy
            M[:,1,2]=-Svy; M[:,1,3]=Svx; M[:,2,0]=Svx; M[:,2,1]=-Svy
            M[:,2,2]=S; M[:,3,0]=Svy; M[:,3,1]=Svx; M[:,3,3]=S
            rhs=np.stack([(w*(vx*yx+vy*yy)).sum(1),(w*(vx*yy-vy*yx)).sum(1),
                          (w*yx).sum(1),(w*yy).sum(1)],axis=1)
            T=np.linalg.solve(M,rhs[:,:,None])[:,:,0]
            a,b,tx,ty=T[:,0],T[:,1],T[:,2],T[:,3]
            scale2=a*a+b*b
            dx=y[:,:,0]-tx[:,None]; dy=y[:,:,1]-ty[:,None]
            ymx=(dx*a[:,None]+dy*b[:,None])/scale2[:,None]
            ymy=(-dx*b[:,None]+dy*a[:,None])/scale2[:,None]
            resid=np.stack([ymx-self.template[None,:,0],ymy-self.template[None,:,1]],axis=2).reshape(N,-1)
            w2=np.repeat(w,2,axis=1)
            rhs2=(resid*w2)@self._A
            # chol solve: G c = rhs2.T
            z=np.linalg.solve(self._chol,rhs2.T)
            c=np.linalg.solve(self._chol.T,z).T
        V=self.template[None]+np.einsum('nf,fij->nij',c,basis)
        a,b,tx,ty=T[:,0],T[:,1],T[:,2],T[:,3]
        proj=np.stack([a[:,None]*V[:,:,0]-b[:,None]*V[:,:,1]+tx[:,None],
                       b[:,None]*V[:,:,0]+a[:,None]*V[:,:,1]+ty[:,None]],axis=2)
        reproj=np.linalg.norm(proj-y,axis=2).mean(1)
        full=np.zeros((N,383)); full[:,self.free]=c
        return full,reproj
