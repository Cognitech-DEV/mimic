"""Solver variants for E3: closed-form similarity (equivalent ALS),
warm start, reduced basis. Baseline = GlrExpressionSolver iters=4."""
import numpy as np
from glr_expression_solver import GlrExpressionSolver

class FastSolver(GlrExpressionSolver):
    def __init__(self, ridge=30.0, basis_dims=None):
        super().__init__(ridge)
        if basis_dims is not None:
            # keep top-variance dims determined externally via set_dims
            pass
    def set_dims(self, keep_idx):
        """keep_idx: indices into free dims to retain."""
        self.keep=keep_idx
        A=self._A[:,keep_idx]
        self._A_red=A
        G=A.T@A+self.ridge*np.eye(len(keep_idx))
        self._chol_red=np.linalg.cholesky(G)
        self.basis_red=self.basis[keep_idx]
    def solve_fast(self, landmarks_px, variances, iters=4, c0=None, T0=None, reduced=False):
        y=landmarks_px.astype(np.float64)
        w=1.0/(variances.flatten().astype(np.float64)+1.0); w=w/w.mean()
        basis=self.basis_red if reduced else self.basis
        A=self._A_red if reduced else self._A
        chol=self._chol_red if reduced else self._chol
        nf=basis.shape[0]
        c=np.zeros(nf) if c0 is None else c0.copy()
        T=np.array([800.0,0.0,224.0,224.0]) if T0 is None else T0.copy()
        sw=np.sqrt(w)
        for _ in range(iters):
            V=self.template+np.tensordot(c,basis,axes=1)
            # weighted similarity closed form: y ~= a*Vx-b*Vy+tx, b*Vx+a*Vy+ty
            # normal equations 4x4
            vx,vy=V[:,0],V[:,1]; yx,yy=y[:,0],y[:,1]
            S=w.sum(); Svx=(w*vx).sum(); Svy=(w*vy).sum()
            Svv=(w*(vx*vx+vy*vy)).sum()
            # unknowns a,b,tx,ty
            M=np.array([[Svv,0,Svx,Svy],[0,Svv,-Svy,Svx],[Svx,-Svy,S,0],[Svy,Svx,0,S]])
            rhs=np.array([(w*(vx*yx+vy*yy)).sum(),(w*(vx*yy-vy*yx)).sum(),(w*yx).sum(),(w*yy).sum()])
            T=np.linalg.solve(M,rhs)
            a,b,tx,ty=T
            R=np.array([[a,-b],[b,a]]); scale2=a*a+b*b
            y_model=(y-np.array([tx,ty]))@R/scale2
            resid=(y_model-self.template).reshape(-1)
            w2=np.repeat(w,2)
            rhs2=A.T@(resid*w2)
            c=np.linalg.solve(chol.T,np.linalg.solve(chol,rhs2))
        V=self.template+np.tensordot(c,basis,axes=1)
        a,b,tx,ty=T
        proj=np.stack([a*V[:,0]-b*V[:,1]+tx,b*V[:,0]+a*V[:,1]+ty],axis=1)
        reproj=float(np.linalg.norm(proj-y,axis=1).mean())
        full=np.zeros(383)
        if reduced:
            tmp=np.zeros(self.basis.shape[0]); tmp[self.keep]=c; full[self.free]=tmp
        else:
            full[self.free]=c
        return full,reproj,c,T
