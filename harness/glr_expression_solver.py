"""GLR landmarks -> GNM expression coefficients solver.

Model: landmark vertices V(c) = T + E c (template + expression basis
at the 729 GLR landmark vertex indices; identity fixed at mean).
Observation: 2D GLR landmarks y with per-point variances.
Fit: alternating least squares over (a) 2D similarity transform
(scale/rotation/translation, weak-perspective approximation) and
(b) expression coefficients c with ridge prior, tongue/iris dims
locked. Weights = 1/(variance+eps), normalized.
"""
import json, pathlib
import numpy as np

ROOT = pathlib.Path('/home/hatch/workspace/mimic-harness')

class GlrExpressionSolver:
    def __init__(self, ridge=30.0):
        z = np.load(ROOT/'glr/gnm_head.npz')
        meta = json.load(open(ROOT/'glr/metadata.json'))
        idx = np.array(meta['signatures'][0]['tasks'][0]['landmarks']['landmark_indices'])
        self.template = z['template_vertex_positions'][idx][:, :2].astype(np.float64)
        self.template[:,1] *= -1  # model y-up -> image y-down
        basis = z['expression_basis'][:, idx, :2].astype(np.float64)
        basis[:,:,1] *= -1
        self.names = [str(n) for n in z['expression_names']]
        # Lock tongue/iris dims (unobservable from camera landmarks).
        self.free = np.array([not (n.startswith('tongue') or 'iris' in n or 'pupil' in n)
                              for n in self.names])
        self.basis = basis[self.free]  # (F,729,2)
        self.ridge = ridge
        # Precompute Gram for ridge solve: A^T W A depends on weights;
        # unweighted Gram cached, weighted solve done per frame.
        self._A = self.basis.transpose(1,2,0).reshape(-1, self.basis.shape[0])  # (1458,F)
        # Precomputed ridge Cholesky (unweighted Gram); per-frame
        # variance weights enter only the right-hand side.
        G = self._A.T@self._A + ridge*np.eye(self._A.shape[1])
        self._chol = np.linalg.cholesky(G)

    def solve(self, landmarks_px, variances, iters=4):
        """landmarks_px (729,2) in 448px ROI coords. Returns (coeffs383, reproj_px_mean)."""
        y = landmarks_px.astype(np.float64)
        w = 1.0/(variances.flatten().astype(np.float64)+1.0)
        w = w/w.mean()
        w2 = np.repeat(w,2)
        c = np.zeros(self.basis.shape[0])
        # similarity transform params: [a,b,tx,ty], x' = a x - b y + tx
        T = np.array([800.0,0.0,224.0,224.0])
        for _ in range(iters):
            V = self.template + np.tensordot(c, self.basis, axes=1)  # (729,2)
            # solve similarity: y ~= [x -y 1 0; y x 0 1] T
            M = np.zeros((729*2,4))
            M[0::2]=np.stack([V[:,0],-V[:,1],np.ones(729),np.zeros(729)],axis=1)
            M[1::2]=np.stack([V[:,1],V[:,0],np.zeros(729),np.ones(729)],axis=1)
            Mw = M*np.sqrt(w2)[:,None]
            T,_res,_,_ = np.linalg.lstsq(Mw, y.reshape(-1)*np.sqrt(w2), rcond=None)
            a,b,tx,ty = T
            # residual in model space: y_model = R^-1 (y-t); basis rotated by R
            R = np.array([[a,-b],[b,a]])
            scale2 = a*a+b*b
            y_model = (y-np.array([tx,ty])) @ R / scale2  # (729,2)
            resid = (y_model-self.template).reshape(-1)
            rhs = self._A.T@(resid*w2)
            c = np.linalg.solve(self._chol.T, np.linalg.solve(self._chol, rhs))
        V = self.template + np.tensordot(c, self.basis, axes=1)
        a,b,tx,ty = T
        proj = np.stack([a*V[:,0]-b*V[:,1]+tx, b*V[:,0]+a*V[:,1]+ty],axis=1)
        reproj = float(np.linalg.norm(proj-y,axis=1).mean())
        full = np.zeros(383); full[self.free]=c
        return full, reproj
