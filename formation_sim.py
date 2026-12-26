"""Attitude formation control on TSO(3)^N -- Butcher & Mathavaraj (2025), J. Astronaut. Sci. 72:5,
doi:10.1007/s40295-025-00482-x.  Every number in RING4 is transcribed from pp. 8-9 of the paper.

Dynamics  Eq.(16):  Rdot_i = R_i w_i^x ,  J_i wdot_i = -w_i^x J_i w_i + tau_i
Reshaping Eq.(19):  psi(R) = sum_n b_n h(R^n) = sum_n b_n sin(n theta) e,  h(R)=vec(R-R^T)/2  (Eq.12)
Control   Eq.(20):  tau_i = -kp sum a_ij psi(Rbar_ij^T R_j^T R_i) - kd sum a_ij (w_i - R_i^T R_j w_j) - k_i w_i
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation as Rot

def ring(N):
    A = np.zeros((N, N))
    for i in range(N): A[i, (i+1) % N] = A[(i+1) % N, i] = 1.0
    return A

X90 = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])            # Eq.(27)
RING4 = dict(
    name="ring4_base",
    J=np.array([[15.92,12.54,17.03],[3.75,1.34,3.66],[14.75,20.04,12.15],[6.79,13.67,10.71]]),  # Eq.(24) kg m^2
    theta0=np.array([[.15,.30,.45],[3.14,2.24,.45],[-.30,.60,-.15],[.30,2.09,.15]]),            # Eq.(25) rad
    w0=np.array([[0,0,.1],[.2,.3,0],[.1,0,0],[.2,0,.1]]),                                       # Eq.(26) rad/s
    A=ring(4),                                                                                  # Fig.1a
    Rbar={(0,1):X90,(1,2):X90,(2,3):X90,(3,0):X90},                                             # Eq.(27)
    kp=1., kd=3., k=np.array([3.,0,0,0]), b=[1.0], T=100.)                                      # p.9, Base Case

# DIAGNOSTIC ONLY, not a value printed in the paper: Fig. 2a shows agent 1 starting near 90 deg, but Eq.(25) gives 32 deg.
# Changing the first component 0.15 -> 1.50 gives 91 deg.
RING4_ALT = dict(RING4, name="ring4_base_theta1_guess", theta0=np.vstack([[1.50,.30,.45], RING4["theta0"][1:]]))

def vec(M): return np.array([M[2,1]-M[1,2], M[0,2]-M[2,0], M[1,0]-M[0,1]]) / 2   # h(M), Eq.(12)
def psi(R, b):
    out, P = np.zeros(3), np.eye(3)
    for bn in b: P = P @ R; out += bn*vec(P)
    return out
def pra(R): return np.degrees(np.arctan2(np.linalg.norm(vec(R)), (np.trace(R)-1)/2))

def full_rbar(c):
    N = len(c["J"]); Rb = np.tile(np.eye(3), (N, N, 1, 1))
    for (i, j), M in c["Rbar"].items(): Rb[i, j] = M; Rb[j, i] = M.T   # Rbar_ji = Rbar_ij^T
    return Rb

def torque(R, w, c, Rb):
    N = len(w); tau = np.zeros((N, 3))
    for i in range(N):
        for j in np.flatnonzero(c["A"][i]):
            Rji = R[j].T @ R[i]
            tau[i] -= c["A"][i,j]*(c["kp"]*psi(Rb[i,j].T @ Rji, c["b"]) + c["kd"]*(w[i] - Rji.T @ w[j]))
        tau[i] -= c["k"][i]*w[i]
    return tau

def simulate(c, dt=0.05):
    N, Rb = len(c["J"]), full_rbar(c)
    def f(t, y):                       # unit quaternion used only as an integration container for R
        q = y[:4*N].reshape(N,4); w = y[4*N:].reshape(N,3)
        R = Rot.from_quat(q).as_matrix(); tau = torque(R, w, c, Rb)
        qv, qs = q[:,:3], q[:,3:]
        dq = .5*np.hstack([qs*w + np.cross(qv, w), -np.sum(qv*w,1,keepdims=True)])
        dw = (tau - np.cross(w, c["J"]*w))/c["J"]
        return np.r_[dq.ravel(), dw.ravel()]
    t = np.linspace(0, c["T"], round(c["T"]/dt)+1)
    y0 = np.r_[Rot.from_rotvec(c["theta0"]).as_quat().ravel(), c["w0"].ravel()]
    s = solve_ivp(f, (0, c["T"]), y0, t_eval=t, rtol=1e-10, atol=1e-12, method="DOP853")
    assert s.success, s.message
    q = s.y[:4*N].T.reshape(-1,N,4); q /= np.linalg.norm(q,axis=2,keepdims=True)
    w = s.y[4*N:].T.reshape(-1,N,3)
    R = np.array([Rot.from_quat(x).as_matrix() for x in q])
    tau = np.array([torque(R[k], w[k], c, Rb) for k in range(len(t))])
    edges = list(c["Rbar"])
    rel = np.array([[pra(R[k,j].T @ R[k,i]) for i,j in edges] for k in range(len(t))])
    err = np.array([[pra(Rb[i,j].T @ R[k,j].T @ R[k,i]) for i,j in edges] for k in range(len(t))])
    V = np.zeros(len(t))                                                   # Eq.(17)
    for k in range(len(t)):
        for i,j in edges:
            E = Rb[i,j].T @ R[k,j].T @ R[k,i]; P = np.eye(3)
            for n,bn in enumerate(c["b"],1): P = P@E; V[k] += c["kp"]/2*c["A"][i,j]*bn/n*(3-np.trace(P))
        V[k] += .5*np.sum(c["J"]*w[k]**2)
    return dict(t=t, q=q, R=R, w=w, tau=tau, rel=rel, err=err, V=V, edges=edges,
                abs=np.array([[pra(R[k,i]) for i in range(N)] for k in range(len(t))]))

def save(o, c, d):
    d.mkdir(parents=True, exist_ok=True); N=len(c["J"]); n=c["name"]
    E=[f"{i+1}{j+1}" for i,j in o["edges"]]
    cols=["t_s"]+[f"q{x}_{i+1}" for i in range(N) for x in "xyzw"]+[f"w{x}_{i+1}_rad_s" for i in range(N) for x in "xyz"]\
        +[f"tau{x}_{i+1}_Nm" for i in range(N) for x in "xyz"]+[f"pra_{i+1}_deg" for i in range(N)]\
        +[f"relpra_{e}_deg" for e in E]+[f"formerr_{e}_deg" for e in E]+["V"]
    T=len(o["t"]); D=np.column_stack([o["t"]]+[o[k].reshape(T,-1) for k in ("q","w","tau","abs","rel","err")]+[o["V"]])
    np.savetxt(d/f"{n}.csv", D, delimiter=",", header=",".join(cols), comments="", fmt="%.8g")
    (d/f"{n}.json").write_text(json.dumps(dict(source="Simulation of Butcher & Mathavaraj (2025) doi:10.1007/s40295-025-00482-x; not flight data",
        N=N, edges=[[i+1,j+1] for i,j in o["edges"]], kp=c["kp"], kd=c["kd"], k=c["k"].tolist(), b=list(c["b"]), J_kg_m2=c["J"].tolist(),
        t_s=o["t"].tolist(), quat_xyzw_body_to_inertial=np.round(o["q"],8).tolist(), omega_rad_s=np.round(o["w"],8).tolist(),
        torque_Nm=np.round(o["tau"],8).tolist(), formation_error_deg=np.round(o["err"],6).tolist())))

def plot(o, c, d):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, ax = plt.subplots(2, 3, figsize=(15, 8)); t=o["t"]; N=len(c["J"])
    P=[("abs","PRA (deg)","(a) PRAs of absolute attitudes",(0,180)),("rel","Relative PRA (deg)","(b) PRAs of relative attitudes",(0,180)),
       ("w","|omega| (rad/s)","(c) Norms of angular velocities",(0,.5)),(None,"R12 entries","(d) Direction cosines of R12",(-1,1)),
       ("tau","|tau| (N m)","(e) Commanded torques",(0,4.5)),("err","Formation error (deg)","Formation error (not in paper's Fig. 2)",(0,180))]
    for a,(k,yl,ti,lim) in zip(ax.flat,P):
        if k is None:
            i,j=o["edges"][0]; r=np.einsum("tba,tbc->tac",o["R"][:,j],o["R"][:,i])
            for p,q in((0,0),(1,2),(2,1)): a.plot(t,r[:,p,q],label=f"DCM ({p+1},{q+1})")
        else:
            y=np.linalg.norm(o[k],axis=2) if o[k].ndim==3 else o[k]
            for m in range(y.shape[1]): a.plot(t,y[:,m],label=f"Agent {m+1}" if k in("abs","w","tau") else "Pair %d%d"%tuple(x+1 for x in o["edges"][m]))
        a.set(xlabel="Time (s)",ylabel=yl,title=ti,ylim=lim,xlim=(0,c["T"])); a.legend(fontsize=8); a.grid(alpha=.3)
    f.suptitle("4-agent ring, Base Case, simulated from Butcher & Mathavaraj (2025) - "+("DIAGNOSTIC: agent 1 start guessed as [1.50 .30 .45]" if "guess" in c["name"] else "all inputs as printed"))
    f.tight_layout(); f.savefig(d/f"{c['name']}_fig2.png",dpi=130)

if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("--out",default="results"); d=Path(a.parse_args().out)
    for c in (RING4, RING4_ALT):
      print("\n==",c["name"]); o=simulate(c); save(o,c,d); plot(o,c,d)
      wn=np.linalg.norm(o["w"],axis=2); tn=np.linalg.norm(o["tau"],axis=2); t=o["t"]
      print("abs PRA t=0  ",o["abs"][0].round(1)); print("abs PRA t=100",o["abs"][-1].round(1))
      print("rel PRA t=0  ",o["rel"][0].round(1),"t=100",o["rel"][-1].round(3)); print("rel PRA min",o["rel"].min(0).round(1))
      print("formation err t=0",o["err"][0].round(1),"t=100",o["err"][-1])
      print("peak |w|",wn.max(0).round(3)," peak |tau|",tn.max(0).round(2)," |w|(100)",wn[-1])
      m=o["err"].max(1)
      for tol in(5,1,.1): print(f"max formation err stays < {tol} deg after t={t[np.flatnonzero(m>=tol)[-1]+1]:.2f}s")
      print("max V increase per step",np.diff(o["V"]).max()," max |R^TR-I|",np.abs(np.einsum('tnba,tnbc->tnac',o['R'],o['R'])-np.eye(3)).max())
