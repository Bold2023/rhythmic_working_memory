"""Full-state C6 dynamics, PC trajectories, return maps and perturbations."""
import numpy as np
import pandas as pd
from scipy import linalg, signal
import torch
from behavior import OUT, trial_flags
from network import ROOT, load, initial

FS = 100
AMPLITUDE_FLOOR = 1e-6
RETURN_TOL = .05


class Dynamics:
    """Evolve (h, x, u) without noise while holding the waiting cue at 4."""
    def __init__(self,t):
        p,w = t.p,t.w
        self.n = p['hidden_size']
        self.dim = 3*self.n
        self.dt = p['time_step']/1000
        self.alpha = t.alpha.numpy().astype(float).ravel()
        self.w = t.recurrent.numpy().astype(float)
        self.U,self.ad,self.af = (p[k].numpy().astype(float).ravel() for k in ('U','alpha_std','alpha_stf'))
        cue = np.zeros(p['input_size'])
        cue[-1] = 4.
        self.drive = cue@w['input2h.weight'].numpy()+w['input2h.bias'].numpy()+w['h2h.bias'].numpy()
        assert self.n==100 and self.dt==.01 and not p['delay_tonic_current']

    def parts(self,state):
        h,x,u = np.split(state,3,axis=-1)
        xr = x+self.ad*(1-x)-self.dt*u*x*h
        ur = u+self.af*(self.U-u)+self.dt*self.U*(1-u)*h
        xn,un = np.clip(xr,0,1),np.clip(ur,0,1)
        current = self.drive+(h*xn*un)@self.w
        pre = (1-self.alpha)*h+self.alpha*current
        return h,x,u,xr,ur,xn,un,pre

    def step(self,state):
        *_,xn,un,pre = self.parts(state)
        return np.concatenate((np.maximum(pre,0),xn,un),axis=-1)

    def jacobian(self,state):
        h,x,u,xr,ur,xn,un,pre = self.parts(state)
        n = self.n
        gain = (pre>0).astype(float)
        A = (gain*self.alpha)[:,None]*self.w.T
        leak = np.diag(gain*(1-self.alpha))
        gx = ((xr>=0)&(xr<=1)).astype(float)
        gu = ((ur>=0)&(ur<=1)).astype(float)
        xh,xx,xu = gx*(-self.dt*u*x),gx*(1-self.ad-self.dt*u*h),gx*(-self.dt*x*h)
        uh,uu = gu*self.dt*self.U*(1-u),gu*(1-self.af-self.dt*self.U*h)
        qh,qx,qu = xn*un+h*(xh*un+xn*uh),h*xx*un,h*(xu*un+xn*uu)
        j = np.zeros((3*n,3*n))
        j[:n,:n] = A*qh[None,:]+leak
        j[:n,n:2*n],j[:n,2*n:] = A*qx[None,:],A*qu[None,:]
        j[n:2*n,:n],j[n:2*n,n:2*n],j[n:2*n,2*n:] = np.diag(xh),np.diag(xx),np.diag(xu)
        j[2*n:,:n],j[2*n:,2*n:] = np.diag(uh),np.diag(uu)
        return j


def unit(vec):
    return vec/np.linalg.norm(vec)


def outward_direction(z0,tangent,radial_pc,units,basis):
    # Perturb active units only. Keep x and u fixed and remove the tangent component.
    radial = np.zeros_like(z0)
    radial[units] = basis.T@radial_pc
    weights = np.zeros_like(z0)
    weights[units] = z0[units]
    direction = unit(weights*(radial-tangent*((weights*tangent)@radial/((weights*tangent)@tangent))))
    assert abs(direction@tangent)<1e-12 and radial_pc@(direction[units]@basis.T)>0
    return direction


def crossing_events(h,threshold):
    side = h>=threshold
    lo = np.flatnonzero(~side[:-1] & side[1:])
    return lo+(threshold-h[lo])/(h[lo+1]-h[lo])


def span(z, lo, hi):
    return z[lo * FS + 1:hi * FS + 1]


def common_pca(z, lo, hi):
    h = span(z[:, :, :100], lo, hi).reshape(-1, 100)
    center = h.mean(axis=0)
    _, sv, basis = linalg.svd(h - center, full_matrices=False, check_finite=False)
    basis = basis[:2].copy()
    basis *= np.sign(basis[np.arange(2), abs(basis).argmax(axis=1)])[:, None]
    return (np.arange(100), center, basis), sv[:2] ** 2 / (sv @ sv)


def return_lag(states):
    """Find the first return using the full-state RMS distance averaged over phase."""
    z = states - states.mean(axis=0)
    squared = np.einsum('ij,ij->i', z, z)
    if squared.mean() < AMPLITUDE_FLOOR ** 2:
        return None
    ac = signal.fftconvolve(z, z[::-1], axes=0)[len(z) - 1:].sum(axis=1)
    cumsum = np.r_[0., np.cumsum(squared)]
    lags = np.arange(1, len(z) // 2 + 1)
    err2 = (cumsum[-1 - lags] + cumsum[-1] - cumsum[lags] - 2 * ac[lags]) / (len(z) - lags)
    errors = np.sqrt(np.maximum(err2, 0) / squared.mean())
    minima = signal.find_peaks(-errors)[0]
    good = minima[errors[minima] < RETURN_TOL]
    return int(lags[good[0]]) if len(good) else None


def rms_radius(z):
    return np.sqrt(np.mean(np.sum((z - z.mean(axis=0)) ** 2, axis=1)))


def _window_cycle(z, lag):
    """Interpolate rising crossings, then locate the cycle on the simulation grid."""
    early = span(z[:,:100],10,30)
    phase = 2*np.pi*np.arange(len(early))/lag
    score = abs(np.exp(-1j*phase)@signal.detrend(early,axis=0))
    markers = np.argsort(-score,kind='stable')
    for marker in markers:
        threshold = np.median(span(z[:,marker],10,20))
        peaks = crossing_events(z[:,marker],threshold)
        starts,ends = peaks[:-1],peaks[1:]
        ok = (starts>=20*FS)&(ends<=30*FS)&(abs((ends-starts)-lag)<=1.5)
        for i in np.flatnonzero(ok)[::-1]:
            a,b = int(np.ceil(starts[i])),int(np.ceil(ends[i]))
            if np.linalg.norm(z[b]-z[a])/rms_radius(z[a:b]) < RETURN_TOL:
                return a,b-a,(ends[i]-starts[i])/FS


def reference_cycle(z, model):
    lag = return_lag(span(z,100,120))
    early = return_lag(span(z,10,30))
    if lag is None:
        raise ValueError(f'No late recurrence for {model}')
    shifts = [0,60,70] if early is not None and abs(early-lag)<=1 else [60,70]
    for shift in shifts:
        result = _window_cycle(z[shift*FS:],lag)
        if result is not None:
            a,n,period = result
            return a+shift*FS,n,period
    raise ValueError(f'No resolved cycle for {model}')


def product(dyn, states):
    matrix = np.eye(dyn.dim)
    for state in states:
        matrix = dyn.jacobian(state) @ matrix
    return matrix


def spectrum(matrix, tangent):
    roots, vectors = linalg.eig(matrix, check_finite=False)
    ix = np.argsort(-abs(roots), kind='stable')
    roots = roots[ix]
    values = dict(lead_real=roots[0].real, angle_deg=None)
    modulus_gap = abs(roots[0]) - abs(roots[1])
    if abs(roots[0].imag) < 1e-10 and modulus_gap > 1e-6:
        lead = unit(vectors[:, ix[0]].real)
        np.testing.assert_allclose(matrix @ lead, roots[0].real * lead, atol=2e-10, rtol=0)
        projection = lead @ tangent
        values['angle_deg'] = np.degrees(np.arctan2(np.linalg.norm(lead - projection * tangent), abs(projection)))
    return roots, values


def all_phases(dyn, z, a, steps):
    """Combine Jacobian products before and after each phase to span one cycle."""
    suffix = np.empty((steps + 1, dyn.dim, dyn.dim))
    suffix[-1] = np.eye(dyn.dim)
    for k in range(steps - 1, -1, -1):
        suffix[k] = suffix[k + 1] @ dyn.jacobian(z[a + k])
    prefix = np.eye(dyn.dim)
    rows = []
    for k in range(steps + 1):
        tangent = unit(z[a + k + 1] - z[a + k - 1])
        _, stats = spectrum(prefix @ suffix[k], tangent)
        rows.append(dict(offset=k, phase=k / steps, **stats))
        if k < steps:
            prefix = dyn.jacobian(z[a + steps + k]) @ prefix
    resolved = [row for row in rows[:-1] if row['angle_deg'] is not None]
    if resolved:
        peak = max(resolved, key=lambda row: row['angle_deg'])
        k = peak['offset']
        tangent = unit(z[a + k + 1] - z[a + k - 1])
        _, direct = spectrum(product(dyn, z[a + k:a + k + steps]), tangent)
        np.testing.assert_allclose([peak['lead_real'], peak['angle_deg']],
                                   [direct['lead_real'], direct['angle_deg']], atol=2e-8, rtol=0)
    return rows


def kick_geometry(z, start, steps, plane):
    units, _, basis = plane
    orbit = z[start:start + steps]
    radius = rms_radius(orbit)
    tangent = unit(z[start + 1] - z[start - 1])
    radial_pc = (z[start, units] - orbit[:, units].mean(axis=0)) @ basis.T
    normal = outward_direction(z[start], tangent, radial_pc, units, basis)
    return radius, tangent, normal


def feasible(dyn, state):
    return bool(np.all(state >= 0) and np.all(state[dyn.n:] <= 1))


def kicks(dyn,z,start,steps,plane):
    units,center,basis = plane
    r,tangent,outward = kick_geometry(z,start,steps,plane)
    trajectory = np.empty((steps+1,3,dyn.dim))
    trajectory[0] = [z[start],z[start]+.3*r*tangent,z[start]+.3*r*outward]
    assert all(feasible(dyn,s) for s in trajectory[0])
    for j in range(steps):
        trajectory[j+1] = dyn.step(trajectory[j])
    np.testing.assert_allclose(trajectory[:,0],z[start:start+len(trajectory)],atol=2e-9,rtol=0)
    return (trajectory[:,:,units]-center)@basis.T


def simulate(model,ioi,device,example):
    t = load(model,ioi,'cpu')
    dyn = Dynamics(t)
    # Only the example needs a second orbit starting at the sample offset.
    z = np.empty((120*FS+1,2 if example else 1,dyn.dim))
    z[0,0] = torch.cat(initial(t,1),dim=1)[0].numpy()
    if example:
        z[0,1] = trial_flags(load(model,ioi,device),capture_entry=True)
    for j in range(1,len(z)):
        z[j] = dyn.step(z[j-1])
    return dyn,z


def main(device):
    model = 'C6_IOI450_1'
    rows = []
    for row in pd.read_csv(ROOT/'data/models.csv').itertuples():
        example = row.model==model
        system,states = simulate(row.model,row.ioi,device,example)
        a,n,fix = reference_cycle(states[:,0],row.model)
        rows.append((row.model,row.ioi,fix))
        if example:
            dyn,z = system,states
            cycles = [(a,n),reference_cycle(z[:,1],model)[:2]]
    freq = pd.DataFrame(rows,columns=['model','ioi_ms','fixation_period_s'])
    freq.to_csv(OUT/'frequencies.csv',index=False,float_format='%.10g')
    plane,variance = common_pca(z,10,20)
    units,center,basis = plane
    np.savez_compressed(OUT/'pca_plane.npz',model=model,pc_variance=variance,
                        steps=np.int32(cycles[0][1]),pca_units=units.astype('i4'),
                        pca_center=center,pca_basis=basis)
    windows = np.asarray([[20,25],[117,120]],dtype=np.int32)
    arrays = dict(model=model,ioi_ms=np.int64(450),windows_s=windows)
    for period,(lo,hi) in zip(['early','late'],windows):
        arrays['h_'+period] = span(z[:,:,:dyn.n],lo,hi).astype('f4')
        arrays['pc1_'+period] = (z[lo*FS:hi*FS+1,:,units]-center)@basis[0]
    for j,name in enumerate(['fixation','delay']):
        a,n = cycles[j]
        state = z[:,j]
        arrays[name+'_roots'],_ = spectrum(product(dyn,state[a:a+n]),unit(state[a+1]-state[a-1]))
    # Use the first delay phase that allows both perturbations at 30% of the
    # orbit radius without clipping.
    phases = all_phases(dyn,state,a,n)
    arrays['phase'] = np.array([p['phase'] for p in phases])
    arrays['angle_deg'] = np.array([p['angle_deg'] for p in phases],dtype=float)
    for offset in range(n):
        r,v1,v2 = kick_geometry(state,a+offset,n,plane)
        if all(feasible(dyn,state[a+offset]+.3*r*v) for v in (v1,v2)):
            break
    else:
        raise ValueError('No feasible kick phase')
    arrays['overlay'] = np.stack([kicks(dyn,z[:,j],start+offset,length,plane)
                                  for j,(start,length) in enumerate(cycles)])
    arrays['kick_phase'] = offset/n
    np.savez_compressed(OUT/'oscillation.npz',**arrays)
    print('Dynamics:',model,cycles,'perturbation offset',offset,flush=True)
