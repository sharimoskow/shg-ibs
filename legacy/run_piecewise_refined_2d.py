"""Genuine two-grid piecewise-constant SHG inversion.

Nonlinear data are generated on a fine grid and transferred to coarse detector
locations.  The grids have coprime interval counts and the coefficient is
sampled independently on each. All Born operators and inverse-series terms use
only the coarse model.
"""
from pathlib import Path
import argparse
import csv
import numpy as np
from shg_ibs import (
    SquareExperiment,
    SquareSHG,
    filtered_pseudoinverse,
    inverse_born_2d,
    validate_nonaligned_grids,
)
from run_refined_2d import panel


def continuum_safe_frequencies(count=10, lower=.75, upper=10.5, gap=.22):
    """Frequencies separated from the unit-square Neumann spectrum at k and 2k."""
    max_mode=int(np.ceil(2*upper/np.pi))+1
    spectrum=sorted({np.pi*np.sqrt(p*p+q*q)
                     for p in range(max_mode+1) for q in range(max_mode+1)})
    accepted=[]
    for k in np.linspace(lower,upper,800):
        if min(abs(k-lam) for lam in spectrum)>gap and min(abs(2*k-lam) for lam in spectrum)>gap:
            accepted.append(float(k))
    if len(accepted)<count: raise RuntimeError('not enough continuum-safe frequencies')
    return [accepted[j] for j in np.linspace(0,len(accepted)-1,count,dtype=int)]


def localized_flux(n, side, center, width=.10, source_scale=5e-5):
    """A unit-integral Gaussian approximation to a boundary delta source."""
    s=np.linspace(0,1,n)
    bump=np.exp(-.5*((s-center)/width)**2)
    bump/=np.trapz(bump,s)
    edges=[np.zeros(n,complex) for _ in range(4)]
    edges[side]=source_scale*bump
    return tuple(edges)


def source_specs(frequencies, centers=(.2,.5,.8)):
    """Twelve boundary source locations (three on each side) per frequency."""
    return [(float(k),side,float(center)) for k in frequencies
            for side in range(4) for center in centers]


def make_experiment(n=19, source_scale=5e-5, frequencies=None, width=.10,
                    centers=(.2,.5,.8)):
    frequencies=continuum_safe_frequencies() if frequencies is None else list(frequencies)
    specs=source_specs(frequencies,centers)
    models={k:SquareSHG(n,k) for k in frequencies}
    acquisitions=[(models[k],localized_flux(n,side,center,width,source_scale))
                  for k,side,center in specs]
    ex=SquareExperiment(acquisitions)
    ex.source_specs=specs
    ex.source_width=width
    return ex


def target_on_grid(n, disk_contrast=10., box_contrast=-6.):
    x=np.linspace(0,1,n)[1:-1]; xx,yy=np.meshgrid(x,x)
    disk=(xx-.34)**2+(yy-.42)**2 <= .15**2
    box=(np.abs(xx-.70)<=.11) & (np.abs(yy-.66)<=.14)
    z=np.zeros_like(xx); z[disk]=disk_contrast; z[box]=box_contrast
    return z


def transfer_periodic_boundary(values, n_fine, n_coarse):
    """Interpolate a fine uniform perimeter trace to coarse detector nodes."""
    nf=4*(n_fine-1); nc=4*(n_coarse-1)
    values=np.asarray(values)
    if values.size != nf: raise ValueError('unexpected fine boundary length')
    sf=np.arange(nf)/nf; sc=np.arange(nc)/nc
    xp=np.r_[sf,1.0]; yp=np.r_[values,values[0]]
    return np.interp(sc,xp,yp.real)+1j*np.interp(sc,xp,yp.imag)


def two_grid_data(coarse, fine_n, eta_fine, source_scale):
    """Fine-grid nonlinear data sampled at the coarse observation locations."""
    blocks=[]
    count=len(coarse.acquisitions)
    frequencies=sorted({k for k,_,_ in coarse.source_specs})
    models={k:SquareSHG(fine_n,k) for k in frequencies}
    for j,((cm,_),(k,side,center)) in enumerate(zip(coarse.acquisitions,coarse.source_specs)):
        print(f'fine forward solve {j+1}/{count}, k={k:.4f}, side={side}, s={center:.2f}', flush=True)
        fm=models[k]
        flux=localized_flux(fine_n,side,center,coarse.source_width,source_scale)
        u1,u2=fm.solve(eta_fine,flux); u10,u20=fm.background(flux)
        d1=fm.observe(u1-u10,u2-u20)
        nb=len(fm.boundary)
        blocks.append(np.r_[transfer_periodic_boundary(d1[:nb],fine_n,cm.n),
                            transfer_periodic_boundary(d1[nb:],fine_n,cm.n)])
    return np.concatenate(blocks)


def main():
    parser=argparse.ArgumentParser(
        description=(
            "Reproduce the paper's genuinely nonaligned two-grid "
            "piecewise-constant inverse Born series experiment."
        ))
    parser.add_argument('--disk-contrast',type=float,default=.1)
    parser.add_argument('--box-contrast',type=float,default=.06)
    parser.add_argument('--source-scale',type=float,default=.30)
    parser.add_argument('--cutoff',type=float,default=.015)
    parser.add_argument('--max-frequency',type=float,default=5.9)
    parser.add_argument('--sources-per-side',type=int,default=5)
    parser.add_argument('--inverse-grid',type=int,default=32)
    parser.add_argument('--forward-grid',type=int,default=35)
    parser.add_argument('--output',type=Path,
                        default=Path('output/piecewise_twogrid2d_paper'))
    args=parser.parse_args()
    # The command-line output option keeps different contrast experiments from
    # overwriting one another.
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20260812); gamma=args.source_scale
    coarse_n=args.inverse_grid; fine_n=args.forward_grid
    validate_nonaligned_grids(coarse_n,fine_n)
    print(f'building coarse {coarse_n}x{coarse_n} reconstruction model', flush=True)
    frequencies=continuum_safe_frequencies()
    if args.max_frequency is not None:
        frequencies=[k for k in frequencies if k<=args.max_frequency]
    centers=np.linspace(.1,.9,args.sources_per_side)
    ex=make_experiment(n=coarse_n,source_scale=gamma,frequencies=frequencies,
                       centers=centers)
    disk_contrast=args.disk_contrast; box_contrast=args.box_contrast
    truth=target_on_grid(coarse_n,disk_contrast,box_contrast); eta=truth.reshape(-1)
    eta_fine=target_on_grid(fine_n,disk_contrast,box_contrast).reshape(-1)
    print(f'using {len(ex.source_specs)} localized-source acquisitions at '
          f'{len(set(k for k,_,_ in ex.source_specs))} frequencies', flush=True)
    print('assembling coarse first Born matrix and TSVD', flush=True)
    a=ex.first_born_matrix(); cutoff=args.cutoff
    ap,s=filtered_pseudoinverse(a,relative_cutoff=cutoff)
    projection=ap@(a@eta)
    print(f'generating nonlinear data on fine {fine_n}x{fine_n} grid', flush=True)
    exact=two_grid_data(ex,fine_n,eta_fine,gamma)
    noise=rng.normal(size=exact.size)+1j*rng.normal(size=exact.size)
    noise_level=1e-5
    noise*=noise_level*np.linalg.norm(exact)/np.linalg.norm(noise)
    print('computing coarse-grid inverse Born series through order 7', flush=True)
    recs,_,_=inverse_born_2d(
        ex,exact+noise,order=7,cutoff=cutoff,
        first_born_matrix=a,pseudoinverse=ap,singular_values=s)
    projerr=np.linalg.norm(projection.real-eta)/np.linalg.norm(eta)
    errors=[np.linalg.norm(r.real-eta)/np.linalg.norm(eta) for r in recs]
    arrays=[truth,projection.real.reshape(truth.shape)]+[recs[j].real.reshape(truth.shape) for j in (0,2,4,6)]
    panel(out/'paper_piecewise.png',arrays,['target','projection','IBS 1','IBS 3','IBS 5','IBS 7'],disk_contrast)
    np.savetxt(out/'ibs7.csv',arrays[-1],delimiter=',')
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['forward_grid','inverse_grid','shared_interior_nodes','frequency_count','sources_per_frequency','source_width','disk_contrast','rectangle_contrast','source_scale','noise_relative','svd_cutoff','retained_modes','projection_error','ibs1','ibs3','ibs5','ibs7','condition_number']);
        source_count_per_frequency=4*args.sources_per_side
        retained=int(np.sum(s>cutoff*s[0]))
        w.writerow([fine_n,coarse_n,0,len(set(k for k,_,_ in ex.source_specs)),source_count_per_frequency,ex.source_width,disk_contrast,box_contrast,gamma,noise_level,cutoff,retained,projerr,errors[0],errors[2],errors[4],errors[6],s[0]/s[-1]])
    print((out/'summary.csv').read_text(),end='')


if __name__=='__main__': main()
