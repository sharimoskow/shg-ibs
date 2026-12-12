"""High-contrast piecewise-constant 2-D inverse Born experiments."""
from pathlib import Path
import csv
import numpy as np
from shg_ibs import filtered_pseudoinverse, inverse_born_2d
from run_refined_2d import experiment, panel


def piecewise_target(ex, amplitude):
    x=ex.x[1:-1]; xx,yy=np.meshgrid(x,x)
    # Two discontinuous inclusions with different signs and shapes.
    disk=(xx-.34)**2+(yy-.42)**2 <= .145**2
    box=(np.abs(xx-.70)<=.105) & (np.abs(yy-.66)<=.135)
    z=np.zeros_like(xx)
    z[disk]=amplitude
    z[box]=-.60*amplitude
    return z


def main():
    out=Path('output/piecewise2d'); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20260812)
    # Much larger than the Gaussian peak 0.05.  Illumination is reduced as
    # contrast grows so that the nonlinear series remains in its useful range.
    cases=[(.20,.030),(.50,.012),(1.00,.006)]
    rows=[]
    for amplitude,gamma in cases:
        ex=experiment(source_scale=gamma); target=piecewise_target(ex,amplitude); eta=target.reshape(-1)
        a=ex.first_born_matrix(); ap,s=filtered_pseudoinverse(a,relative_cutoff=2e-4)
        projection=ap@(a@eta); exact=ex.data(eta)
        noise=rng.normal(size=exact.size)+1j*rng.normal(size=exact.size)
        noise*=1e-4*np.linalg.norm(exact)/np.linalg.norm(noise)
        recs,_,_=inverse_born_2d(ex,exact+noise,order=7,cutoff=2e-4)
        projerr=np.linalg.norm(projection.real-eta)/np.linalg.norm(eta)
        errors=[np.linalg.norm(r.real-eta)/np.linalg.norm(eta) for r in recs]
        rows.append((amplitude,gamma,projerr,errors[0],errors[2],errors[4],errors[6],s[0]/s[-1]))
        arrays=[target,projection.real.reshape(target.shape)]+[recs[j].real.reshape(target.shape) for j in (0,2,4,6)]
        labels=['target','projection','IBS 1','IBS 3','IBS 5','IBS 7']
        panel(out/f'contrast_{amplitude:.2f}.png',arrays,labels,float(np.max(np.abs(target))))
        if amplitude==1.0:
            panel(out/'paper_piecewise.png',arrays,labels,float(np.max(np.abs(target))))
        np.savetxt(out/f'contrast_{amplitude:.2f}_ibs7.csv',arrays[-1],delimiter=',')
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['contrast','source_scale','projection_error','ibs1','ibs3','ibs5','ibs7','condition_number']); w.writerows(rows)
    print((out/'summary.csv').read_text(),end='')


if __name__=='__main__': main()
