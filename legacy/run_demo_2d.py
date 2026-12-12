"""Reproducible 2-D SHG inverse Born experiment."""
from pathlib import Path
import numpy as np
from PIL import Image
from shg_ibs import SquareExperiment, SquareSHG, fourier_flux, inverse_born_2d


def make_experiment():
    acq=[]
    for j,k in enumerate(np.linspace(1.1,7.7,12)):
        acq.append((SquareSHG(9,float(k)),fourier_flux(9,j%4,2*np.pi*j/12)))
    return SquareExperiment(acq)


def write_pgm(path,array):
    a=np.real(array); lo,hi=float(a.min()),float(a.max())
    q=np.round(255*(a-lo)/(hi-lo or 1)).astype(int)
    lines=['P2',f'{q.shape[1]} {q.shape[0]}','255']+[' '.join(map(str,row)) for row in q]
    path.write_text('\n'.join(lines)+'\n')


def write_png(path, array, scale):
    """Blue-white-red heatmap with a fixed symmetric scale."""
    z=np.clip(np.real(array)/scale,-1,1)
    rgb=np.empty(z.shape+(3,),dtype=np.uint8)
    pos=z>=0
    rgb[...,0]=np.where(pos,255,255*(1+z))
    rgb[...,1]=255*(1-np.abs(z))
    rgb[...,2]=np.where(pos,255*(1-z),255)
    Image.fromarray(rgb).resize((280,280),Image.Resampling.NEAREST).save(path)


def main():
    rng=np.random.default_rng(20260811); ex=make_experiment()
    xx,yy=np.meshgrid(ex.x[1:-1],ex.x[1:-1])
    target=(.00035*np.exp(-((xx-.32)**2+(yy-.38)**2)/.035)
            -.00022*np.exp(-((xx-.72)**2+(yy-.68)**2)/.025))
    exact=ex.data(target.reshape(-1)); noise=rng.normal(size=exact.size)+1j*rng.normal(size=exact.size)
    noise*=.001*np.linalg.norm(exact)/np.linalg.norm(noise); measured=exact+noise
    recs,s,_=inverse_born_2d(ex,measured,3,3e-4)
    errors=[np.linalg.norm(r.real-target.reshape(-1))/np.linalg.norm(target) for r in recs]
    out=Path('output/data2d'); out.mkdir(parents=True,exist_ok=True)
    np.savetxt(out/'target.csv',target,delimiter=',')
    for j,r in enumerate(recs,1): np.savetxt(out/f'ibs{j}.csv',r.real.reshape(target.shape),delimiter=',')
    write_pgm(out/'target.pgm',target)
    for j,r in enumerate(recs,1): write_pgm(out/f'ibs{j}.pgm',r.reshape(target.shape))
    scale=float(np.max(np.abs(target)))
    write_png(out/'target.png',target,scale)
    for j,r in enumerate(recs,1): write_png(out/f'ibs{j}.png',r.reshape(target.shape),scale)
    text='noise_relative=0.001\n'+''.join(f'order_{j}_relative_error={e:.8g}\n' for j,e in enumerate(errors,1))
    text+=f'condition_number={s[0]/s[-1]:.8g}\n'
    (out/'summary.txt').write_text(text); print(text,end='')


if __name__=='__main__': main()
