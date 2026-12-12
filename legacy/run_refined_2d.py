"""High-contrast, source-scaled 2-D inverse Born experiments."""
from pathlib import Path
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shg_ibs import (
    SquareExperiment,
    SquareSHG,
    filtered_pseudoinverse,
    fourier_flux,
    inverse_born_2d,
)


def experiment(n=15, count=24, source_scale=.08):
    acq=[]
    # Frequencies are offset from obvious square Neumann eigenvalues.
    for j,k in enumerate(np.linspace(.85,10.15,count)):
        base=fourier_flux(n,j%6,2*np.pi*j/count)
        flux=tuple(source_scale*v for v in base)
        acq.append((SquareSHG(n,float(k)),flux))
    return SquareExperiment(acq)


def target_on(ex, amplitude=.05):
    x=ex.x[1:-1]; xx,yy=np.meshgrid(x,x)
    # A narrow positive Gaussian and a weaker negative Gaussian test both
    # resolution and sign recovery.
    z=(amplitude*np.exp(-((xx-.34)**2+(yy-.40)**2)/.018)
       -.55*amplitude*np.exp(-((xx-.72)**2+(yy-.67)**2)/.014))
    return z


def colorize(z, scale, pixels=300):
    q=np.clip(np.real(z)/scale,-1,1); rgb=np.empty(q.shape+(3,),np.uint8); pos=q>=0
    rgb[...,0]=np.where(pos,255,255*(1+q)); rgb[...,1]=255*(1-np.abs(q)); rgb[...,2]=np.where(pos,255*(1-q),255)
    return Image.fromarray(rgb).resize((pixels,pixels),Image.Resampling.BILINEAR)


def panel(path, arrays, labels, scale):
    w=240; top=38; canvas=Image.new('RGB',(w*len(arrays),w+top+24),'white'); draw=ImageDraw.Draw(canvas)
    try:
        font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
    except OSError:
        font=ImageFont.load_default()
    for j,(a,label) in enumerate(zip(arrays,labels)):
        canvas.paste(colorize(a,scale,w),(j*w,top)); draw.text((j*w+8,9),label,fill='black',font=font)
    canvas.save(path)


def main():
    out=Path('output/refined2d'); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20260811)
    records=[]
    for gamma in (.16,.08,.04):
        ex=experiment(source_scale=gamma); target=target_on(ex); eta=target.reshape(-1)
        a=ex.first_born_matrix(); ap,s=filtered_pseudoinverse(a,relative_cutoff=2e-4)
        projection=ap@(a@eta)
        exact=ex.data(eta)
        noise=rng.normal(size=exact.size)+1j*rng.normal(size=exact.size)
        noise*=2e-4*np.linalg.norm(exact)/np.linalg.norm(noise)
        recs,_,_=inverse_born_2d(ex,exact+noise,order=5,cutoff=2e-4)
        projerr=np.linalg.norm(projection.real-eta)/np.linalg.norm(eta)
        errors=[np.linalg.norm(r.real-eta)/np.linalg.norm(eta) for r in recs]
        records.append((gamma,projerr,*errors,s[0]/s[-1]))
        arrays=[target,projection.real.reshape(target.shape)]+[r.real.reshape(target.shape) for r in recs]
        labels=['target','projection']+[f'IBS {j}' for j in range(1,6)]
        panel(out/f'gamma_{gamma:.2f}.png',arrays,labels,float(np.max(np.abs(target))))
        if abs(gamma-.16)<1e-12:
            chosen=[arrays[j] for j in (0,1,2,4,6)]
            panel(out/'paper_gamma_0.16.png',chosen,
                  ['target','projection','IBS 1','IBS 3','IBS 5'],
                  float(np.max(np.abs(target))))
        np.savetxt(out/f'gamma_{gamma:.2f}_ibs5.csv',arrays[-1],delimiter=',')
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['source_scale','projection_error','ibs1','ibs2','ibs3','ibs4','ibs5','condition_number']); w.writerows(records)
    print((out/'summary.csv').read_text(),end='')


if __name__=='__main__': main()
