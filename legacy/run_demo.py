"""Reproduce the slab SHG inverse Born experiment."""

from pathlib import Path
import csv
import numpy as np
from shg_ibs import MultiFrequencySHG, SlabSHG, inverse_born


def experiment(count=24):
    # Multiple wavenumbers are essential in 1-D: at one k, endpoint-flux
    # variation alone yields a low-rank first Born map.
    ks = np.linspace(0.8, 8.8, count)
    acquisitions = []
    for j, k in enumerate(ks):
        phase = 2.0*np.pi*j/count
        flux = (1.0, 0.7*np.exp(1j*phase))
        acquisitions.append((SlabSHG(n=18, k=float(k)), flux))
    return MultiFrequencySHG(acquisitions)


def svg_plot(path, x, target, reconstructions, errors):
    width, height = 900, 520
    left, right, top, bottom = 80, 30, 45, 75
    pw, ph = width-left-right, height-top-bottom
    curves = [target] + reconstructions
    ymin = min(float(np.min(np.real(c))) for c in curves)
    ymax = max(float(np.max(np.real(c))) for c in curves)
    pad = 0.08 * (ymax-ymin or 1.0); ymin -= pad; ymax += pad
    def points(y):
        return ' '.join(f'{left+pw*i/(len(x)-1):.2f},{top+ph*(ymax-float(np.real(v)))/(ymax-ymin):.2f}' for i,v in enumerate(y))
    colors = ['#111827', '#60a5fa', '#f59e0b', '#dc2626']
    labels = ['target'] + [f'IBS order {i+1} (err {errors[i]:.3f})' for i in range(len(reconstructions))]
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="26" text-anchor="middle" font-family="sans-serif" font-size="19">Inverse Born reconstruction of SHG susceptibility</text>',
             f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#374151"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#374151"/>']
    for y, color, label in zip(curves, colors, labels):
        lines.append(f'<polyline points="{points(y)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    for i,(color,label) in enumerate(zip(colors,labels)):
        xx=left+15+(i%2)*360; yy=top+20+(i//2)*25
        lines += [f'<line x1="{xx}" y1="{yy}" x2="{xx+28}" y2="{yy}" stroke="{color}" stroke-width="3"/>',
                  f'<text x="{xx+36}" y="{yy+5}" font-family="sans-serif" font-size="13">{label}</text>']
    lines += [f'<text x="{left+pw/2}" y="{height-23}" text-anchor="middle" font-family="sans-serif" font-size="15">x</text>',
              f'<text x="20" y="{top+ph/2}" transform="rotate(-90 20 {top+ph/2})" text-anchor="middle" font-family="sans-serif" font-size="15">susceptibility eta(x)</text>', '</svg>']
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    rng = np.random.default_rng(20260811)
    model = experiment()
    illum = None
    x = model.x[1:-1]
    target = (0.0020 * np.exp(-((x-0.32)/0.12)**2)
              - 0.0013 * np.exp(-((x-0.72)/0.10)**2))
    exact = model.data(target)
    noise_level = 0.002
    noise = rng.normal(size=exact.size) + 1j*rng.normal(size=exact.size)
    noise *= noise_level * np.linalg.norm(exact) / np.linalg.norm(noise)
    measured = exact + noise
    recs, s, terms = inverse_born(model, measured, illum, order=3,
                                  relative_cutoff=3e-4, alpha=0.0)
    errors = [np.linalg.norm(np.real(r)-target)/np.linalg.norm(target) for r in recs]
    out = Path('output/data'); out.mkdir(parents=True, exist_ok=True)
    with (out/'reconstruction.csv').open('w', newline='') as f:
        w=csv.writer(f); w.writerow(['x','target','ibs1','ibs2','ibs3'])
        for row in zip(x,target,*[np.real(r) for r in recs]): w.writerow(row)
    with (out/'summary.txt').open('w') as f:
        f.write(f'noise_relative={np.linalg.norm(noise)/np.linalg.norm(exact):.8g}\n')
        for i,e in enumerate(errors,1): f.write(f'order_{i}_relative_error={e:.8g}\n')
        f.write(f'condition_number={s[0]/s[-1]:.8g}\n')
        f.write('singular_values='+' '.join(f'{v:.8g}' for v in s)+'\n')
    svg_plot(out/'reconstruction.svg', x, target, recs, errors)
    print((out/'summary.txt').read_text(), end='')


if __name__ == '__main__':
    main()
