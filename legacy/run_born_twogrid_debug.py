"""Debug the two-grid inversion using first-Born data only.

This separates the regularized range projection K1^+ K1 eta from the effect
of generating K1 eta on a finer forward grid and inverting it with the coarse
first-Born operator.
"""
from pathlib import Path
import csv

import numpy as np
from scipy.linalg import lu_solve

from shg_ibs import SquareSHG, filtered_pseudoinverse
from run_piecewise_refined_2d import (
    localized_flux,
    make_experiment,
    target_on_grid,
    transfer_periodic_boundary,
)
from run_refined_2d import panel


def fine_born_data(coarse, fine_n, eta_fine, source_scale):
    """Compute fine-grid K1 eta and transfer only its boundary trace."""
    blocks=[]
    frequencies=sorted({k for k,_,_ in coarse.source_specs})
    models={k:SquareSHG(fine_n,k) for k in frequencies}
    for (cm,_),(k,side,center) in zip(coarse.acquisitions,coarse.source_specs):
        fm=models[k]
        flux=localized_flux(fine_n,side,center,coarse.source_width,source_scale)
        u10,_=fm.background(flux)
        u21=lu_solve(fm._lu2,fm.c2*fm.embed(eta_fine)*u10*u10)
        zero=np.zeros(len(fm.boundary),complex)
        block=np.r_[zero,u21[fm.boundary]]
        nb=len(fm.boundary)
        blocks.append(np.r_[transfer_periodic_boundary(block[:nb],fine_n,cm.n),
                            transfer_periodic_boundary(block[nb:],fine_n,cm.n)])
    return np.concatenate(blocks)


def relative_error(x,y):
    return np.linalg.norm(x-y)/np.linalg.norm(y)


def main():
    out=Path('output/born_twogrid_debug')
    out.mkdir(parents=True,exist_ok=True)
    coarse_n,fine_n=19,31
    gamma=1e-2
    cutoff=3e-2
    disk_contrast,box_contrast=.1,.06

    ex=make_experiment(coarse_n,gamma)
    truth=target_on_grid(coarse_n,disk_contrast,box_contrast)
    eta=truth.reshape(-1)
    eta_fine=target_on_grid(fine_n,disk_contrast,box_contrast).reshape(-1)

    print('assembling coarse K1 and pseudoinverse',flush=True)
    a=ex.first_born_matrix()
    ap,s=filtered_pseudoinverse(a,relative_cutoff=cutoff)
    coarse_data=a@eta
    same_reconstruction=ap@coarse_data

    print('generating noise-free fine-grid K1 data',flush=True)
    fine_data=fine_born_data(ex,fine_n,eta_fine,gamma)
    two_grid_reconstruction=ap@fine_data

    # An optimal scalar fit distinguishes an overall normalization error from
    # a change in the shape/direction of the data vector.
    scalar=np.vdot(coarse_data,fine_data)/np.vdot(coarse_data,coarse_data)
    scaled_data=scalar*coarse_data
    scaled_reconstruction=ap@(fine_data/scalar)

    block=ex.block
    per_frequency=[]
    for k in sorted({k for k,_,_ in ex.source_specs}):
        ids=[j for j,(kk,_,_) in enumerate(ex.source_specs) if kk==k]
        ix=np.concatenate([np.arange(j*block,(j+1)*block) for j in ids])
        per_frequency.append((k,relative_error(fine_data[ix],coarse_data[ix])))

    metrics={
        'same_grid_data_inversion_error':relative_error(same_reconstruction.real,eta),
        'fine_born_data_inversion_error':relative_error(two_grid_reconstruction.real,eta),
        'fine_vs_coarse_born_data_mismatch':relative_error(fine_data,coarse_data),
        'residual_after_optimal_scalar_relative_to_fine':
            np.linalg.norm(fine_data-scaled_data)/np.linalg.norm(fine_data),
        'optimal_scalar_real':scalar.real,
        'optimal_scalar_imag':scalar.imag,
        'scalar_corrected_inversion_error':relative_error(scaled_reconstruction.real,eta),
        'retained_singular_values':int(np.sum(s>cutoff*s[0])),
        'total_singular_values':len(s),
    }

    arrays=[truth,
            same_reconstruction.real.reshape(truth.shape),
            two_grid_reconstruction.real.reshape(truth.shape),
            scaled_reconstruction.real.reshape(truth.shape)]
    panel(out/'born_debug.png',arrays,
          ['target','coarse K1 data','fine K1 data','fine K1, scalar corrected'],
          disk_contrast)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['quantity','value'])
        w.writerows(metrics.items())
    with (out/'frequency_mismatch.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['frequency','relative_born_data_mismatch'])
        w.writerows(per_frequency)

    subset_rows=[]
    for maximum_frequency in [10.5,8.3,7.5,5.9,5.2]:
        ids=[j for j,(k,_,_) in enumerate(ex.source_specs) if k<=maximum_frequency]
        ix=np.concatenate([np.arange(j*block,(j+1)*block) for j in ids])
        subset_a=a[ix]
        subset_ap,subset_s=filtered_pseudoinverse(
            subset_a,relative_cutoff=cutoff)
        same=subset_ap@coarse_data[ix]
        different=subset_ap@fine_data[ix]
        subset_rows.append((maximum_frequency,len(ids)//12,
                            int(np.sum(subset_s>cutoff*subset_s[0])),
                            relative_error(same.real,eta),
                            relative_error(different.real,eta),
                            relative_error(fine_data[ix],coarse_data[ix])))
    with (out/'frequency_subset_inversions.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['maximum_frequency','frequency_count','retained_modes',
                    'same_grid_error','fine_born_inversion_error',
                    'born_data_mismatch'])
        w.writerows(subset_rows)

    for key,value in metrics.items():
        print(f'{key}: {value}')
    print('frequency mismatches:')
    for k,value in per_frequency:
        print(f'  k={k:.5f}: {value:.6f}')
    print('frequency-subset inversions:')
    for row in subset_rows:
        print('  kmax={:.1f}, frequencies={}, modes={}, same={:.6f}, '
              'two-grid={:.6f}, data mismatch={:.6f}'.format(*row))


if __name__=='__main__':
    main()
