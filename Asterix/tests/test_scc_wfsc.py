import os
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from Asterix import Asterix_root
from Asterix.main_THD import THD2
from Asterix.utils import read_parameter_file, tukey_window
from Asterix.wfsc import Corrector, Estimator, MaskDH, correction_loop
from Asterix.wfsc import wf_sensing_functions as wfs
from Asterix.wfsc import wf_control_functions as wfc


def test_scc_sideband_geometry_and_tukey_window():
    coronagraph = SimpleNamespace(prad=50.,
                                  Science_sampling=6.,
                                  wavelength_0=783.6e-9,
                                  scc_ref_hole_pos_pix=np.array([60., 30.]),
                                  scc_ref_hole_rad_pix=1.5)

    # Pinhole positions are (x, y), while OTF arrays are indexed (row, column).
    center = wfs.scc_sideband_position(coronagraph, 100)
    expected_xy = np.array([60., 30.]) * 100 / (2 * 50. * 6.)
    assert np.allclose(center, expected_xy[::-1])

    window = tukey_window((100, 100), center, radius=8., fraction=0.25)
    peak = tuple(np.rint(np.array([50, 50]) + center).astype(int))
    assert window[peak] == 1.
    assert np.all((window >= 0) & (window <= 1))

    two_sided = tukey_window((100, 100), center, radius=8., fraction=0.25, two_sided=True)
    assert two_sided.sum() > window.sum()


def _scc_fqpm_config(mode, matrix_mode='synthetic'):
    parameter_file = os.path.join(Asterix_root, 'tests', 'param_file_tests.ini')
    return read_parameter_file(
        parameter_file,
        NewMODELconfig={
            'diam_pup_in_pix': 60,
            'dimScience': 60,
            'Science_sampling': 4,
        },
        NewDMconfig={
            'DM1_active': False,
            'DM2_active': True,
            'DM2_Nact1D': 8,
            'DM2_pitch': 1.2e-3,
            'DM2_z_position': 0.,
        },
        NewCoronaconfig={
            'filename_instr_apod': 'RoundPup',
            'corona_type': 'fqpm',
            'diam_lyot_in_m': 5e-3,
            'scc': True,
            'scc_ref_diam': .1,
            'scc_ref_separation': 1.5839,
            'scc_ref_pos_angle': 45,
        },
        NewEstimationconfig={
            'estimation': mode,
            'Estim_bin_factor': 1,
        },
        NewCorrectionconfig={
            'DH_shape': 'circle',
            'DH_side': 'Full',
            'Sep_Min_Max': [1.5, 8.],
            'circ_offset': 0,
            'circ_angle': 0,
            'DM_basis': 'fourier',
            'SmallPhaseHypEFC': True,
            'correction_algorithm': 'efc',
            'amplitudeEFC': 17.,
            'regularization': 'truncation',
            'matrix_mode': matrix_mode,
        },
        NewLoopconfig={
            'Number_matrix': 1,
            'Nbiter_corr': [4],
            'Nbmode_corr': [16],
            'gain': .5,
            'Linesearch': False,
        },
        NewSIMUconfig={'nb_photons': 0})


@pytest.mark.parametrize('mode,matrix_mode', [('scc_chopper', 'synthetic'),
                                              ('scc_chopper', 'empirical'),
                                              ('scc_classical', 'empirical')])
def test_scc_fqpm_dark_hole(mode, matrix_mode, tmp_path):
    config = _scc_fqpm_config(mode, matrix_mode)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        testbed = THD2(config, str(tmp_path / 'model'), silence=True)

    estimator = Estimator(config['Estimationconfig'],
                          testbed,
                          matrix_dir=str(tmp_path / 'matrices'),
                          silence=True)
    mask_dh = MaskDH(config['Correctionconfig'])
    mask_estim = mask_dh.creatingMaskDH(estimator.dimEstim, estimator.Estim_sampling)
    science_mask = mask_dh.creatingMaskDH(testbed.dimScience, testbed.Science_sampling)
    corrector = Corrector(config['Correctionconfig'],
                          testbed,
                          estimator,
                          maskEstim=mask_estim,
                          matrix_dir=str(tmp_path / 'matrices'),
                          silence=True)

    yy, xx = np.indices((testbed.dim_overpad_pupil, testbed.dim_overpad_pupil))
    center = testbed.dim_overpad_pupil / 2 - .5
    rr = np.hypot(xx - center, yy - center)
    entrance_ef = np.exp(1j * .2 * np.exp(-(rr / (.7 * testbed.prad))**2))

    perfect = testbed.todetector(entrance_EF=entrance_ef, pinhole_scc='off', in_contrast=True)
    probes = estimator.probe(testbed, entrance_EF=entrance_ef, dm_command=0., nb_photons=0)
    estimate = estimator.estimate(probes, testbed=testbed)[0]
    assert np.all(np.isfinite(estimate))

    if mode == 'scc_classical':
        # Tukey uses one real on-pinhole image and a dedicated matrix.
        assert probes[0].ndim == 2
        assert not np.iscomplexobj(probes[0])
    else:
        assert probes[0].shape[0] == 2
        assert np.linalg.norm(estimate - perfect) / np.linalg.norm(perfect) < .15

    oracle_probes = estimator.probe(testbed,
                                    entrance_EF=entrance_ef,
                                    dm_command=0.,
                                    perfect_estimation=True,
                                    nb_photons=0)
    oracle = estimator.estimate(oracle_probes, perfect_estimation=True, testbed=testbed)[0]
    assert np.allclose(oracle, perfect)

    result = correction_loop(testbed,
                             estimator,
                             corrector,
                             science_mask,
                             config['Loopconfig'],
                             config['SIMUconfig'],
                             input_wavefront=entrance_ef,
                             initial_DM_command=0.,
                             silence=True)
    contrasts = np.asarray(result['MeanDHContrast'])
    assert np.all(np.isfinite(contrasts))
    assert contrasts[-1] < contrasts[0] / 10


def test_matrix_mode_validation():
    assert wfc.check_matrix_mode('scc_chopper', 'synthetic') == 'synthetic'
    assert wfc.check_matrix_mode('scc_chopper', 'empirical') == 'empirical'
    assert wfc.check_matrix_mode('scc_classical', 'empirical') == 'empirical'
    assert wfc.check_matrix_mode('pwp', 'SYNTHETIC') == 'synthetic'
    assert wfc.check_matrix_mode('btp', 'synthetic') == 'synthetic'
    assert wfc.check_matrix_mode('perfect', 'synthetic') == 'synthetic'

    # scc_classical has no synthetic matrix: the Tukey measurement needs
    # simulated on-pinhole acquisitions.
    with pytest.raises(ValueError, match='scc_classical'):
        wfc.check_matrix_mode('scc_classical', 'synthetic')
    # Empirical matrices are only meaningful for SCC techniques.
    with pytest.raises(ValueError, match='empirical'):
        wfc.check_matrix_mode('pwp', 'empirical')
    with pytest.raises(ValueError, match='empirical'):
        wfc.check_matrix_mode('btp', 'empirical')
    with pytest.raises(ValueError, match='Unknown matrix mode'):
        wfc.check_matrix_mode('scc_chopper', 'unknown')
