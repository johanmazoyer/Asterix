import os
import numpy as np
import pytest

from Asterix import Asterix_root
from Asterix.utils import read_parameter_file
from Asterix.optics import Coronagraph, create_wrapped_vortex_mask, fqpm_mask, scc_reference_hole


def test_all_coronagraphs():
    # Load the test parameter file
    parameter_file_test = os.path.join(Asterix_root, 'tests', "param_file_tests.ini")
    config = read_parameter_file(parameter_file_test)

    # Reassign the parameter groups to variables
    modelconfig = config["modelconfig"]
    Coronaconfig = config["Coronaconfig"]
    Coronaconfig.update({"filename_instr_apod": "RoundPup"})

    # Set coronagraph to be tested
    coros_to_test = ["fqpm", "wrapped_vortex", "classiclyot", "knife", "hlc", "vortex", "slpm", "perfect"]
    expected_attenuation = [1e-20, 1e-8, 5e-3, 1e-2, 1e-3, 5e-9,  1e-20, 1e-20]  # Note that these are for the 200 px pupil
    atols = [0, 1e-14, 1e-14, np.nan, 1e-14, 1e-14, 0, 0]  # zeros are for perfect coronagraphs

    for i, coro in enumerate(coros_to_test):
        Coronaconfig.update({"corona_type": coro})
        if coro == "perfect":
            # for the last coronagraph of the list, we modify the modelconfig to be compatible
            # with a perfect coronagraph, which requires no grey pupils.
            modelconfig.update({"grey_pupils": False})

        # Create the coronagraph
        corono = Coronagraph(modelconfig, Coronaconfig)
        coro_psf = corono.todetector_intensity(in_contrast=True)
        print(f"Attenuation of '{coro}' is { np.max(coro_psf)}")

        assert np.max(
            coro_psf) < expected_attenuation[i], f"Attenuation of '{coro}' not below expected {expected_attenuation[i]}."
        if coro != 'knife':
            assert np.allclose(coro_psf, np.transpose(coro_psf), atol=atols[i],
                               rtol=0), f"Coronagraphic image is not symmetric in transpose for '{coro}'."


def test_all_coronagraphs_polychromatic():
    # Load the test parameter file
    parameter_file_test = os.path.join(Asterix_root, 'tests', "param_file_tests.ini")
    config = read_parameter_file(parameter_file_test)

    config["modelconfig"]["Delta_wav"] = 30e-9
    config["modelconfig"]["nb_wav"] = 3

    # Reassign the parameter groups to variables
    modelconfig = config["modelconfig"]
    Coronaconfig = config["Coronaconfig"]
    Coronaconfig.update({"filename_instr_apod": "RoundPup"})
    Coronaconfig.update({"achrom_phase_coro": False})

    # Set coronagraph to be tested
    coros_to_test = ["fqpm", "wrapped_vortex", "classiclyot", "knife", "hlc", "vortex", "slpm"]

    # We do not add any performance tests because most coronagraphs aren't great
    # in polychromatic, but it should at least run.
    for coro in coros_to_test:
        Coronaconfig.update({"corona_type": coro})

        # Create the coronagraph
        corono = Coronagraph(modelconfig, Coronaconfig)
        coro_psf = corono.todetector_intensity(in_contrast=True)


def test_wrapped_vortex_phase_mask():
    size = 1000

    thval = np.array([0, 3, 4, 5, 8]) * np.pi / 8
    phval = np.array([3, 0, 1, 2, 1]) * np.pi
    jump = np.array([2, 2, 2, 2]) * np.pi

    angles_1d, phase_1d = create_wrapped_vortex_mask(dim=size, thval=thval, phval=phval, jump=jump, return_1d=True)
    assert np.max(angles_1d) <= 2 * np.pi, "Angles go beyond 2pi."

    angles_2d, phase_2d = create_wrapped_vortex_mask(dim=size, thval=thval, phval=phval, jump=jump, return_1d=False)
    assert np.max(angles_2d) <= 2 * np.pi, "Angles go beyond 2pi."

    angles_2d_shifted, phase_2d_shifted = create_wrapped_vortex_mask(dim=size,
                                                                     thval=thval,
                                                                     phval=phval,
                                                                     jump=jump,
                                                                     return_1d=False,
                                                                     cen_shift=(10, 10))
    assert np.sum(phase_2d - phase_2d_shifted) != 0., "Shifting of phase mask does not work."


def test_fqpm_phase_mask():
    size = 1000

    fqpm = fqpm_mask(size)
    assert np.max(fqpm) == np.pi, "FQPM max is not pi."
    assert np.min(fqpm) == 0, "FQPM min is not 0."
    assert np.sum(np.cos(fqpm)) == 0
    assert np.real(np.sum(np.exp(1j * fqpm))) == 0

    dim = fqpm.shape[0]
    hsize = int(dim / 2)
    qsize = int(hsize / 2)
    assert fqpm[qsize, qsize] == np.pi, "Expected pi-quadrant is not pi."
    assert fqpm[-qsize, -qsize] == np.pi, "Expected pi-quadrant is not pi."
    assert fqpm[-qsize, qsize] == 0, "Expected zero-quadrant is not zero."
    assert fqpm[qsize, -qsize] == 0, "Expected zero-quadrant is not zero."


def _scc_coronagraph_config(scc, hole_pos=(0.95, 0.), hole_rad=0.03, corona_type="classiclyot"):
    """Load the test parameter file and return (modelconfig, Coronaconfig) set up for an SCC test."""
    parameter_file_test = os.path.join(Asterix_root, 'tests', "param_file_tests.ini")
    config = read_parameter_file(parameter_file_test)
    modelconfig = config["modelconfig"]
    Coronaconfig = config["Coronaconfig"]
    Coronaconfig.update({"filename_instr_apod": "RoundPup"})
    Coronaconfig.update({"corona_type": corona_type})
    # Lyot stop radius = 7.5/8.3 ~ 0.904 of the entrance pupil radius, so that the annulus
    # 0.904-1.0 is blocked by the Lyot stop and can host the SCC reference pinhole
    Coronaconfig.update({"diam_lyot_in_m": 7.5e-3})
    Coronaconfig.update({"scc": scc})
    Coronaconfig.update({"scc_ref_hole_rad": hole_rad})
    Coronaconfig.update({"scc_ref_hole_pos": list(hole_pos)})
    return modelconfig, Coronaconfig


def test_scc_reference_hole_function():
    dim = 64
    hole_rad = 4.
    hole_x, hole_y = 3.7, -2.2
    yy, xx = np.mgrid[0:dim, 0:dim]
    center = dim / 2 - 0.5  # optical axis in between the 4 central pixels

    for grey_factor in (1, 10):
        hole = scc_reference_hole(dim, hole_rad, hole_x=hole_x, hole_y=hole_y, grey_pup_bin_factor=grey_factor)
        assert hole.shape == (dim, dim)
        assert np.max(hole) == 1 and np.min(hole) == 0
        # area is conserved (up to the edge pixelization)
        assert np.isclose(np.sum(hole), np.pi * hole_rad**2, rtol=0.05)
        # the hole is centered at the requested position (x along the 2nd axis, y along the 1st)
        cy = np.sum(yy * hole) / np.sum(hole)
        cx = np.sum(xx * hole) / np.sum(hole)
        assert np.isclose(cy, center + hole_y, atol=0.2)
        assert np.isclose(cx, center + hole_x, atol=0.2)

    with pytest.raises(ValueError):
        scc_reference_hole(dim, 0.5)  # radius below 1 pixel


def test_scc_reference_hole_in_lyot_pupil():
    hole_pos = (0.95, 0.)
    hole_rad = 0.03
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True, hole_pos=hole_pos, hole_rad=hole_rad)
    corono = Coronagraph(modelconfig, Coronaconfig)
    modelconfig_noscc, Coronaconfig_noscc = _scc_coronagraph_config(scc=False, hole_pos=hole_pos, hole_rad=hole_rad)
    corono_noscc = Coronagraph(modelconfig_noscc, Coronaconfig_noscc)

    # the SCC is flagged in the string used to save matrices
    assert corono.scc
    assert '_SCC' in corono.string_os
    assert not corono_noscc.scc
    assert '_SCC' not in corono_noscc.string_os

    # the reference pinhole is added to the Lyot stop, in the blocked region
    diff = corono.lyot_pup.pup - corono_noscc.lyot_pup.pup
    hole = corono.scc_ref_hole
    assert np.all(diff[hole > 0] > 0), "The SCC reference pinhole overlaps the clear aperture of the Lyot stop."
    assert np.isclose(np.sum(diff), np.pi * corono.scc_ref_hole_rad_pix**2, rtol=0.05)
    assert np.max(corono.lyot_pup.pup) <= 1., "Lyot stop transmission must be capped at 1."

    # the hole is centered at the requested position (in pixels, from the optical axis)
    dim = corono.dim_overpad_pupil
    yy, xx = np.mgrid[0:dim, 0:dim]
    center = dim / 2 - 0.5
    cy = np.sum(yy * hole) / np.sum(hole)
    cx = np.sum(xx * hole) / np.sum(hole)
    assert np.isclose(cy, center + hole_pos[1] * corono.prad, atol=0.2)
    assert np.isclose(cx, center + hole_pos[0] * corono.prad, atol=0.2)


def test_scc_interference_fringes():
    # With the SCC, the science focal plane electric field is the sum of the coronagraphic field
    # and of the reference wave transmitted by the pinhole: I_scc = |E_coro + E_ref|^2
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True)
    corono = Coronagraph(modelconfig, Coronaconfig)
    EF_scc = corono.todetector(entrance_EF=1., in_contrast=False)
    I_scc = np.abs(EF_scc)**2

    modelconfig_noscc, Coronaconfig_noscc = _scc_coronagraph_config(scc=False)
    corono_noscc = Coronagraph(modelconfig_noscc, Coronaconfig_noscc)
    EF_coro = corono_noscc.todetector(entrance_EF=1., in_contrast=False)
    I_coro = np.abs(EF_coro)**2

    # reference wave alone: propagate with a Lyot stop reduced to the reference pinhole
    saved_pup = corono.lyot_pup.pup
    corono.lyot_pup.pup = corono.scc_ref_hole.copy()
    EF_ref = corono.todetector(entrance_EF=1., in_contrast=False)
    corono.lyot_pup.pup = saved_pup

    # the SCC image is exactly the coherent sum of both fields
    assert np.allclose(I_scc, np.abs(EF_coro + EF_ref)**2, rtol=1e-6, atol=1e-12), \
        "SCC image is not the interference of the coronagraphic field with the reference wave."

    # the interference (cross) term creates fringes at the lateral frequency set by the pinhole position:
    # a pinhole at x0 pixels from the axis in the Lyot plane creates fringes of frequency
    # x0 / (2 * prad * Science_sampling) cycles per pixel in the science focal plane
    cross_term = I_scc - I_coro - np.abs(EF_ref)**2
    assert np.max(np.abs(cross_term)) > 0, "No interference fringes in the SCC image."

    dimS = corono.dimScience
    center = dimS // 2
    F = np.abs(np.fft.fftshift(np.fft.fft2(cross_term)))
    x0_pix = corono.scc_ref_hole_pos_pix[0]
    kbin = int(np.round(x0_pix / (2 * corono.prad * corono.Science_sampling) * dimS))
    assert kbin > 0
    median_F = np.median(F)
    assert F[center, center + kbin] > 100 * median_F and F[center, center - kbin] > 100 * median_F, \
        "No fringe peak at the expected lateral frequency in the FFT of the SCC cross term."


def test_scc_errors():
    # the reference pinhole must be in the opaque part of the Lyot stop
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True, hole_pos=(0.5, 0.))
    with pytest.raises(ValueError):
        Coronagraph(modelconfig, Coronaconfig)

    # the pinhole position must be a (x, y) pair
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True)
    Coronaconfig.update({"scc_ref_hole_pos": [0.95]})
    with pytest.raises(ValueError):
        Coronagraph(modelconfig, Coronaconfig)

    # the pinhole must be at least 1 pixel in radius
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True, hole_rad=0.001)
    with pytest.raises(ValueError):
        Coronagraph(modelconfig, Coronaconfig)

    # no SCC with a perfect coronagraph (no Lyot stop)
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True, corona_type="perfect")
    modelconfig.update({"grey_pupils": False})
    with pytest.raises(ValueError):
        Coronagraph(modelconfig, Coronaconfig)
