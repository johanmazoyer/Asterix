import os
import warnings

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
    modelconfig.update({"diam_pup_in_pix": 200})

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
    config["modelconfig"]["diam_pup_in_pix"] = 200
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


def _scc_coronagraph_config(scc, hole_pos=(0.79, 0.), hole_rad=0.05, corona_type="classiclyot"):
    """Load the test parameter file and return (modelconfig, Coronaconfig) set up for an SCC test.

    hole_pos is given as (x, y) in units of the Lyot stop diameter D_L and is converted
    to polar coordinates (scc_ref_separation, scc_ref_pos_angle) internally.
    hole_rad is the pinhole diameter in units of D_L (passed as scc_ref_diam).
    """
    parameter_file_test = os.path.join(Asterix_root, 'tests', "param_file_tests.ini")
    config = read_parameter_file(parameter_file_test)
    modelconfig = config["modelconfig"]
    Coronaconfig = config["Coronaconfig"]
    Coronaconfig.update({"filename_instr_apod": "RoundPup"})
    Coronaconfig.update({"corona_type": corona_type})
    # Lyot stop radius = 5/8.3 ~ 0.602 of the entrance pupil radius, so that the region
    # r > 0.602 pupil radii (r > 0.5 in Lyot stop diameter units) is blocked by the Lyot
    # stop and can host the SCC reference pinhole. With this small Lyot stop, the Eq. 25
    # minimum pinhole distance (3/2 D_L + D_ref/2 = 1.5 + hole_rad/2 ~ 1.525 D_L ~ 1.83 pupil
    # radii) still fits in the simulated Lyot plane (overpadding factor 2.0).
    Coronaconfig.update({"diam_lyot_in_m": 5e-3})
    Coronaconfig.update({"scc": scc})
    Coronaconfig.update({"scc_ref_diam": hole_rad})
    # Convert (x, y) to polar coordinates
    hole_radius = float(np.hypot(hole_pos[0], hole_pos[1]))
    hole_angle = float(np.degrees(np.arctan2(hole_pos[1], hole_pos[0])))
    Coronaconfig.update({"scc_ref_separation": hole_radius})
    Coronaconfig.update({"scc_ref_pos_angle": hole_angle})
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
    hole_pos = (0.79, 0.)
    hole_rad = 0.05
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

    # the hole is centered at the requested position (in pixels, from the optical axis):
    # scc_ref_separation and scc_ref_pos_angle define the position in units of the Lyot stop diameter
    # D_L = 2 * (diam_lyot_in_m / diam_pup_in_m) prad
    dim = corono.dim_overpad_pupil
    yy, xx = np.mgrid[0:dim, 0:dim]
    center = dim / 2 - 0.5
    diam_lyot_pix = 2 * corono.prad * Coronaconfig["diam_lyot_in_m"] / modelconfig["diam_pup_in_m"]
    assert np.allclose(corono.scc_ref_hole_pos_pix, np.asarray(hole_pos) * diam_lyot_pix)
    cy = np.sum(yy * hole) / np.sum(hole)
    cx = np.sum(xx * hole) / np.sum(hole)
    assert np.isclose(cy, center + hole_pos[1] * diam_lyot_pix, atol=0.2)
    assert np.isclose(cx, center + hole_pos[0] * diam_lyot_pix, atol=0.2)


# hole positions (in Lyot stop diameter units, D_L = 2 * 5e-3 / 8.3e-3 prad here) compliant
# with Eq. 25 of Mazoyer et al. 2013 (A&A 555, A86):
# |pos| > (3 D_L + d_ref) / 2 = 1.5 + hole_rad / 2 ~ 1.53 D_L (~ 1.84 pupil radii here),
# and fitting in the simulated Lyot plane (overpadding 2.0 -> r < 1.66 D_L).
# The fqpm hole is on a diagonal, where the FQPM diffracted lobes are.
@pytest.mark.parametrize("corona_type,hole_pos", [("classiclyot", (1.58, 0.)), ("fqpm", (1.12, 1.12))])
def test_scc_interference_fringes(corona_type, hole_pos):
    # With the SCC, the science focal plane electric field is the sum of the coronagraphic field
    # and of the reference wave transmitted by the pinhole: I_scc = |E_coro + E_ref|^2
    # The fqpm case uses a perfect coronagraph: the reference pinhole must then sample the light
    # diffracted by the FPM outside the geometric pupil (here on a diagonal, where the FQPM lobes
    # are), otherwise there is no reference wave and no fringes.
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True, hole_pos=hole_pos, corona_type=corona_type)
    corono = Coronagraph(modelconfig, Coronaconfig)

    hole = corono.scc_ref_hole > 0

    # with a flat wavefront, the field transmitted by the reference pinhole (after the Lyot stop)
    # must be nonzero with pinhole_scc="on": the perfect-coronagraph subtraction must not remove the
    # reference wave. With pinhole_scc="off" the pinhole is closed and the field there is exactly zero.
    EF_flat_on = corono.EF_through(entrance_EF=1., pinhole_scc="on")
    EF_flat_off = corono.EF_through(entrance_EF=1., pinhole_scc="off")
    assert np.max(np.abs(EF_flat_on[hole])) > 1e-6, \
        "The perfect-coronagraph subtraction removes the SCC reference wave transmitted by the pinhole."
    assert np.max(np.abs(EF_flat_off[hole])) == 0, "pinhole_scc='off' did not close the reference pinhole."

    # slightly aberrated entrance, so that even a perfect coronagraph has a residual field
    dim = corono.dim_overpad_pupil
    yy, xx = np.mgrid[0:dim, 0:dim]
    rr = np.hypot(xx - (dim / 2 - 0.5), yy - (dim / 2 - 0.5))
    entrance_EF = np.exp(1j * 0.5 * np.exp(-(rr / (0.7 * corono.prad))**2))

    # measure with and without the pinhole on the same coronagraph, without touching lyot_pup.pup
    EF_scc = corono.todetector(entrance_EF=entrance_EF, in_contrast=False, pinhole_scc="on")
    EF_coro = corono.todetector(entrance_EF=entrance_EF, in_contrast=False, pinhole_scc="off")
    # the default (pinhole_scc="off") closes the reference pinhole
    assert np.allclose(corono.todetector(entrance_EF=entrance_EF, in_contrast=False), EF_coro)
    # reference wave transmitted by the pinhole alone
    EF_ref = EF_scc - EF_coro
    assert np.max(np.abs(EF_ref)) > 0, "No reference wave transmitted by the SCC pinhole."

    I_scc = np.abs(EF_scc)**2
    I_coro = np.abs(EF_coro)**2

    # the SCC image is exactly the coherent sum of both fields
    assert np.allclose(I_scc, np.abs(EF_coro + EF_ref)**2, rtol=1e-6, atol=1e-12), \
        "SCC image is not the interference of the coronagraphic field with the reference wave."

    # the interference (cross) term creates fringes at the lateral frequency set by the pinhole position:
    # a pinhole at (x0, y0) pixels from the axis in the Lyot plane creates fringes of frequency
    # (x0, y0) / (2 * prad * Science_sampling) cycles per pixel in the science focal plane
    cross_term = I_scc - I_coro - np.abs(EF_ref)**2
    assert np.max(np.abs(cross_term)) > 0, "No interference fringes in the SCC image."

    dimS = corono.dimScience
    center = dimS // 2
    F = np.abs(np.fft.fftshift(np.fft.fft2(cross_term)))
    kx = int(np.round(corono.scc_ref_hole_pos_pix[0] / (2 * corono.prad * corono.Science_sampling) * dimS))
    ky = int(np.round(corono.scc_ref_hole_pos_pix[1] / (2 * corono.prad * corono.Science_sampling) * dimS))
    assert kx != 0 or ky != 0
    median_F = np.median(F)
    # the peak can be spread over a few bins around the expected frequency (finite pinhole size)
    assert F[center + ky - 3:center + ky + 4, center + kx - 3:center + kx + 4].max() > 100 * median_F, \
        "No fringe peak at the expected lateral frequency in the FFT of the SCC cross term."
    assert F[center - ky - 3:center - ky + 4, center - kx - 3:center - kx + 4].max() > 100 * median_F, \
        "No fringe peak at the expected negative lateral frequency in the FFT of the SCC cross term."


def test_scc_errors():
    # the reference pinhole must be in the opaque part of the Lyot stop
    # (0.4 D_L = 0.48 pupil radii < 0.602 = Lyot stop radius here)
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True, hole_pos=(0.4, 0.))
    with pytest.raises(ValueError):
        Coronagraph(modelconfig, Coronaconfig)

    # the pinhole must fit in the Lyot plane array (radius too large)
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True)
    Coronaconfig.update({"scc_ref_separation": 10.0})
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

    # pinhole_scc="on" at propagation time requires the coronagraph to be initialized with scc=True
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=False)
    corono_noscc = Coronagraph(modelconfig, Coronaconfig)
    with pytest.raises(ValueError):
        corono_noscc.EF_through(entrance_EF=1., pinhole_scc="on")

    # invalid scc value at propagation time
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True)
    corono = Coronagraph(modelconfig, Coronaconfig)
    with pytest.raises(ValueError):
        corono.EF_through(entrance_EF=1., pinhole_scc="banana")

    # pinhole_scc=None is not allowed: the pinhole state must be chosen explicitly
    with pytest.raises(ValueError):
        corono.EF_through(entrance_EF=1., pinhole_scc=None)


def test_scc_eq25_min_distance_warning():
    # Eq. 25 of Mazoyer et al. 2013 (A&A 555, A86): the reference pinhole must be further than
    # 3/2 D_L + D_ref/2 from the optical axis (D_L = Lyot stop diameter, D_ref = pinhole diameter)
    # for the lateral peaks of the image FFT to be separated from the central peak.
    # With the test Lyot stop (D_L = 2 * 5/8.3 ~ 1.20 pupil radii, R_L ~ 0.60 pupil radii) and
    # hole_rad = 0.05 D_L, the minimum is 1.5 + 0.05 / 2 = 1.525 D_L (~1.83 pupil radii).
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True, hole_pos=(0.79, 0.))
    with pytest.warns(UserWarning, match="Eq. 25"):
        Coronagraph(modelconfig, Coronaconfig)

    # a compliant position (r = 1.58 > 1.525, fits in the Lyot plane) does not warn
    modelconfig, Coronaconfig = _scc_coronagraph_config(scc=True, hole_pos=(1.58, 0.))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Coronagraph(modelconfig, Coronaconfig)
