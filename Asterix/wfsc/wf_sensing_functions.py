import os
import time
from datetime import datetime
import numpy as np

from astropy.io import fits

from Asterix.utils import resizing, invert_svd, save_plane_in_fits, from_param_to_header, crop_or_pad_image, tukey_window
from Asterix.optics import DeformableMirror, Testbed
import Asterix.optics.propagation_functions as prop


def create_pw_matrix(testbed: Testbed,
                     dmcommand_probes,
                     dimEstim,
                     cutsvd,
                     wav_vec_estim=None,
                     matrix_dir=None,
                     initial_DM_command=0.,
                     initial_estimated_wavefront=1.,
                     SmallPhaseHypPWP=True,
                     silence=False,
                     **kwargs):
    """Build the nbwl times interaction matrix for pair-wise probing.

    AUTHOR : Johan Mazoyer

    Sept 2022 : created

    Parameters
    ----------
    testbed : Testbed Optical_element
        a testbed with one or more DM
    amplitude : float
        amplitude of the actuator pokes for pair(wise probing in nm
    dmcommand_probes : 2D float array of size [len(posprobes), testbed.number_actuators]
        Array of dm commands for each probe
    dimEstim :  int
        size of the output image after resizing in pixels
    cutsvd : float
        value not to exceed for the inverse eigeinvalues at each pixels
    matrix_dir : string, default None
        path to directory to save all the matrices here. If None, matrix is not saved.
    initial_DM_command : 1D-array real, default 1.0 (flat WF)
        a command (for all DMs in testbed) around which the probes will be pushed to create the matrix.
    initial_estimated_wavefront : complex scalar (uniform WF) or 2d complex array (monochromatic) or 3d complex array (polychromatic), default 1.
        a wavefront in pupil plane (likely estimated using some phase diversity) around
        which the probes will be pushed to create the matrix.
    wav_vec_estim : list of float, default None
        list of wavelengths to do the estimations.
    SmallPhaseHypPWP : Bool, default True
        If True : when applying probe on the DMs we, do a small phase assumption : exp(i phi_probe) = 1+ i.phi_probe
        If False (we keep exp(i phi_probe)).
        In both case, if the DMs are not initially flat (non zero initial_DM_command/initial_estimated_wavefront),
        we do not make the small phase assumption for initial DM phase
    silence : boolean, default False.
        Whether to silence print outputs.

    Returns
    --------
    PWVector : list of 2D array
                vector probe to be multiplied by the image difference
                matrix in order to retrieve the focal plane electric field
    """
    if wav_vec_estim is None:
        wav_vec_estim = np.array([testbed.wavelength_0])

    return_matrix = []

    for wave_i in wav_vec_estim:
        return_matrix.append(
            create_singlewl_pw_matrix(testbed,
                                      dmcommand_probes,
                                      dimEstim,
                                      cutsvd,
                                      wave_i,
                                      matrix_dir=matrix_dir,
                                      initial_DM_command=initial_DM_command,
                                      initial_estimated_wavefront=initial_estimated_wavefront,
                                      SmallPhaseHypPWP=SmallPhaseHypPWP,
                                      silence=silence,
                                      **kwargs))

    return return_matrix


def create_singlewl_pw_matrix(testbed: Testbed,
                              dmcommand_probes,
                              dimEstim,
                              cutsvd,
                              wavelength,
                              matrix_dir=None,
                              initial_DM_command=0.,
                              initial_estimated_wavefront=1.,
                              SmallPhaseHypPWP=True,
                              silence=False,
                              **kwargs):
    """Build the interaction matrix for pair-wise probing at 1 WL.

    AUTHOR : Axel Potier
    Modified by Johan Mazoyer

    Sept 2022 : .fits file saving directly in the function to clean up estimator

    Parameters
    ----------
    testbed : Testbed Optical_element
        a testbed with one or more DM
    amplitude : float
        amplitude of the actuator pokes for pair(wise probing in nm
    dmcommand_probes : 2D float array of size [len(posprobes), testbed.number_actuators]
        Array of dm commands for each probe
    dimEstim : int
        size of the output image after resizing in pixels
    cutsvd : float
        value not to exceed for the inverse eigeinvalues at each pixels
    wavelength : float
        wavelength in m.
    matrix_dir : string, default None
        path to directory to save all the matrices here. If None, matrix is not saved.
    initial_DM_command : 1D-array real, default 1.0 (flat WF)
        a command (for all DMs in testbed) around which the probes will be pushed to create the matrix.
    initial_estimated_wavefront : complex scalar (uniform WF) or 2d complex array (monochromatic) or 3d complex array (polychromatic), default 1.
        a wavefront in pupil plane (likely estimated using some phase diversity) around
        which the probes will be pushed to create the matrix.
    SmallPhaseHypPWP : Bool, default True
        If True : when applying probe on the DMs we, do a small phase assumption : exp(i phi_probe) = 1+ i.phi_probe
        If False (we keep exp(i phi_probe)).
        In both case, if the DMs are not initially flat (non zero initial_DM_command/initial_estimated_wavefront),
        we do not make the small phase assumption for initial DM phase
    silence : boolean, default False.
        Whether to silence print outputs.

    Returns
    --------
    PWVector : 2D array
        vector probe to be multiplied by the image difference
        matrix in order to retrieve the focal plane electric field
    """

    filePW, header_expected, _ = name_header_pwp_matrix(testbed, dimEstim, cutsvd, wavelength, matrix_dir)

    # PWP matrix is so short, we always recalculate
    start_time = time.time()
    if not silence:
        print("The PWmatrix " + filePW)
        print("Start PWP matrix" + ' at ' + str(int(wavelength * 1e9)) + "nm (wait a few seconds)")

    numprobe = len(dmcommand_probes)
    deltapsik = np.zeros((numprobe, dimEstim, dimEstim), dtype=testbed.dtype_complex)
    matrix = np.zeros((numprobe, 2))
    PWMatrix = np.zeros((dimEstim**2, 2, numprobe))
    SVD = np.zeros((2, dimEstim, dimEstim))

    psi0 = testbed.todetector(entrance_EF=initial_estimated_wavefront,
                              wavelength=wavelength,
                              dm_command=initial_DM_command,
                              in_contrast=True)

    k = 0

    for dmcommand_probe in dmcommand_probes:

        if not SmallPhaseHypPWP:
            # easy case, we just send the probe phase to the DM by changing the
            # testbed DM command.
            # **kwarg is here to send dir_save_all_planes
            deltapsik[k] = resizing(
                testbed.todetector(entrance_EF=initial_estimated_wavefront,
                                   dm_command=initial_DM_command + dmcommand_probe,
                                   wavelength=wavelength,
                                   in_contrast=True,
                                   **kwargs) - psi0, dimEstim)
        else:
            # If we want to introduce the probe with small phase hypothesis, we need
            # to identify the right plane and therefore the DM used to probe
            for DM_name in testbed.name_of_DMs:
                DM: DeformableMirror = vars(testbed)[DM_name]
                indiv_DM_dmcommand_probe = testbed.testbed_command_to_indiv_DM_command(dmcommand_probe, DM_name)
                if (indiv_DM_dmcommand_probe == 0).all():
                    # this is not the probing DM, going to next DM
                    continue
                else:
                    # this is the probing DM
                    indiv_DM_phase_probe = DM.dmcommand_to_phase(indiv_DM_dmcommand_probe)
                    if DM.z_position == 0:
                        # probing DM is in PP, easy
                        # I tried to remove "1+"". It breaks the code
                        # (coronagraph does not "remove the 1 exactly")
                        deltapsik[k] = resizing(
                            testbed.todetector(
                                entrance_EF=(1 + 1j * indiv_DM_phase_probe) * initial_estimated_wavefront,
                                dm_command=initial_DM_command,
                                wavelength=wavelength,
                                in_contrast=True,
                                **kwargs) - psi0, dimEstim)
                    else:
                        # probing DM not in PP. We can introduce a phase on the out of plane DM,
                        # but there is really no simple way to introduce an EF in this plane
                        # with the current formalism, unless we use the fresnel prop directly.

                        # we isolate the phase introduced by the probing DM initial command
                        if isinstance(initial_DM_command, (int, float)):
                            initial_probingDM_command = np.zeros(DM.number_act) + float(initial_DM_command)
                        else:
                            initial_probingDM_command = testbed.testbed_command_to_indiv_DM_command(
                                initial_DM_command, DM_name)
                        initial_probingDM_phase = DM.dmcommand_to_phase(initial_probingDM_command)

                        wf_probing_DM = crop_or_pad_image(
                            prop.prop_angular_spectrum(
                                (1 + 1j * indiv_DM_phase_probe) *
                                DM.EF_from_phase_and_ampl(phase_abb=initial_probingDM_phase, wavelengths=wavelength),
                                wavelength,
                                -DM.z_position,
                                DM.diam_pup_in_m / 2.,
                                DM.prad,
                                dtype_complex=DM.dtype_complex), DM.dim_overpad_pupil)

                        # We propagate but remove from initial_DM_command the part that was already introduced by the probing DM
                        deltapsik[k] = resizing(
                            testbed.todetector(
                                entrance_EF=initial_estimated_wavefront * wf_probing_DM,
                                dm_command=initial_DM_command -
                                testbed.indiv_DM_command_to_testbed_command(initial_probingDM_command, DM_name),
                                wavelength=wavelength,
                                in_contrast=True,
                                **kwargs) - psi0, dimEstim)
                    break

        k = k + 1

    l_ind = 0
    for i in np.arange(dimEstim):
        for j in np.arange(dimEstim):
            matrix[:, 0] = np.real(deltapsik[:, i, j])
            matrix[:, 1] = np.imag(deltapsik[:, i, j])

            try:
                inversion = invert_svd(matrix, cutsvd, silence=True)
                SVD[:, i, j] = inversion[0]
                PWMatrix[l_ind] = inversion[2]
            except Exception:
                print("Careful: Error in invert_svd()! for l_ind=" + str(l_ind))
                SVD[:, i, j] = np.zeros(2)
                PWMatrix[l_ind] = np.zeros((2, numprobe))
            l_ind = l_ind + 1

    if matrix_dir is not None:
        fits.writeto(os.path.join(matrix_dir, filePW + ".fits"), np.array(PWMatrix), header_expected, overwrite=True)
        visuPWMap = filePW.replace("MatPW_", "EigenPW_")
        fits.writeto(os.path.join(matrix_dir, visuPWMap + ".fits"), np.array(SVD[1]), header_expected, overwrite=True)
        if not silence:
            print("Time for PWP Matrix (s): ", np.round(time.time() - start_time))

    return PWMatrix


def name_header_pwp_matrix(testbed: Testbed, dimEstim, cutsvd, wavelength, matrix_dir):
    """ Create the name of the file and header of the PW matrix that will be used to
    identify precisely parameter used in the calcul of this matrix and recalculate if need be.
    We then load a potential matrix and compare the header to the one existing.

    AUTHOR : Johan Mazoyer

    Parameters
    ----------
    testbed : Testbed Optical_element
        a testbed with one or more DM
    cutsvd : float
        value not to exceed for the inverse eigeinvalues at each pixels
    dimEstim : int
        size of the output image after resizing in pixels
    wavelength : float
        wavelength in m.
    matrix_dir : string
        path to directory to save all the matrices.

    Returns
    --------
    filePW : string
        file name of the pw/btp matrix. If there is no identical matrix already measured in fits file, None.
    header : fits.Header() Object
        header of the pw/btp matrix
    bool_already_existing_matrix :bool
        If there is no identical matrix already saved in fits file.
    """

    # we identify the position and amplitude of the probes

    probe_type = testbed.config_file["Estimationconfig"]["probes_shape"]
    posprobes = testbed.config_file["Estimationconfig"]["posprobes"]
    name_DM_to_probe_in_PW = testbed.config_file["Estimationconfig"]["name_DM_to_probe_in_PW"]
    amplitudePW = testbed.config_file["Estimationconfig"]["amplitudePW"]
    SmallPhaseHypPWP = testbed.config_file["Estimationconfig"]["SmallPhaseHypPWP"]

    string_dims_PWMatrix = name_DM_to_probe_in_PW + "_" + probe_type + "_" + "_".join(map(
        str, posprobes)) + "_Ampl" + str(int(amplitudePW)) + "_Estim" + str(dimEstim) + testbed.string_os + "_resFP" + str(
                round(testbed.Science_sampling / testbed.wavelength_0 * wavelength, 2)) + '_wl' + str(
                    int(wavelength * 1e9))

    if SmallPhaseHypPWP:
        filePW = "MatPW_SmallPha_" + string_dims_PWMatrix
    else:
        filePW = "MatPW_" + string_dims_PWMatrix

    header = fits.Header()
    header.insert(0, ('date_mat', datetime.now().strftime("%d/%m/%Y %H:%M:%S"), "matrix creation date"))
    # we load the configuration to save it in the fits
    if hasattr(testbed, 'config_file'):

        necessary_estim_param = dict()
        necessary_estim_param['Estim_wl'] = wavelength * 1e9
        necessary_estim_param['name_DM_to_probe_in_PW'] = name_DM_to_probe_in_PW
        necessary_estim_param['dimEstim'] = dimEstim
        necessary_estim_param['Estim_bin_factor'] = testbed.config_file["Estimationconfig"]["Estim_bin_factor"]
        necessary_estim_param['amplitudePW'] = amplitudePW
        necessary_estim_param['posprobes'] = posprobes
        necessary_estim_param['cutsvd'] = cutsvd

        header = from_param_to_header(necessary_estim_param, header)

        additional_model_param = dict()
        additional_model_param['dtype_complex'] = testbed.dtype_complex
        header = from_param_to_header(additional_model_param, header)

        header = from_param_to_header(testbed.config_file["modelconfig"], header)

        necessary_dm_param = dict()
        for paramdmkey in testbed.config_file["DMconfig"].scalars:
            if name_DM_to_probe_in_PW in paramdmkey:
                necessary_dm_param[paramdmkey] = testbed.config_file["DMconfig"][paramdmkey]
        header = from_param_to_header(necessary_dm_param, header)

        header = from_param_to_header(testbed.config_file["Coronaconfig"], header)

    # Loading any existing matrix and comparing their headers to make sure they are created
    # using the same set of parameters
    if matrix_dir is None:
        bool_already_existing_matrix = False
    elif os.path.exists(os.path.join(matrix_dir, filePW + ".fits")):
        header_existing = fits.getheader(os.path.join(matrix_dir, filePW + ".fits"))
        # remove the basic kw created automatically  when saving the fits file
        for keyw in ['SIMPLE', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'NAXIS3']:
            header_existing.remove(keyw)
        # we comapre the header (ignoring the date)
        bool_already_existing_matrix = fits.HeaderDiff(header_existing, header, ignore_keywords=['DATE_MAT']).identical
    else:
        bool_already_existing_matrix = False

    return filePW, header, bool_already_existing_matrix


def calculate_pw_estimate(Difference,
                          Vectorprobes,
                          dimimages,
                          dir_save_all_planes=None,
                          pwp_or_btp="pwp",
                          dtype_complex='complex128'):
    """Calculate the focal plane electric field from the probe image
    differences and the modeled probe matrix.

    AUTHOR : Axel Potier

    Parameters
    ----------
    Difference : 3D array
        Cube with image difference for each probes.
    Vectorprobes : 2D array
        Model probe matrix for the same probe as for difference.
    dimimages : int
        Size of the output image after resizing in pixels.
    dir_save_all_planes : string or None, default None
        If not None, absolute directory to save all planes in fits for debugging purposes.
        This can generate a lot of fits especially if in a loop, use with caution.
    pwp_or_btp : string, default 'pwp'
        type of algorithm used, can be
            'pw' Pair Wise Probing
            'btp' Borde Traub Probing where the probe is pushed positevely
    dtype_complex : string, default 'complex128'
        bit number for the complex arrays in the PWP matrices.
        Can be 'complex128' or 'complex64'. The latter increases the speed of the mft but at the
        cost of lower precision.

    Returns
    --------
    EF_field : 2D array
        PWP estimation of the electrical field in the focal plane.
    """

    Difference_resized = np.zeros((Difference.shape[0], dimimages, dimimages))
    for i in range(Difference.shape[0]):
        Difference_resized[i] = resizing(Difference[i], dimimages)

    # Replaces the previous pixel-by-pixel loop: for each pixel, this multiplies the probe response matrix
    # of shape (2,nb_probes) by the probe difference vector of shape (nb_probes,), yielding the real and imaginary parts
    # of the electric field (2,). The einsum performs the matrix multiplication in a vectorized way, for all pixels at
    # once.
    Difference_resized = Difference_resized.reshape((Difference.shape[0], dimimages**2))
    Resultat_ = np.einsum('ijk,ik->ij', Vectorprobes, Difference_resized.T)
    Resultat = Resultat_[:, 0] + 1j * Resultat_[:, 1]
    Resultat = Resultat.reshape(dimimages, dimimages)

    if pwp_or_btp in ['pw', "pwp", 'pairwise']:
        if dir_save_all_planes is not None:
            name_plane = 'PWP_Estimate'
            save_plane_in_fits(dir_save_all_planes, name_plane, Resultat / 4.)

        return Resultat / 4.

    elif pwp_or_btp in ['btp']:
        if dir_save_all_planes is not None:
            name_plane = 'BTP_Estimate'
            save_plane_in_fits(dir_save_all_planes, name_plane, Resultat / 2.)

        return Resultat / 2.

    else:
        raise ValueError("pwp_or_btp parameter can only take 2 values 'pwp' for Pair Wise Probing "
                         "or 'btp' for Borde Traub Probing")


def generate_probe_command(testbed: Testbed, posprobes, amplitudePW, name_DM_to_probe_in_PW):
    """Generate the DM commands for each probes.

    Parameters
    ----------
    testbed : Testbed Optical_element
        Testbed with one or more DM.
    posprobes : 1D-array
        list of index of the number actuators probes.
    amplitudePW : float
        PWP probes amplitude in nm.

    Returns
    --------
    dmcommand_probes : 2D float array of size [len(posprobes), testbed.number_actuators]
        Array of testbed dm commands for each probes
    """

    # Checking which type of probes is used
    probe_type = testbed.config_file["Estimationconfig"]["probes_shape"]

    if probe_type == "actu":
        DM_probe: DeformableMirror = vars(testbed)[name_DM_to_probe_in_PW]

        probes_flatten = np.zeros((len(posprobes), DM_probe.number_act))
        probes_flatten[np.arange(len(posprobes)), posprobes] = amplitudePW

    elif probe_type == "gaussian":
        Nact_across = testbed.config_file["DMconfig"][name_DM_to_probe_in_PW + "_Nact1D"]
        sigma_probe = float(testbed.config_file["Estimationconfig"]["sigma_probe"])
        # Euclidian distance to 0,0
        y, x = np.ogrid[:Nact_across, :Nact_across]
        cy, cx = Nact_across // 2, Nact_across // 2
        dist0 = np.sqrt((x - cx)**2 + (y - cy)**2)

        # Gaussian calculation
        gaussian0 = np.exp(-(dist0**2) / (2 * sigma_probe**2)) * amplitudePW

        probes_flatten = []
        for count, num_probe in enumerate(posprobes):
            ypos, xpos = np.unravel_index(num_probe, dist0.shape)
            # shifting of to a given position
            shifted_gaussian = np.roll(gaussian0, shift=(ypos - cy, xpos - cx), axis=(0, 1))
            probes_flatten.append(shifted_gaussian.flatten())

    elif probe_type == "sinc":
        Nact_across = testbed.config_file["DMconfig"][name_DM_to_probe_in_PW + "_Nact1D"]

        # defining the position of the actuators from the number in vector position.
        shape2d = (Nact_across, Nact_across)
        ypos0, xpos0 = np.array(np.unravel_index(posprobes[0], shape2d)) / Nact_across - 0.5
        vect1d = (np.arange(Nact_across) + 0.5) / Nact_across - 0.5  # get a centered value between actuators
        xpos = vect1d - xpos0
        ypos = vect1d - ypos0

        _, OWA = testbed.config_file["Correctionconfig"]["Sep_Min_Max"]
        IWA = 0.  # forced to zero according to Cady et al. 2025
        sinc_freq1 = (OWA - IWA) * 1.1  # cycles per DM --> OWA-IWA + margin (half-DH box size)
        sinc_freq2 = min(2.2 * OWA, Nact_across)  # cycles per DM --> (large width box size)
        sine_freq = (OWA +
                     IWA) / 2 * 1.1  # cycles per DM --> (OWA + IWA) / 2 + margin (shifting vector of the HDH boxes)

        xx_A, yy_A = np.meshgrid(xpos * sinc_freq1, ypos * sinc_freq2)
        xx_B, yy_B = np.meshgrid(xpos * sinc_freq2, ypos * sinc_freq2)
        xx_C, yy_C = np.meshgrid(xpos * sinc_freq2, ypos * sinc_freq1)

        xx_sine, yy_sine = np.meshgrid(xpos * 2 * np.pi * sine_freq, ypos * 2 * np.pi * sine_freq)

        probe1 = amplitudePW * np.sinc(xx_A) * np.sinc(yy_A) * np.sin(xx_sine)
        probe2 = amplitudePW * np.sinc(xx_B) * np.sinc(yy_B)
        probe3 = amplitudePW * np.sinc(xx_C) * np.sinc(yy_C) * np.sin(yy_sine)
        probes_flatten = []

        probes_flatten.append(probe1.flatten())
        probes_flatten.append(probe2.flatten())
        probes_flatten.append(probe3.flatten())

    else:
        raise ValueError(f"Probe type: " + probe_type + " => does not exist")

    dmcommand_probes = np.zeros((len(posprobes), testbed.number_act))
    for count, num_probe in enumerate(posprobes):
        dmcommand_probes[count] = testbed.indiv_DM_command_to_testbed_command(probes_flatten[count], name_DM_to_probe_in_PW)

    return dmcommand_probes


def simulate_pw_probes(input_wavefront,
                       testbed: Testbed,
                       dmcommand_probes,
                       dm_command=0.,
                       wavelengths=None,
                       pwp_or_btp="pwp",
                       **kwargs):
    """Simulate the acquisition of probe images using Pair-wise.

    Parameters
    ----------
    input_wavefront : complex scalar (uniform WF) or 2d complex array (monochromatic) or 3d complex array (polychromatic)
        Input wavefront in pupil plane.
    testbed : Testbed Optical_element
        Testbed with one or more DM.
    dmcommand_probes : 2D float array of size [len(posprobes), testbed.number_actuators]
        Array of dm commands for each probe
    dm_command : 1D float array or float, default 0
        a command (for all DMs in testbed) around which the probes will be pushed/pulled.
    wavelengths : float or list of floats, default None
        Wavelengths of the probes in m.
    pwp_or_btp : string, default 'pwp'
        type of algorithm used, can be
            'pw' Pair Wise Probing
            'btp' Borde Traub Probing where the probe is pushed positevely

    Returns
    --------
    Probed_images : 3D array
        Cube with all probed images. Use for pair-wise probing.
    """

    number_probes = len(dmcommand_probes)

    if pwp_or_btp == 'btp':
        Probed_images = np.zeros((1 + number_probes, testbed.dimScience, testbed.dimScience))

        # If we are in a polychromatic mode but we need monochromatic instensity
        # we have to be careful with the normalization, because
        # todetector_intensity is normalizing to polychromatic PSF by default
        if np.all(wavelengths == testbed.wav_vec):
            # easy case: we are monochromatic or polychromatic both for images and probes
            # It's either a monochromatic correction, or a polychromatic correction with
            # case polychromatic = 'broadband_pwprobes'
            Ik0 = testbed.todetector_intensity(entrance_EF=input_wavefront,
                                               dm_command=dm_command,
                                               wavelengths=wavelengths,
                                               **kwargs)
        elif isinstance(wavelengths, (float, int)) and wavelengths in testbed.wav_vec:
            # hard case : we are monochromatic for the probes, but polychromatic for the rest of images
            # case polychromatic = 'singlewl' or polychromatic = 'multiwl'
            Ik0 = testbed.todetector_intensity(
                entrance_EF=input_wavefront,
                dm_command=dm_command,
                wavelengths=wavelengths,
                in_contrast=False,
                **kwargs) / testbed.norm_monochrom[testbed.wav_vec.tolist().index(wavelengths)]
        Probed_images[0] = Ik0

    elif pwp_or_btp in ['pw', "pwp", 'pairwise']:
        Probed_images = np.zeros((2 * number_probes, testbed.dimScience, testbed.dimScience))
    else:
        raise ValueError("pwp_or_btp parameter can only take 2 values 'pwp', 'pairwise' for"
                         "Pair Wise Probing or 'btp' for Borde Traub Probing")

    for count, dmcommand_probe in enumerate(dmcommand_probes):

        # If we are in a polychromatic mode but we need monochromatic instensity
        # we have to be careful with the normalization, because
        # todetector_intensity is normalizing to polychromatic PSF by default
        if np.all(wavelengths == testbed.wav_vec):
            # easy case: we are monochromatic or polychromatic both for images and probes
            # It's either a monochromatic correction, or a polychromatic correction with
            # case polychromatic = 'broadband_pwprobes'
            Ikplus = testbed.todetector_intensity(entrance_EF=input_wavefront,
                                                  dm_command=dm_command + dmcommand_probe,
                                                  wavelengths=wavelengths,
                                                  **kwargs)

            if pwp_or_btp in ['pw', "pwp", 'pairwise']:
                Ikmoins = testbed.todetector_intensity(entrance_EF=input_wavefront,
                                                       dm_command=dm_command - dmcommand_probe,
                                                       wavelengths=wavelengths,
                                                       **kwargs)

        elif isinstance(wavelengths, (float, int)) and wavelengths in testbed.wav_vec:
            # hard case : we are monochromatic for the probes, but polychromatic for the rest of images
            # case polychromatic = 'singlewl' or polychromatic = 'multiwl'
            Ikplus = testbed.todetector_intensity(
                entrance_EF=input_wavefront,
                dm_command=dm_command + dmcommand_probe,
                wavelengths=wavelengths,
                in_contrast=False,
                **kwargs) / testbed.norm_monochrom[testbed.wav_vec.tolist().index(wavelengths)]

            if pwp_or_btp in ['pw', "pwp", 'pairwise']:
                Ikmoins = testbed.todetector_intensity(
                    entrance_EF=input_wavefront,
                    dm_command=dm_command - dmcommand_probe,
                    wavelengths=wavelengths,
                    in_contrast=False,
                    **kwargs) / testbed.norm_monochrom[testbed.wav_vec.tolist().index(wavelengths)]

        else:
            raise ValueError(("You are trying to do a pw_difference with wavelength parameters I don't understand. "
                              "Code it yourself in simulate_pw_probes and be careful with the normalization"))

        if pwp_or_btp in ['pw', "pwp", 'pairwise']:
            Probed_images[2 * count] = Ikplus
            Probed_images[2 * count + 1] = Ikmoins

        if pwp_or_btp == 'btp':
            Probed_images[count + 1] = Ikplus

    return Probed_images


def btp_difference(Probed_images, testbed: Testbed, dmcommand_probes, wavelengths=None):
    """ make the difference [I(+probe) - I(0) - psi_k_model] for borde and traub probing.

    Parameters
    ----------
    testbed : Testbed Optical_element
        Testbed with one or more DM.
    dmcommand_probes : 2D float array of size [len(posprobes), testbed.number_actuators]
        Array of dm commands for each probe
    dm_command : 1D float array or float, default 0
        a command (for all DMs in testbed) around which the probes will be pushed/pulled.
    wavelengths : float, default None
        Wavelength of the estimation in m.

    Returns
    --------
    Difference : 3D array
        Cube with image difference for each probes. Use for pair-wise probing.
    """

    Difference = np.zeros((len(dmcommand_probes), testbed.dimScience, testbed.dimScience))

    for count, dmcommand_probe in enumerate(dmcommand_probes):

        # we find the DM used to probe
        for DM_name in testbed.name_of_DMs:
            DM: DeformableMirror = vars(testbed)[DM_name]
            dmcommand = testbed.testbed_command_to_indiv_DM_command(dmcommand_probe, DM_name)
            if (dmcommand == 0).all():
                continue
            else:
                probephase = DM.dmcommand_to_phase(dmcommand)
                break

        # If we are in a polychromatic mode but we need monochromatic instensity
        # we have to be careful with the normalization, because
        # todetector_intensity is normalizing to polychromatic PSF by default
        if np.all(wavelengths == testbed.wav_vec):
            # easy case: we are monochromatic or polychromatic both for images and probes
            # It's either a monochromatic correction, or a polychromatic correction with
            # case polychromatic = 'broadband_pwprobes'

            Int_fp_probe = testbed.todetector_intensity(entrance_EF=1 + 1j * probephase, wavelengths=wavelengths)

        elif isinstance(wavelengths, (float, int)) and wavelengths in testbed.wav_vec:
            # hard case : we are monochromatic for the probes, but polychromatic for the rest of images
            # case polychromatic = 'singlewl' or polychromatic = 'multiwl'

            Int_fp_probe = testbed.todetector_intensity(
                entrance_EF=1 + 1j * probephase, wavelengths=wavelengths,
                in_contrast=False) / testbed.norm_monochrom[testbed.wav_vec.tolist().index(wavelengths)]

        # Ikplus - Ik0 - psi_k_model
        Difference[count] = Probed_images[count + 1] - Probed_images[0] - Int_fp_probe

    return Difference


def pw_difference(Probed_images):
    """ Calculate the difference of images [I(+probe) - I(-probe)]

    Parameters
    ----------
    Probed_images

    Returns
    --------
    Difference : 3D array
        Cube with image difference for each probes. Use for pair-wise probing.
    """
    nb_probes = Probed_images.shape[0] // 2

    Difference = np.zeros((nb_probes, Probed_images.shape[1], Probed_images.shape[2]))

    for count in range(nb_probes):
        # kplus - Ikmoins
        Difference[count] = Probed_images[2 * count] - Probed_images[2 * count + 1]

    return Difference


SCC_ESTIMATION_MODES = ("scc_chopper", "scc_classical")


def is_scc_estimator(technique):
    """Return True for the SCC estimators (``scc`` is kept as a chopper alias)."""
    technique = str(technique).lower()
    return technique in SCC_ESTIMATION_MODES or technique == "scc"


def scc_sideband_position(coronagraph, image_dim, wavelength=None):
    """Return the lateral OTF peak offset as ``(row, column)`` in pixels.

    The pinhole position is stored as ``(x, y)`` in the Lyot plane, whereas
    numpy image axes are ``(y, x)``. The MFT sampling gives the conversion
    between a Lyot-plane displacement and an OTF frequency.
    """
    ratio = 1. if wavelength is None else wavelength / coronagraph.wavelength_0
    scale = image_dim / (2 * coronagraph.prad * coronagraph.Science_sampling * ratio)
    position_xy = np.asarray(coronagraph.scc_ref_hole_pos_pix, dtype=float) * scale
    return position_xy[::-1]


def scc_default_sideband_radius(coronagraph, image_dim, wavelength=None):
    """Estimate the radial extent of an SCC sideband in OTF pixels.

    The lateral OTF peak is the cross-correlation of the Lyot stop and the
    reference pinhole, so its radius is (D_Lyot + D_pinhole) / 2 in the Lyot
    plane, scaled to OTF pixels.
    """
    ratio = 1. if wavelength is None else wavelength / coronagraph.wavelength_0
    lyot_radius_pix = coronagraph.diam_lyot_pix / 2
    pupil_extent = lyot_radius_pix + coronagraph.scc_ref_hole_rad_pix
    lobe_radius = pupil_extent * image_dim / (2 * coronagraph.prad * coronagraph.Science_sampling * ratio)
    return lobe_radius


def scc_extract_sideband(differential_intensity,
                         center,
                         radius,
                         mode="scc_chopper",
                         tukey_fraction=0.05,
                         sideband=1,
                         return_window=False):
    """Isolate one SCC lateral peak of an image.

    Both modes use a radial Tukey window to isolate the selected lateral OTF
    lobe. For chopper mode the input is the on/off differential intensity and
    the returned array is the inverse Fourier transform of the isolated
    cross-term sideband. For classical mode the input is the on-pinhole image
    only: the selected lobe is recentred before the inverse Fourier transform,
    and the negative sideband is conjugated to preserve the field orientation.
    """
    differential_intensity = np.asarray(differential_intensity)
    if differential_intensity.ndim != 2 or differential_intensity.shape[0] != differential_intensity.shape[1]:
        raise ValueError("The SCC differential image must be a square 2D array.")

    mode = str(mode).lower()
    if mode == "scc":
        mode = "scc_chopper"
    if mode not in SCC_ESTIMATION_MODES and mode not in ("chopper",):
        raise ValueError(f"Unknown SCC extraction mode '{mode}'.")
    if sideband not in (1, -1):
        raise ValueError("sideband must be +1 or -1.")

    if radius <= 0:
        raise ValueError("The SCC sideband radius must be positive.")

    center = np.asarray(center, dtype=float)
    original_shape = differential_intensity.shape
    original_dim = original_shape[0]

    # Calculate the minimum padded size needed to fit the full window
    # (center ± radius) without wraparound in the Fourier transform.
    max_offset = np.max(np.abs(sideband * center)) + radius
    required_dim = int(2 * np.ceil(max_offset + 1))
    if required_dim % 2 == 1:
        required_dim += 1

    if required_dim > original_dim:
        # Zero-pad the image symmetrically to avoid wraparound artifacts.
        pad_total = required_dim - original_dim
        pad_before = pad_total // 2
        pad_after = pad_total - pad_before
        differential_intensity = np.pad(
            differential_intensity,
            ((pad_before, pad_after), (pad_before, pad_after)),
            mode='constant')
        scale = required_dim / original_dim
        center = center * scale
        radius = radius * scale

    shape = differential_intensity.shape

    window = tukey_window(shape, sideband * center, radius, fraction=tukey_fraction)

    otf = np.fft.fftshift(np.fft.fft2(differential_intensity))
    filtered_otf = otf * window
    if mode in ("scc_classical",):
        # Recentre the selected lobe before returning to the image plane.
        # The remaining fractional-pixel shift is calibrated by the EFC matrix.
        shift = -sideband * np.rint(center).astype(int)
        filtered_otf = np.roll(filtered_otf, (shift[0], shift[1]), axis=(0, 1))

    cross_term = np.fft.ifft2(np.fft.ifftshift(filtered_otf))
    if mode in ("scc_classical",) and sideband == -1:
        cross_term = np.conj(cross_term)

    # Crop back to the original image size if we padded.
    if cross_term.shape[0] != original_dim:
        pad_total = cross_term.shape[0] - original_dim
        crop_before = pad_total // 2
        crop_after = pad_total - crop_before
        cross_term = cross_term[crop_before:cross_term.shape[0] - crop_after,
                                crop_before:cross_term.shape[1] - crop_after]

    if return_window:
        return cross_term, window
    return cross_term


def scc_classical_measure_from_intensity(image_on,
                                         coronagraph,
                                         wavelength=None,
                                         sideband_radius=None,
                                         tukey_fraction=0.05,
                                         sideband="plus"):
    """Extract a complex SCC measurement from an on-pinhole image only.

    The Tukey window isolates the selected lateral OTF lobe. The lobe is then
    recentred and inverse Fourier transformed to obtain a focal-plane complex
    measurement suitable for dark-hole masking and EFC calibration.
    """
    image_on = np.asarray(image_on)
    if image_on.ndim != 2 or image_on.shape[0] != image_on.shape[1]:
        raise ValueError("The SCC on image must be a square 2D array.")

    if sideband in ("plus", "+", 1):
        sideband_sign = 1
    elif sideband in ("minus", "-", -1):
        sideband_sign = -1
    else:
        raise ValueError("sideband must be 'plus' or 'minus'.")

    image_dim = image_on.shape[0]
    center = scc_sideband_position(coronagraph, image_dim, wavelength=wavelength)
    if sideband_radius is None:
        sideband_radius = scc_default_sideband_radius(coronagraph, image_dim, wavelength=wavelength)

    return scc_extract_sideband(image_on,
                                center,
                                sideband_radius,
                                mode="scc_classical",
                                tukey_fraction=tukey_fraction,
                                sideband=sideband_sign)


def scc_estimate_from_fields(fields_on,
                             fields_off,
                             coronagraph,
                             wavelength=None,
                             mode="scc_chopper",
                             sideband_radius=None,
                             tukey_fraction=0.05,
                             sideband="plus"):
    """Reconstruct a complex field from SCC acquisitions.

    For ``scc_chopper``, ``fields_on`` and ``fields_off`` are the complex
    focal fields measured with the reference pinhole open and closed. Their
    intensity difference is ``|A+B|^2 - |A|^2 = |B|^2 + A B^* + A^* B``.
    Isolating one lateral OTF peak gives ``A B^*`` (or its conjugate), which
    is normalized by the measured reference field ``B = fields_on - fields_off``.

    For ``scc_classical``, only ``fields_on`` is used. The on-image intensity is
    filtered with a radial Tukey window, recentred, and inverse transformed.

    Parameters
    ----------
    fields_on : array_like, complex, shape (N, N)
        Square 2D complex focal field acquired with the reference pinhole
        open.
    fields_off : array_like, complex, shape (N, N), optional
        Square 2D complex focal field acquired with the reference pinhole
        closed. Required for ``scc_chopper`` mode; unused in ``scc_classical``
        mode, where it may be ``None``.
    coronagraph : Coronagraph
        Coronagraph instance providing the SCC pinhole position, radius,
        and science sampling used to locate and size the OTF sideband.
    wavelength : float, optional
        Wavelength at which the fields were acquired. Defaults to the
        coronagraph reference wavelength when ``None``.
    mode : {"scc_chopper", "scc_classical"}, optional
        Estimation mode (default "scc_chopper"). ``"scc"`` and
        ``"chopper"`` are accepted as aliases for ``"scc_chopper"``.
    sideband_radius : float, optional
        Radial extent of the OTF sideband in pixels. Defaults to
        ``scc_default_sideband_radius`` when ``None``.
    tukey_fraction : float, optional
        Fraction of the window radius over which the Tukey taper extends
        (default 0.05).
    sideband : {"plus", "minus"}, optional
        Which lateral OTF lobe to isolate (default "plus"). The negative
        sideband result is conjugated to preserve the field orientation.

    Returns
    -------
    numpy.ndarray, complex, shape (N, N)
        Reconstructed complex focal-plane field suitable for dark-hole
        masking and EFC calibration.
    """
    fields_on = np.asarray(fields_on)
    mode = str(mode).lower()
    if mode in ("scc_classical",):
        return scc_classical_measure_from_intensity(np.abs(fields_on)**2,
                                                    coronagraph,
                                                    wavelength=wavelength,
                                                    sideband_radius=sideband_radius,
                                                    tukey_fraction=tukey_fraction,
                                                    sideband=sideband)

    fields_off = np.asarray(fields_off)
    if fields_on.shape != fields_off.shape or fields_on.ndim != 2:
        raise ValueError("fields_on and fields_off must have the same square 2D shape.")
    if mode == "scc":
        mode = "scc_chopper"
    if mode not in ("scc_chopper", "chopper"):
        raise ValueError(f"Unknown SCC field-estimation mode '{mode}'.")

    reference = fields_on - fields_off
    reference_power = np.abs(reference)**2
    if not np.any(reference_power > 0):
        raise ValueError("The SCC reference field is zero: check the pinhole and its position.")

    if sideband in ("plus", "+", 1):
        sideband_sign = 1
    elif sideband in ("minus", "-", -1):
        sideband_sign = -1
    else:
        raise ValueError("sideband must be 'plus' or 'minus'.")

    image_dim = fields_on.shape[0]
    center = scc_sideband_position(coronagraph, image_dim, wavelength=wavelength)
    if sideband_radius is None:
        sideband_radius = scc_default_sideband_radius(coronagraph, image_dim, wavelength=wavelength)

    differential_intensity = np.abs(fields_on)**2 - np.abs(fields_off)**2
    cross_term = scc_extract_sideband(differential_intensity,
                                      center,
                                      sideband_radius,
                                      mode=mode,
                                      tukey_fraction=tukey_fraction,
                                      sideband=sideband_sign)

    # Regularize only at the numerical noise level. Away from the pinhole
    # reference these pixels carry no usable SCC information.
    regularization = max(float(np.max(reference_power)) * 1e-12, np.finfo(float).tiny)
    if sideband_sign == 1:
        estimate = cross_term * reference / (reference_power + regularization)
    else:
        estimate = np.conj(cross_term) * reference / (reference_power + regularization)
    return np.asarray(estimate, dtype=np.complex128)
