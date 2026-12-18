..  _run-asterix-label:

.. |_| unicode:: 0xA0 
   :trim:

Basic Asterix Tutorial with THD2 model
-----------------------------------------------

This sections is if you want to use the code as it currently set up, in the THD2 configuration.
To run Asterix you first need a parameter .ini file describing all the testbed configuration and a python file to call the main. 
An example of these files are provided in the package: 
`Example_param_file.ini <https://github.com/johanmazoyer/Asterix/blob/master/Asterix/Example_param_file.ini>`_ and 
`example_run_asterix.py <https://github.com/johanmazoyer/Asterix/blob/master/Asterix/example_run_asterix.py>`_.

Tutorial notebooks can be found in `a dedicated folder <https://github.com/johanmazoyer/Asterix/tree/master/notebooks>`_.

Run Asterix in THD2 mode
+++++++++++++++++++++++++++++++++

If you wish to run a correction with this example configuration 
with the THD2 testbed, just run:

.. code-block:: python

    import os
    from Asterix import main_THD, Asterix_root
    main_THD.runthd2(os.path.join(Asterix_root, 'Example_param_file.ini'))

Please avoid running Asterix directly in the Asterix install directory to avoid saving .fits files everywhere.
The first parameter of the parameter file is ``Data_dir``. By default it is set to '.' which means no target directory
is set and outputs will be saved to some pre-defined default locations. There are several options for this:

1. Create your own parameter file by copying ``Example_param_file.ini`` into another directory and to create
your own python file which calls ``main_THD.runthd2()``.

2. Leave the parameter file entry ``Data_dir`` in whichever file you are reading set to '.', which will look for a
directory called ``asterix_data`` in your home directory and save all data there. If the code can't find it, it will create one.

3. You can create the environment variable ``ASTERIX_DATA_PATH`` on your local machine which will define the top-level
directory to which all your data outputs from Asterix will be saved.

.. code-block:: python

    from Asterix import main_THD
    main_THD.runthd2(os.path.join(path_to_my_param_file, 'my_param_file.ini'))

To run several simulations with slightly different parameters, you can override one of the parameters directly from the main. 
For example:

.. code-block:: python

    from Asterix import main_THD
    main_THD.runthd2(os.path.join(path_to_my_param_file, 'my_param_file.ini'),
                     NewCoronaconfig={"corona_type" : 'fqpm'})

will override the current corona_type parameter and replace it with "fqpm", leaving all other parameters unchanged.

When you run Asterix, the first time several directories will be created:

* Model_local/ contains all .fits files that are essentials to the correction but that can be measured, even if it can take a long time.

* Interaction_Matrices/ is the directory where Matrices are saved, both for estimation (e.g. pair-wise) and correction (e.g. Interaction Matrices).

* Results/ where it will save the results of your correction. The code will automatically create a directory in Results/Name_Experiment/ where 'Name_Experiment' is a parameter in the .ini file and will be preceded by a time stamp.

* Labview/ Finally, if the parameter 'onbench' is set to True, the code will create a directory to put matrices in the format needed to control the THD2 testbed. 


As with a lot of functions in Asterix, ``runthd2()`` has been set up with a mode where each optical plane is saved to .fits file for debugging purposes.
Use with caution, as this can generate a lot of fits especially if in a loop. To use this option, set up the keyword ``dir_save_all_planes`` to an existing path directory.
What is saved if you activate this option in runthd2() was carefully thougth about, to avoid sending thousands of .fits files:

* Dark Hole Mask
* PWP Estimate at each iteration.
* 1 full run through testbed (~17 fits file for 1 DM testbed -one before and after each planes more or less-) at each iteration.

What is not saved by default, but can be easily done by setting up the keyword ``dir_save_all_planes`` to an existing path directory, individually for these functions:

* PWP Matrix (nb_probes*17 fits for 1 DM testbed)
* EFC Matrix (nb_actuator*17 fits for 1 DM testbed)
* PWP difference (nb_probes x17 fits for 1 DM testbed), at each iteration


Description of the parameter file
+++++++++++++++++++++++++++++++++++++++++

General configuration
~~~~~~~~~~~~~~~~~~~~~~
Data_dir: string path to directory to save matrices and results.

onbench: bool, On bench or numerical simulation ? If true this will save a matrix 
to be applied on the THD2 testbed

Then there are several part of the confiration file, corresponding to several part of the testbed or correction. 

[modelconfig]
~~~~~~~~~~~~~~~~~~~~~~
First the [modelconfig] section defines the most important parameters that are used by all other subsystems. 
This also defines the entrance pupil plane of the testbed.

    - ``wavelength_0`` : float, central wavelength (in meters).
    - ``Delta_wav`` : float, Spectral band (in meters).
    - ``nb_wav`` : int, Number of monochromatic images in the spectral band (must be odd number). Ignored if ``Delta_wav`` = 0.
    - ``mandatory_wls`` : list of floats. Specific wavelengths that need to appear to simulate the polychromatic image, ignored if ``Delta_wav`` = 0. Must be in the range ``]wavelength_0 - Delta_wav/2 , wavelength_0 + Delta_wav/2[``. Default is an empty list (``mandatory_wls = ,``). In the case of an empty list case, the nb_wav simulation wavelengths are chosen to be well equally distributed in the Delta_wav. This is an advanced user parameter as it might break the polychromatic correction so usually it is hidden in the parameter file but can be access manually.
    - ``dimScience`` : int, detector science image size (in pixels).
    - ``Science_sampling`` : float, Sampling in the detector science image lambda/Entrance_pupil_diameter (in pixels).
    - ``diam_pup_in_m`` : float, pupil diameter (in meters).
    - ``diam_pup_in_pix`` : int, pupil diameter (in pixels).
    - ``overpadding_pupilplane_factor`` : overpadding pupil plane factor if 2: the pupil of diameter ``2*diam_pup_in_pix`` is in a ``2*overpadding_pupilplane_factor*diam_pup_in_pix`` array.
    - ``filename_instr_pup`` : Instrument entrance pupil definition. Several keywords are already defined:

                                - "Clear" for no pupil at all (clear plane)
                                - "RoundPup" for a round pupil of radius diam_pup_in_m
                                - "RomanPup" for HLC Roman Pupil on THD
                                - "RomanPupTHD2" for HLC Roman Pupil on THD (rotated by -0.9 degrees)
                                - "VLTPup", the VLT pupil.
                                - an existing full path to a .fits file that will be used to define the pupil (e.g. ``filename_instr_pup`` = "/path/roman_pup_500pix_center4pixels.fits"). The pupil in the .fits file is assumed to be at the dimension of the pupil (no overpadding) and will automatically be rebined at ``diam_pup_in_pix``.
    - ``entrance_pup_rotation`` : if the pupil is not clear or round, you can rotate the pupil using this parameter. Angle in degrees in counter-clockwise direction. The rotated pupil will be used for matrix and correction. This will save the rotated pupil in the Model_local/ directory.
    - ``grey_pupils`` : boolean. If True, all the pupils will be created 10x larger than ``diam_pup_in_pix`` and then rebinned to ``diam_pup_in_pix`` to avoid numerical error due to crenellation at the exception of pupils that are read from a .fits file, which are always rebinned from the sixe of the .fits.
   

[DMconfig]
~~~~~~~~~~~~~~~~~~~~~~
The [DMconfig] section define the parameter for DMs:

    - ``MinimumSurfaceRatioInThePupil`` : minimum ratio of energy of the influence function inside the pupil wrt to energy of the influence function so that the actuator are included into the basis. The lowest the more actuators are considered.

Parameters that have to be define for each DMs:

    - ``DM#_active`` : bool, Switch on/off DM#.
    - ``DM#_z_position`` : float, in meter, distance from the pupil in a collimated beam.
    - ``DM#_filename_actu_infl_fct`` : string, filename of the actuator influence function (inside Model directory).
    - ``DM#_Generic`` : bool, in the case of a generic DM (DM#_Generic =True), we need only one more parameter to define the DM: the number of actuator N_act1D in one of its principal direction. We need N_act1D > diam_pup_in_m / DM_pitch, so that the DM is larger than the pupil. The DM will then be automatically defined as squared with N_act1DxN_act1D actuators and the puil centered on this DM. careful this not change the  DM#_pitch and the aperture diameter. If you want to have more actuators in the pupil, you migh want to change those as well.

If ``DM#_Generic`` is True:

    - ``DM#_pitch`` : float, in meter, pitch of the DM (distance between actuators).
    - ``DM#_Nact1D`` : int, number of actuator in one of its principal direction.

If ``DM#_Generic`` is False:

    - ``DM#_filename_grid_actu`` : string, filename of the grid of actuator positions in unit of pupil diameter with (0,0)=center of the pupil. This fits must have PITCHV and PITCHH param in the header
    - ``DM#_filename_active_actu`` : string, filename to put if not all actuators are active as in the case of circular DM on THD2.

Misregistration parameters:

    - ``DM#_misregistration`` : bool, if true, use difference between testbed model use to create matrix and the one use for correction. If ``DM#_misregistration`` is True:

                                    - ``DM#_xerror`` : float, x-direction misalignement in actuator pitch between matrix measurement and correction.
                                    - ``DM#_yerror`` : float, y-direction misalignement in actuator pitch between matrix measurement and correction.
                                    - ``DM#_angerror`` : float, rotation misalignement in degree between matrix measurement and correction.
                                    - ``DM#_gausserror`` : float, influence function size error between matrix measurement and correction (1=100% error).


[Coronaconfig]
~~~~~~~~~~~~~~~~~~~~~~
The [Coronaconfig] section contains the coronagraph parameter.

    - ``filename_instr_apod`` : string, Apodisation pupil definition (pupil after the DMS at the entrance of the coronagraph in Roman). Several keywords are already defined:

                                - "Clear" for no apodizer at all (clear plane): this is the case in THD2.
                                - "RoundPup" for a round pupil of radius ``diam_pup_in_m``.
                                - "RomanPup" for HLC Roman Pupil on THD.
                                - "RomanPupTHD2" for HLC Roman Pupil on THD (rotated by -0.9 degrees).
                                - "SphereApod" for the current sphere apodizer.
                                - an existing full path to a .fits file that will be used to define the pupil (e.g. ``filename_instr_apod`` = "/path/roman_pup_500pix_center4pixels.fits"). The pupil in the .fits file is assumed to be at the dimension of the pupil and will automatically be rebined at ``diam_pup_in_pix``. If you want this pupil to be smaller than the entrance pupil you have to overpad your .fits file.
    
    - ``apod_pup_rotation`` : float, if the pupil is not clear or round, you can rotate the pupil using this parameter. Angle in degrees in counter-clockwise direction. The rotated pupil will be used for matrix and correction. This will save the rotated pupil in the Model_local/ directory. 
    - ``filename_instr_lyot`` : string, Lyot pupil definition (pupil after the DMS at the entrance of the coronagraph in Roman). Several keywords are already defined:

                                - "Clear" for no Lyot pupil at all (clear plane).
                                - "RoundPup" for a round pupil of radius ``diam_pup_in_m``.
                                - "RomanLyot" for HLC Roman Pupil. ``diam_lyot_in_m`` is not used, the pupil radius to Lyot radius ratio is harcoded. 
                                - "RomanLyotTHD2" for HLC Roman Lyot on THD (rescaled because of the lyot plane dezoom and rotated by -0.9 degrees). ``diam_lyot_in_m`` is not used, the pupil radius to Lyot radius ratio is harcoded. 
                                - "SphereLyot" for SPHERE Lyot stop (currently dead actuators mask are not implemented). ``diam_lyot_in_m`` is not used, the pupil radius to Lyot radius ratio is harcoded. 
                                - an existing full path to a .fits file that will be used to define the pupil (e.g. ``filename_instr_lyot`` = "/path/roman_lyot_500pix_center4pixels.fits"). The pupil in the .fits file is assumed to be at the dimension of the pupil and will automatically be rebined at ``diam_pup_in_pix``. If you want this pupil to be smaller than the entrance pupil you have to overpad your .fits file (``diam_lyot_in_m`` parameter will be ignored)
    
    - ``lyot_pup_rotation`` : float, if the pupil is not clear or round, you can rotate the pupil using this parameter. Angle in degrees in counter-clockwise direction. The rotated pupil will be used for matrix and correction. This will save the rotated pupil in the "Model_local/"" directory. 
    - ``diam_lyot_in_m`` : float, lyot diameter (in meters). Only use in the case of a RoundPup Lyot stop (``filename_instr_lyot`` = "RoundPup"). Value for THD2 clear Lyot is 8.035mm = 8.1*0.97 (rayon Lyot * de-zoom entrance pupil plane / Lyopt plane).
    - ``corona_type`` : Can be 'fqpm' or 'knife', 'vortex', 'wrapped_vortex', 'classiclyot' or 'HLC'.

If knife coronagraph:

    - ``knife_coro_position`` : string, where light passes ('left', 'right', 'top', 'bottom').
    - ``knife_coro_offset`` : float, offset of the knife in lambda/pupil diameter.

If classiclyot or HLC:

    - ``rad_lyot_fpm`` : float radius of the classical Lyot FPM in lambda/pupil diameter.

If HLC:

    - ``transmission_fpm``: float, we define the transmission in intensity at ``vawelength_0``.
    - ``phase_fpm`` : float, phase shift at ``vawelength_0``.

If FQPM:

    - ``err_fqpm`` : float, phase error on the pi phase-shift (in rad).

If Vortex :

    - ``vortex_charg`` : even int, charge of the vortex.

If phase coronagraph:

    - ``achrom_phase_coro`` : bool. We can choose to use it in achromatic mode (the phase focal plane mask diplays the same behavior for each wavelengths) or not (phase is introduced by material step and therefore chromatic behavior).

Self-Coherent Camera (SCC, Baudoz et al. 2006):

    - ``scc`` : bool. If True, a small reference pinhole is added in the opaque part of the Lyot stop (outside its clear aperture).
    - ``scc_ref_hole_rad`` : float, radius of the SCC reference pinhole, in units of the entrance pupil radius (in the Lyot plane).
    - ``scc_ref_hole_pos`` : list of 2 floats (x, y), position of the center of the SCC reference pinhole, in units of the Lyot stop diameter D_L (in the Lyot plane, D_L = 2 * (diam_lyot_in_m / diam_pup_in_m) entrance-pupil radii for a RoundPup Lyot stop, and the entrance pupil diameter otherwise).  It must be located in the opaque part of the Lyot stop, i.e. outside the clear aperture (r > 0.5) and fit in the simulated Lyot plane (see ['overpadding_pupilplane_factor'] parameter). It must also sample the light diffracted by the focal plane mask: for a perfect coronagraph (fqpm, vortex) this light lies outside the geometric pupil (r > 1 entrance-pupil radius), on a diagonal for the fqpm (whose diffracted lobes are at 45 deg). Finally, Eq. 25 of Mazoyer et al. 2013 (A&A 555, A86) requires ``|scc_ref_hole_pos| > (3 D_L + d_ref) / 2 = 1.5 + scc_ref_hole_rad * diam_pup_in_m / (2 * diam_lyot_in_m)`` (D_L = Lyot stop diameter, d_ref = pinhole diameter) so that the lateral peaks of the Fourier transform of the science image are separated from the central peak (Fig. 6 of the paper); a warning is issued if this is not satisfied. This typically requires a large ['overpadding_pupilplane_factor'] (e.g. 3.5), as in the shipped parameter files where the default is (1.14, 1.14) (~2.2 entrance-pupil radii for diam_lyot_in_m / diam_pup_in_m = 7.985e-3 / 8.3e-3).

    At propagation time, ``EF_through`` (and therefore ``todetector`` and ``todetector_intensity``) accepts a ``pinhole_scc`` keyword set to ``"on"`` or ``"off"`` to open or close the reference pinhole without modifying the Lyot stop (default: the ``scc`` value chosen in the parameter file). This makes it easy to measure the reference wave alone, e.g. ``EF_ref = testbed.todetector(pinhole_scc="on") - testbed.todetector(pinhole_scc="off")``.


[Estimationconfig]
~~~~~~~~~~~~~~~~~~~~~~
The [Estimationconfig] section contains the estimator parameters. An estimator is the thing that measure something you want to correct. 

    - ``estimation`` : string, FP WF sensing : 'perfect' or 'pwp'.
    - ``Estim_bin_factor`` : int, We bin the estimation images used for PWP / perfect estim by this factor. this way dimEstim = dimScience / Estim_bin_factor and  Estim_sampling = Science_sampling / Estim_bin_factor. Be careful, this raise an error if Estim_sampling < 3.

If ``estimation`` = 'pwp' or 'btp':

    - ``name_DM_to_probe_in_PW`` : str, Name of the DM used for PWP.
    - ``probes_shape`` : str, shape of the probes. can be "actu", "sinc", "gaussian"
    - ``sigma_probe`` : float, Sigma value in pitch value of the gaussian (if probes_shape = "gaussian")
    - ``amplitudePW`` : float, Amplitude of PWP probes or BTP (in nm).
    - ``SmallPhaseHypPWP`` : Small phase hypothesis in the pwp matrix. If True in PWP exp(i phi_probe) = 1+ i.phi_probe. Else  exp(i.phi_probe).
    - ``posprobes`` : list of int, Actuators used for PWP or BTP (DM in pupil plane).
    - ``cut`` : float, Threshold to remove pixels with bad estimation of the electric field.


[Correctionconfig]
~~~~~~~~~~~~~~~~~~~~~~
The [Correctionconfig] section contains the corrector parameters. An estimator receive an estimation and send DM command to correct for it.

    - ``DH_shape`` :  string, "circle", "square" or "noDH" (all FP is corrected, depending on the DM(s) size). Not case sensitive.

If ``DH_shape`` == 'square':

    - ``corner_pos`` = list of float such as ``xmin, xmax, ymin, ymax``. Position of the corners of the DH in lambda/Entrance_pupil_diameter.

If ``DH_shape`` == 'circle':

    - ``DH_side`` : string, "Full", "Left", "Right", "Top", "Bottom" to correct one side of the fp. Not case sensitive.
    - ``Sep_Min_Max`` : circle inner and outer radii of the circle DH size in lambda/D.
    - ``circ_offset`` : float, if ``circ_side`` != "Full", remove separation closer than circ_offset (in lambda/Entrance_pupil_diameter).
    - ``circ_angle`` : float, if ``circ_side`` != "Full", we remove the angles closer than circ_angle (in degrees) from the DH.

Matrix parameters:

    - ``DM_basis`` : string, Actuator basis. Currently 'fourier' or 'actuator'. Same parameter for all DMs. Not case sensitive.
    - ``SmallPhaseHypEFCEFC`` : Bool, small phase hypothesis. If True : when applying modes on the DMs we, do a small phase assumption : exp(i phi_basis) = 1+ i.phi_basis. If False we keep exp(i phi_basis).
                        In both case, if the DMs are not initially flat (non zero initial_DM_command), we do not make the small phase assumption for initial DM phase.
    - ``correction_algorithm`` : 'efc' for Electric Field Conjugation, 'em' for Energy Minimization, 'sm' for Stroke Minimization, or 'steepest'. Not case sensitive.

If EFC:

    - ``amplitudeEFC`` : float, in nm the value by which actuator is pushed when creating the EFC basis. 
    - ``regularization`` : string, regularization when truncated modes in the inversion 'truncation' or 'tikhonov'.

if ``onbench`` is True:

    - ``Nbmodes_OnTestbed`` : int, number of mode for the inversion


[Loopconfig]
~~~~~~~~~~~~~~~~~~~~~~
Configuration of the loop. The loop is an estimation and a correction which send a command to the DM:

    - ``Number_matrix`` : int>1, Number of time we recompute the Interraction Matrix.
    - ``Nbiter_corr`` : integer or a list of integers, number of iterations in each loop. if you want several iterations with different mode ex: 2,3,2.
    - ``Nbmode_corr`` :  integer or a list of integers, EFC modes !! Must be of the same size than Nbiter_corr !! ex 330, 340, 350.
    - ``gain`` : float, between 0 and 1, EFC correction gain.
    - ``Linesearch`` : bool, if true, the code will find the best EFC modes for each iteration in Nbiter_corr (Nbmode_corr is not used in this case). The best modes is chosen in a list automatically selected depending on hte Number of modes of the system.


[SIMUconfig]
~~~~~~~~~~~~~~~~~~~~~~
Finally the last parameter section is dependent on the experiement you are launching. Aberrations, noise, etc.

    - ``Name_Experiment`` : string use to save the results.
    
Amplitude aberrations:

    - ``set_amplitude_abb`` : bool if true, add Amplitude aberrations.
    - ``set_random_ampl`` : bool. If true we generate a new amplitude map each time. Else, we load the one in ``ampl_abb_filename``.
    - ``ampl_abb_filename`` : if 'Amplitudebanc_200pix_center4pixels' take the amplitude of the testbed. If ``set_random_ampl = False`` and ``ampl_abb_filename`` = '', we take the last generated map of amplitude aberration.
    
if set_random_ampl is True:

    - ``ampl_rms`` : float, amount in % in amplitude (not intensity) (between 0 and 100).
    - ``ampl_rhoc`` : float, cutoff frequency parameter. See Bordé et al. 2006.
    - ``ampl_slope`` : float, power slope of the amplitude aberration.
    
Upstream phase aberrations:

    - ``set_UPphase_abb`` : bool if true, add phase aberrations in the entrance pupil plane.
    - ``set_UPrandom_phase`` : bool. If true we generate a new phase map each time. Else, we load the one in ``UPphase_abb_filename``.
    - ``UPphase_abb_filename`` : string, Load a phase map with this fits name. If ``ampl_abb_filename`` = 'Amplitude_THD2' we load the THD2 amplitude map. If ``set_random_ampl = False`` and ``ampl_abb_filename`` = '', we take the last generated map of amplitude aberrations.
    
if set_UPrandom_phase is True:

    - ``UPopd_rms`` : float, phase rms (in meter).
    - ``UPphase_rhoc`` : float, cutoff frequency parameter. See Bordé et al. 2006.
    - ``UPphase_slope`` : float, power slope of the up phase aberration.
    
Downstream phase aberrations:

    - ``set_DOphase_abb`` : bool if true, add phase aberrations in the Lyot pupil plane.
    - ``set_DOrandom_phase`` : bool. If true we generate a new phase map each time. Else, we load the one in DOphase_abb_filename.
    - ``DOphase_abb_filename`` : string, Load a phase map with this fits name. If ``set_random_ampl = False`` and ``ampl_abb_filename`` = '', we take the last generated map of amplitude aberrations.
    

if set_DOrandom_phase is True:

    - ``DOopd_rms`` : float phase rms (in meter).
    - ``DOphase_rhoc`` : float, cutoff frequency parameter. See Bordé et al. 2006.
    - ``DOphase_slope`` : float, power slope of the up phase aberrations.

Photon Noise:

    - ``nb_photons`` : float, number of photons entering the telescope. If 0, no photon noise.


