"""
Runs the simulation multiple times and finds the maximum positron
yield variation with a specified independent variable.
"""
import os
from tqdm import tqdm
import numpy as np

from core.xray import Xray      #pylint: disable=import-error
from core.xray_lambertian import XrayLambertian #pylint: disable=import-error
from core.xray_lambertian_Ge import XrayLambertianGe #pylint: disable=import-error
from core.xray_lambertian_Pd import XrayLambertianPd #pylint: disable=import-error
from core.xray_line import XrayLine         #pylint: disable=import-error
from core.xray_line_twave import XrayTwave  #pylint: disable=import-error
from core.gamma import Gamma    #pylint: disable=import-error
from analysis.hit_counter import HitCounter #pylint: disable=import-error
from analysis.hit_counter_line import HitCounterLine #pylint: disable=import-error
from analysis.hit_counter_twave import HitCounterTwave  #pylint: disable=import-error
from data_collection.data_params import deep, deep_line, accurate   #pylint: disable=import-error
from data_analysis.optimise_delay import write_data_csv #pylint: disable=import-error
from data_analysis.plot_optimise_data import plot_optimised_data    #pylint: disable=import-error

def run_hit_counter_var(
        var: dict,
        params: dict = None,
        sampling: dict = None,
        xray_type: str = 'uniform'
        ):
    """Runs hit counter while changing variable var

    Args:
        var (dict): variable to vary {'name': float}
        params (dict): parameters of experiment. Defaults to accurate.
        sampling (dict): sampling parameters. Defaults to deep.
        xray_type (str, optional): Type of xray source use e.g. 'lambertian'. Defaults to 'uniform'.

    Raises:
        ValueError: When calling for an unsupported Xray source type
    """
    if dict is None:
        params = accurate
    if sampling is None:
        sampling = deep

    varied_params = {**params, **var}
    if xray_type == 'uniform':
        xray = Xray(
            fwhm = varied_params['fwhm'],
            rotation = varied_params['rotation'],
            n_samples_angular = sampling['angle samples'],
            n_samples = sampling['samples per angle']
        )

    elif xray_type == 'lambertian':
        xray = XrayLambertian(
            fwhm = varied_params['fwhm'],
            rotation = varied_params['rotation'],
            n_samples_angular = sampling['angle samples'],
            n_samples = sampling['samples per angle']
        )
    
    elif xray_type == 'lambertian_Ge':
        xray = XrayLambertianGe(
            fwhm = varied_params['fwhm'],
            rotation = varied_params['rotation'],
            n_samples_angular = sampling['angle samples'],
            n_samples = sampling['samples per angle']
        )

    elif xray_type == 'lambertian_Pd':
        xray = XrayLambertianPd(
            fwhm = varied_params['fwhm'],
            rotation = varied_params['rotation'],
            n_samples_angular = sampling['angle samples'],
            n_samples = sampling['samples per angle']
        )

    elif xray_type == 'line':
        if sampling == deep:
            sampling = deep_line
        xray = XrayLine(
            fwhm = varied_params['fwhm'],
            rotation = varied_params['rotation'],
            line_length = varied_params['line length'],
            n_samples_angular = sampling['angle samples'],
            n_samples = sampling['samples per angle'],
            n_line_samples = sampling['line samples']
        )

    elif xray_type == 'twave':
        if sampling == deep:
            sampling = deep_line
        xray = XrayTwave(
            fwhm = varied_params['fwhm'],
            rotation = varied_params['rotation'],
            line_length = varied_params['line length'],
            wave_speed = varied_params['wave speed'],
            n_samples_angular = sampling['angle samples'],
            n_samples = sampling['samples per angle'],
            n_line_samples = sampling['line samples']
        )

    else:
        raise ValueError(f'Invalid xray type: {xray_type}. Expected "uniform", "lambertian", or "line".')


    gamma = Gamma(
        x_pos = varied_params['x pos'],
        pulse_length = varied_params['pulse length'],
        height = varied_params['pulse height'],
        off_axis_dist = varied_params['off axis dist']
    )

    if xray_type == 'line':
        counter = HitCounterLine(
            xray_bath = xray,
            gamma_pulse = gamma,
            n_samples_azimuthal = sampling['azimuthal samples']
        )
    elif xray_type == 'twave':
        counter = HitCounterTwave(
            xray_bath = xray,
            gamma_pulse = gamma,
            n_samples_azimuthal = sampling['azimuthal samples']
        )
    else:
        counter = HitCounter(
            xray_bath = xray,
            gamma_pulse = gamma,
            n_samples_azimuthal = sampling['azimuthal samples']
        )

    counter.plot_hit_count(
        min_delay = -10,
        max_delay = 500,
        samples = sampling['delay samples'],
        show_exp_value = True,
        save_data = True,
        save_params = True,
        plot_wait = 0
    )


def run_data_collection(
        variables: list,
        variable_name: str,
        variable_parameter_name: str,
        units: str,
        old_value: float,
        xray_type: float,
        repeat: int = 3,
        additional_label: str = None,
        sim_params: dict = None,
        sample_params: dict = None
    ):
    """Automatic data collection script
    Loops simulation to observe changes to a defined variable

    Args:
        variables (list[float]): variable values
        variable_name (str): name of the variable being varied
        variable_parameter_name (str): specific parameter name of the variable
        units (str): units of the variable
        old_value (float): value of the variable in the 2018 experiment
        xray_type (float): type of xray source used
        repeat (int, optional): number of times to repeat the simulation. Defaults to 3.
        additional_label (str, optional): additional labels on the
            directory to store the data. Defaults to None.
        sim_params (dict, optional): simulation parameters (e.g.: fwhm, rotation).
            Defaults to accurate.
        sample_params (dict, optional): sampling parameters (e.g.: n_samples).
            Defaults to deep.
    
    Raises:
        KeyError: if variable_parameter_name isn't a valid parameter name
    """
    if dict is None:
        sim_params = accurate
    if sample_params is None:
        sampling = deep

    ### Check variable parameter name is valid
    if variable_parameter_name not in sim_params:
        raise KeyError(f"'{variable_parameter_name}' not found in parameter dictionary keys: {list(accurate.keys())}")

    variable_file_name = np.around(variables, 2)
    print('-'*20 + 'BEGINNING DATA COLLECTION' + '-'*20)

    datadir = f'{variable_name}_optimisation_{xray_type}'
    if additional_label is not None:
        datadir = f'{variable_name}_optimisation_{xray_type}_{additional_label}'
    os.makedirs(datadir, exist_ok=True)

    for i, var in enumerate(tqdm(variables, desc = 'Data collection progress')):
        # directory name
        dir_name = f'{datadir}/sim_datafiles_{variable_name}_{variable_file_name[i]}_{units}'
        os.makedirs(dir_name, exist_ok=True)
        #repeat simulation
        for i in tqdm(range(1, 1 + repeat), desc = 'Repeating simulations', leave = False):
            var_dict = {variable_parameter_name: var}
            run_hit_counter_var(
                var = var_dict,
                params = sim_params,
                sampling = sample_params,
                xray_type = xray_type
            )
            os.rename('Npos_plot_data.pickle', f'{dir_name}/Npos_plot_data{i}.pickle')
        os.rename('Simulation_parameters.csv', f'{dir_name}/Simulation_parameters.csv')

    print('-'*20 + 'DATA COLLECTION COMPLETE!' + '-'*20)

    # WRITING DATA TO CSV #####################################################################
    write_data_csv(
        variable_name = f'{variable_name} ({units})',
        variable_list = variables,
        datadir = datadir,
        csvname = f'{datadir}/optimise_{variable_name}'
    )

    plot_optimised_data(
        filename = f'{datadir}/optimise_{variable_name}.csv',
        variable_name = variable_name,
        xlabel = f'{variable_name} ({units})',
        old_value = old_value,
        save_fig = True,
        fig_location = f'{datadir}'
    )
