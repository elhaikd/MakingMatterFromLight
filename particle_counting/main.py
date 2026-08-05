"""
main.py

Main module, write all your scripts in here
"""
"""
Defines the class simulation, which simulates the interaction
between the Xray bath and Gamma pulse using a Monte Carlo method.
Performs basic simulation tasks such as predicting hits,
detecting hits, and plotting.
Designed as a subclass to more in-depth simulation tasks
such as visualisation and estimating positron pairs produced
"""

import numpy as np
import time
from core.xray import Xray      #pylint: disable=import-error
from core.gamma import Gamma    #pylint: disable=import-error
from theory.energy_spectra import gamma_spectra
from theory.energy_spectra import xray_spectra
from theory.energy_spectra.gamma_spectra import GammaSpectra
from theory.energy_spectra.xray_spectra import XraySpectra
from core.xray3D import Xray3D      #pylint: disable=import-error
from core.xray_lambertian3D import XrayLambertian3D



import os
import subprocess

N_PLANS = 500 #Our choice of N_plans (works for a great many cases)
PIXEL_WIDTH = 0.055 #Timepix3 
Z0 = 2000              
n=0.4
c=3e8 #m/s


G4_PARTICLE_MAP = {
        11: "e-",
        -11: "e+",
        13: "mu-",
        -13: "mu+",
        15: "tau-",
        -15: "tau+",
        12: "nu_e",
        -12: "anti_nu_e",
        14: "nu_mu",
        -14: "anti_nu_mu",
        22: "gamma",
        23: "Z0",
        24: "W+",
        -24: "W-",
        211: "pi+",
        -211: "pi-",
        111: "pi0",
        321: "kaon+",
        -321: "kaon-",
        311: "kaon0",
        2212: "proton",
        -2212: "anti_proton",
        2112: "neutron",
        -2112: "anti_neutron",
        1000010020: "deuteron",
        1000010030: "triton",
        1000020030: "He3",
        1000020040: "alpha"
    }

BASE_G4BL_DIR = r"C:\Program Files\Muons, Inc\G4beamline"
EXECUTABLE_NAME = "g4bl.exe"

POTENTIAL_PATH_BIN = os.path.join(BASE_G4BL_DIR, "bin", EXECUTABLE_NAME)
POTENTIAL_PATH_ROOT = os.path.join(BASE_G4BL_DIR, EXECUTABLE_NAME)

G4BL_EXE_PATH = None

for path in (POTENTIAL_PATH_BIN, POTENTIAL_PATH_ROOT):
    if os.path.isfile(path):
        G4BL_EXE_PATH = path
        break


from theory import values     #pylint: disable=import-error

def get_min_xray(xray):
    x,y,z=[],[],[]
    for pos in xray:
        x.append(pos[0])
        y.append(pos[1])
        z.append(pos[2])
    return (min(x),min(y),min(z))

def get_max_xray(xray):
    x,y,z=[],[],[]
    for pos in xray:
        x.append(pos[0])
        y.append(pos[1])
        z.append(pos[2])
    return (max(x),max(y),max(z))


def c_bw(root_s: list) -> list:
    """Breit Wheeler total cross section

    Args:
        root_s (np.ndarray[float]): centre of mass energy
    
    Returns:
        np.ndarray[float]: Breit wheeler total cross section
    """
    # unit conversion #################################
    root_s = root_s * values.e * 1e6 #Convert out of MeV
    s_list = root_s**2

    # check if root_s is singular/float #############
    if isinstance(s_list, float):
        s_list = [s_list]

    c_bw_list = []

    for s in s_list:
        if  1 - 4 * values.m ** 2 * values.c ** 4 / s >= 0:
            beta =  np.sqrt( 1 - 4 * values.m ** 2 * values.c ** 4 / s )

            cs = np.pi * values.re ** 2 * ( 1 - beta * beta ) / 2 * (
                ( 3 - beta ** 4 ) * np.log( ( 1 + beta ) / ( 1 - beta ) )
                - 2 * beta * ( 2 - beta * beta )
            )

            cs *= 1e28 #conversion to barns
            c_bw_list.append(cs)
        
        else:
            cs = 0.0 #reaction doesn't happen
            c_bw_list.append(cs)

    return np.array(c_bw_list)


def cs_bw(Ex, Eg, angle):
    """
    Calculates the Breit-Wheeler cross-section from photon energies 
    and their collision angle.

    Args:
        Ex (float or np.ndarray): Energy of the X-ray photon (in MeV).
        Eg (float or np.ndarray): Energy of the Gamma-ray photon (in MeV).
        angle (float or np.ndarray): Collision angle between the two photons (in radians).
    
    Returns:
        np.ndarray: Breit-Wheeler cross-section values (in barns).
    """
    # --- PHYSICAL CONSTANTS ---
    m_e = 0.51099895     # Electron mass in MeV/c^2
    r_e = 2.81794032e-13 # Classical electron radius in cm
    
    # 1. Calculate the cosine of the collision angle
    cos_phi = np.cos(angle)
    
    # 2. Calculate square of the center-of-mass energy (s)
    # Relativistic formula: s = 2 * Eg * Ex * (1 - cos(phi))
    s = 2.0 * Eg * Ex * (1.0 - cos_phi)
    
    # Kinematic threshold for pair production: s >= 4 * m_e^2
    threshold = 4.0 * (m_e ** 2)
    
    # 3. Handle array formats gracefully (convert float to NumPy array if needed)
    s = np.atleast_1d(s)
    c_bw_list = []
    
    # 4. Compute the cross-section for each interaction pair
    for s_val in s:
        if s_val > threshold:
            # Calculate the relativistic velocity (beta) of the created leptons
            beta = np.sqrt(1.0 - (threshold / s_val))
            
            # Numerical safety flag to prevent log(infinity) if beta hits exactly 1.0
            if beta >= 0.999999:
                beta = 0.999999
            
            # Theoretical Breit-Wheeler cross-section formula (in cm^2)
            cs = (np.pi * (r_e ** 2) * (1.0 - beta ** 2) / 2.0) * (
                (3.0 - beta ** 4) * np.log((1.0 + beta) / (1.0 - beta)) 
                - 2.0 * beta * (2.0 - beta ** 2)
            )
            
            # Convert cm^2 to barns (1 barn = 1e-24 cm^2)
            cs *= 1e24  
            c_bw_list.append(cs)
        else:
            # Below the energy threshold: the reaction is physically impossible
            c_bw_list.append(0.0)
            
    return np.array(c_bw_list)



def mean_cs_bw(angles_or_pairs):
    """
    Computes the average Breit-Wheeler cross-section by dynamically loading
    and sampling the Xray and Gamma spectra repositories, matching the data 
    handling logic inside est_npairs.

    Parameters
    ----------
    angles_or_pairs : list or np.ndarray
        If passing a list of angles directly (like the old code): [angle1, angle2, ...]
        If passing paired data: can slice to get angles dynamically.

    Returns
    -------
    float
        The arithmetic mean of all non-zero cross-sections (in barns).
    """
    # 1. Convert to numpy array to handle formatting easily
    data_input = np.array(angles_or_pairs)
    
    # Extract just the angles depending on how your 3D cloud passes it
    if data_input.ndim > 1:
        # If it's an array of [x, y, z, angle], grab the angle column (index 3)
        angles = data_input[:, 3]
    else:
        # Otherwise, treat it as a direct list of raw angles
        angles = data_input

    n_hits = len(angles)
    if n_hits == 0:
        return 0.0

    # 2. Extract and compile data paths exactly like est_npairs
    xray_data = XraySpectra(
        r'theory/energy_spectra/data/XrayBath/XraySpectra/',
        resolution=0.5
    )
    gamma_data = GammaSpectra(
        r'theory/energy_spectra/data/GammaSpectra/Fig4b_GammaSpecLineouts.mat'
    )

    # 3. Dynamic PDF generation matching the hit count
    xray_energy_sample = xray_data.sample_pdf(
        min_energy = values.xray_spectra_min,
        max_energy = values.xray_spectra_max,
        n = n_hits
    )
    gamma_energy_sample = gamma_data.sample_pdf(n_samples = n_hits)

    sigma_list = []
    
    # 4. Processing loop using the updated c_bw framework
    for i, angle in enumerate(angles):
        # Read the sampled energies for this specific hit pair index
        Ex_eV = xray_energy_sample[i]
        Eg_MeV = gamma_energy_sample[i]
        
        # Convert X-ray energy from eV to MeV
        Ex_MeV = Ex_eV / 1e6
        
        # Calculate the cross-section via our clean calculation script
        cs = cs_bw(Ex_MeV, Eg_MeV, angle)
        sigma_list.append(cs[0])

    # 5. Statistical filtration of sub-threshold interactions
    sections_np = np.array(sigma_list)
    sigma_nonzero = sections_np[sections_np > 0]
    
    if len(sigma_nonzero) == 0:
        return 0.0
        
    return float(np.mean(sigma_nonzero))


def get_random_angles(n_samples: int, rotation_deg: float = 0.0) -> np.ndarray:
    """
    Generates an array of realistic random collision angles (in radians)
    based on the experimental angular spread of the X-ray bath.

    Parameters
    ----------
    n_samples : int
        Number of random angles to generate (should match your hit count).
    rotation_deg : float, optional
        The rotation angle of the Kapton tape target in degrees. Defaults to 0.0.

    Returns
    -------
    np.ndarray
        Array of angles in radians.
    """
    # Convert target rotation from degrees to radians
    rotation_rad = np.radians(rotation_deg)
    
    # In your Xray class, angles spread across a 180-degree window (pi radians)
    min_angle = 0.0 + rotation_rad
    max_angle = np.pi + rotation_rad
    
    # Generate a uniform distribution of random angles within this physical window
    random_angles = np.random.uniform(low=min_angle, high=max_angle, size=n_samples)
    
    return random_angles



def create_g4bl_file(gamma_energy_sample,particle,xray,cs_bw,factor):
    """
    Creates a G4Beamline file with a cloud of detectors at the positions stored in xray of size cs_bw*factor and shots beams.
    """
    particle_name=G4_PARTICLE_MAP.get(int(particle))                  
    side=np.sqrt(cs_bw*1e-22)*factor
    if particle_name == "gamma":
        m0 = 0.0
    else:
        m0 = 0.510998 
    content = f"""* Simulation
physics QGSP_BERT_EMZ
"""
#Creation of beams with the different energies
    for i in range(len(gamma_energy_sample)):
        E_cin = gamma_energy_sample[i]    
        P_photon = np.sqrt(E_cin**2 + 2 * E_cin * m0)
        content += f"beam gaussian particle=gamma nEvents=13 beamZ=0.0 \
    sigmaX=0.099 sigmaY=0.099 meanMomentum={P_photon} sigmaP=0\n"
        
    
    content+=f"""virtualdetector EPAC_detector_plane width={side} height={side} length=0.00001 material=G4_Si coordinates=local\n"""

    coords = xray.get_xray_coords()
    for i, xcoord in enumerate(coords):
        x_xray = xcoord[0]
        y_xray = xcoord[1]
        z_xray = xcoord[2]
        content += f"place EPAC_detector_plane x={x_xray:.6f} y={y_xray:.6f} z={z_xray:.6f}  format=ascii\n"

    filename = "Modelization_TimePix_Auto.g4bl"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return filename,coords


def run_simulation(filename):
    """
    Run the G4Beamline simulation called filename on a PC, to use it on the HPC : replace 
    BASE_G4BL_DIR = r"g4beamline_latest.sif"
    EXECUTABLE_NAME = "g4bl.exe"
    
    SINGULARITY_IMAGE = "g4beamline_latest.sif"

    def run_simulation(filename):
        cmd = ["singularity", "exec", SINGULARITY_IMAGE, "g4bl", filename]
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8'
            )
            for line in process.stdout:
                print(line, end='', flush=True)  # affiche en temps réel
            process.wait()
            if process.returncode != 0:
                print(f"Simulation Error: Exit code {process.returncode}")
                return False
            print("Simulation completed successfully.")
            return True
        except Exception as e:
            print(f"Execution Error: {e}")
            return False
    """
    cmd = [G4BL_EXE_PATH, filename]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, encoding='utf-8')
        print("Simulation completed successfully.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Simulation Error: G4Beamline failed (Exit Code {e.returncode}).")
        print(f"Error Output:\n{e.stderr}")
        return False
    except Exception as e:
        print(f"Execution Error: An unexpected error occurred: {e}")
        return False
    

def read_data(filename):
    """
    Takes the detectors document and return all the important data
    """
    particle=22
    x,y,z,px,py,pz=[],[],[],[],[],[]
    with open(filename, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            a = line.split()            
            if a[7] != str(particle): 
                continue           
            track_id = int(float(a[9]))
            if track_id != 1: 
                continue 
            x.append(float(a[0]))
            y.append(float(a[1]))
            z.append(float(a[2]))
            px.append(float(a[3]))
            py.append(float(a[4]))
            pz.append(float(a[5]))
    return x,y,z,px,py,pz


def numberofhits(factor,coeff,N_gamma_real):
    """
    Simulates the experiment with detectors with a first size multiplied by factor using a Monte Carlo method, uses verify_bw with a size multiplied by coeff , then by applying different ratios the number of hits can be found.
    """
    filename = "EPAC_detector_plane.txt"
    side_list=[]
    Ex_list,Eg_list,angle_list=[],[],[]
    #Initialisation with a first shot
    xray=XrayLambertian3D(fwhm=1.0,rotation=0,n_samples=50)
    mean_cs=mean_cs_bw(get_random_angles(5000))
    xray_data = XraySpectra(r'theory/energy_spectra/data/XrayBath/XraySpectra/',resolution=0.5)
    gamma_data = GammaSpectra(r'theory/energy_spectra/data/GammaSpectra/Fig4b_GammaSpecLineouts.mat')
    gamma_energy_sample = gamma_data.sample_pdf(385) #385 will be multiplied by n_events in create_g4bl_file
    print('0')
    result=create_g4bl_file(gamma_energy_sample,"22",xray,mean_cs,factor)
    run_simulation(result[0])
    
    coords=result[1] #Contains the coordonates of the xray photons
    gamma_x,gamma_y,gamma_z,gamma_px,gamma_py,gamma_pz=read_data(filename) #Contain the informations of the hits
    
    total_pairs_produced = 0
    comparaison = len(gamma_x)
    result=verify_bw(gamma_x,gamma_y,gamma_z,gamma_px,gamma_py,gamma_pz,coords,xray, xray_data,coeff)#To verify that the hits are indeed in the BW cross-section
    total_pairs_produced+=result[0]
    #Used to see the issues
    side_list+=result[1]
    Ex_list+=result[2]
    Eg_list+=result[3]
    angle_list+=result[4]
    
    time=np.linspace(1,100,5)    
    for t in time:
        print(t)
        xray.move_xrays(t)
        result=create_g4bl_file(gamma_energy_sample,"22",xray,mean_cs,factor)
        run_simulation(result[0])
        coords=result[1]
        gamma_x,gamma_y,gamma_z,gamma_px,gamma_py,gamma_pz=read_data(filename)
        comparaison += len(gamma_x)
        result=verify_bw(gamma_x,gamma_y,gamma_z,gamma_px,gamma_py,gamma_pz,coords,xray, xray_data,coeff)
        total_pairs_produced+=result[0]
        side_list+=result[1]
        Ex_list+=result[2]
        Eg_list+=result[3]
        angle_list+=result[4]
        #To obtain a true result
    Charge_pC = 50.0        
    V_eff_cm3 = xray.get_effective_volume_analytical() * 1e-3
    n_X_real = 1.4e15 #in cm^-3
    N_xray_real = n_X_real * V_eff_cm3
    # Simulated results 
    N_gamma_sim = 13*385     # 385 beams * 13 events
    N_xray_sim = len(coords)       # Number of Xrays in the simulation
    
    # Ratios calculation
    ratio_gamma = N_gamma_real / N_gamma_sim
    ratio_xray = N_xray_real / N_xray_sim
    ratio_flux = ratio_gamma * ratio_xray
    ratio_geometry = 1 / ((factor**2) * (coeff**2))
    
    total_pairs_real = total_pairs_produced * ratio_flux * ratio_geometry
    actual_number = total_pairs_real / Charge_pC
    actual_number*=1.12 #Coefficient of the benchmark
    actual_number/=6 #10 shots
    rel_sq = (1 / total_pairs_produced) + (7 / Charge_pC)**2 + (3e7 / N_gamma_real)**2 + (0.5e12 / n_X_real)**2
    uncertainty = actual_number * np.sqrt(rel_sq)
    
    return actual_number,uncertainty,total_pairs_produced


    return actual_number,total_pairs_produced,uncertainty

def verify_bw(gamma_x,gamma_y,gamma_z,gamma_px,gamma_py,gamma_pz,coords,xray, xray_data,coeff):
    """
    Calculates the Breit-Wheeler cross-section and verifies if a hit is indeed in cross-section*coeff
    """
    total_pairs_produced = 0
    side_list=[]
    Ex_list,Eg_list,angle_list=[],[],[]
    for h in range(len(gamma_x)):
        # Energy of gamma photon
        Eg = np.sqrt(gamma_px[h]**2 + gamma_py[h]**2 + gamma_pz[h]**2)
        
        # Coordonnates of this gamma photon
        x_hit = gamma_x[h]
        y_hit = gamma_y[h]
        z_hit = gamma_z[h]
        distances = np.sqrt((coords[:, 0] - x_hit)**2 + 
                            (coords[:, 1] - y_hit)**2 + 
                            (coords[:, 2] - z_hit)**2)
        
        index_detecteur = np.argmin(distances)
        
        # Corresponding xray
        x_xray,y_xray,z_xray,theta=xray.get_xray_coords()[index_detecteur] 
        r = np.sqrt(x_xray**2 + y_xray**2 + z_xray**2)
        cos_phi=z_xray/r
        angle_phi = np.arccos(cos_phi)    
        Ex = xray_data.get_energy()[index_detecteur]       # Energy of this photon xray
        
        # Calculation of the BW cross-section
        
        cs = cs_bw(Ex, Eg, angle_phi)
        side=np.sqrt(cs)*coeff
        dx = x_hit - x_xray
        dy = y_hit - y_xray
        if (-side/2) < dx < (side/2):
            if (-side/2) < dy < (side/2):
                total_pairs_produced += 1
                side_list.append(side)
                Ex_list.append(Ex)
                Eg_list.append(Eg)
                angle_list.append(angle_phi)
    return total_pairs_produced,side_list,Ex_list,Eg_list,angle_list


start_time = time.time()
print((numberofhits(1.5e9,10,7e7)))
end_time = time.time()
execution_time = end_time - start_time
minutes = int(execution_time // 60)
secondes = int(execution_time % 60)
print(f"Execution time: {minutes} min {secondes} sec (Total: {execution_time:.2f} seconds)")
