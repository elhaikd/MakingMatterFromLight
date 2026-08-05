# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 11:25:21 2026

@author: sophi
"""

import numpy as np
import time
import os
import subprocess
from theory.energy_spectra import gamma_spectra
from theory.energy_spectra import xray_spectra
from theory.energy_spectra.gamma_spectra import GammaSpectra
from theory.energy_spectra.xray_spectra import XraySpectra
from core.xray3D import Xray3D      #pylint: disable=import-error
from core.xray_lambertian3D import XrayLambertian3D
from core.XrayCube import XrayUniformCube3D
from theory import values     #pylint: disable=import-error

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

N_PLANS = 500 
PIXEL_WIDTH = 0.055 
Z0 = 2000              

def cs_bw(Ex, Eg, angle):
    """
    Calculates the Breit-Wheeler cross-section from photon energies 
    and their collision angle.
    """
    m_e = 0.51099895     # Electron mass in MeV/c^2
    r_e = 2.81794032e-13 # Classical electron radius in cm
    
    cos_phi = np.cos(angle)
    s = 2.0 * Eg * Ex * (1.0 - cos_phi)
    threshold = 4.0 * (m_e ** 2)
    
    s = np.atleast_1d(s)
    c_bw_list = []
    
    for s_val in s:
        if s_val > threshold:
            beta = np.sqrt(1.0 - (threshold / s_val))
            if beta >= 0.999999:
                beta = 0.999999
            
            cs = (np.pi * (r_e ** 2) * (1.0 - beta ** 2) / 2.0) * (
                (3.0 - beta ** 4) * np.log((1.0 + beta) / (1.0 - beta)) 
                - 2.0 * beta * (2.0 - beta ** 2)
            )
            cs *= 1e24  # Convert to barns
            c_bw_list.append(cs)
        else:
            c_bw_list.append(0.0)
            
    return np.array(c_bw_list)

def mean_cs_bw(angles_or_pairs):
    data_input = np.array(angles_or_pairs)
    if data_input.ndim > 1:
        angles = data_input[:, 3]
    else:
        angles = data_input

    n_hits = len(angles)
    if n_hits == 0:
        return 0.0

    xray_data = XraySpectra('theory/energy_spectra/data/XrayBath/XraySpectra/', resolution=0.5)
    gamma_data = GammaSpectra('theory/energy_spectra/data/GammaSpectra/Fig4b_GammaSpecLineouts.mat')

    xray_energy_sample = xray_data.sample_pdf(min_energy=values.xray_spectra_min, max_energy=values.xray_spectra_max, n=n_hits)
    gamma_energy_sample = gamma_data.sample_pdf(n_samples=n_hits)

    sigma_list = []
    for i, angle in enumerate(angles):
        Ex_MeV = xray_energy_sample[i] / 1e6
        Eg_MeV = gamma_energy_sample[i]
        cs = cs_bw(Ex_MeV, Eg_MeV, angle)
        sigma_list.append(cs[0])

    sections_np = np.array(sigma_list)
    sigma_nonzero = sections_np[sections_np > 0]
    
    if len(sigma_nonzero) == 0:
        return 0.0
        
    return float(np.mean(sigma_nonzero))

def get_random_angles(n_samples: int, rotation_deg: float = 0.0) -> np.ndarray:
    rotation_rad = np.radians(rotation_deg)
    min_angle = 0.0 + rotation_rad
    max_angle = np.pi + rotation_rad
    return np.random.uniform(low=min_angle, high=max_angle, size=n_samples)

def create_g4bl_file(gamma_energy_sample, particle, xray, cs_bw, factor):
    particle_name = G4_PARTICLE_MAP.get(int(particle))                  
    side = np.sqrt(cs_bw * 1e-22) * factor
    
    # MODIFICATION BENCHMARK : Faisceau à énergie unique élevée (1000 MeV) et focalisé
    content = f"""* Simulation Benchmark
physics QGSP_BERT_EMZ
beam gaussian particle=gamma nEvents=2500 beamZ=0.0 \
sigmaX=-0.099 sigmaY=-0.099 meanMomentum=400.5 sigmaP=0\n
"""   
    content += f"""virtualdetector EPAC_detector_plane width={side} height={side} length=0.00001 material=G4_Si coordinates=local\n"""

    coords = xray.get_xray_coords()
    for i, xcoord in enumerate(coords):
        content += f"place EPAC_detector_plane x={xcoord[0]:.6f} y={xcoord[1]:.6f} z={xcoord[2]:.6f} format=ascii\n"

    filename = "Modelization_TimePix_Auto.g4bl"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return filename, coords

def run_simulation(filename):
    cmd = [G4BL_EXE_PATH, filename]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, encoding='utf-8')
        print("Simulation completed successfully.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Simulation Error: G4Beamline failed (Exit Code {e.returncode}).")
        return False
    except Exception as e:
        print(f"Execution Error: An unexpected error occurred: {e}")
        return False

def read_data(filename):
    particle = 22
    x, y, z, px, py, pz = [], [], [], [], [], []
    if not os.path.exists(filename):
        return x, y, z, px, py, pz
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
    return x, y, z, px, py, pz

def numberofhits(factor, coeff, N_gamma_real, N_xray_real,L,N_detectors):
    filename = "EPAC_detector_plane.txt"
    side_list = []
    Ex_list, Eg_list, angle_list = [], [], []
    
    # MODIFICATION BENCHMARK : Réduction taille cube (10 mm) pour maximiser les chances de chocs
    xray = XrayUniformCube3D(2e-1, N_detectors)
    
    mean_cs = mean_cs_bw(get_random_angles(5000))
    xray_data = XraySpectra('theory/energy_spectra/data/XrayBath/XraySpectra/', resolution=0.5)
    gamma_data = GammaSpectra('theory/energy_spectra/data/GammaSpectra/Fig4b_GammaSpecLineouts.mat')
    gamma_energy_sample = gamma_data.sample_pdf(4000)

    result = create_g4bl_file(gamma_energy_sample, "22", xray, mean_cs, factor)
    run_simulation(result[0])
    coords = result[1]
    
    gamma_x, gamma_y, gamma_z, gamma_px, gamma_py, gamma_pz = read_data(filename)
    total_pairs_produced = 0
    comparaison = len(gamma_x)
    
    result = verify_bw(gamma_x, gamma_y, gamma_z, gamma_px, gamma_py, gamma_pz, coords, xray, xray_data, coeff)
    total_pairs_produced += result[0]
    side_list += result[1]
    Ex_list += result[2]
    Eg_list += result[3]
    angle_list += result[4]
    Charge_pC = 50.0        
    N_gamma_sim = 13 * 4000     
    N_xray_sim = len(coords)       
    
    ratio_gamma = N_gamma_real / N_gamma_sim
    ratio_xray = N_xray_real / N_xray_sim
    ratio_flux = ratio_gamma * ratio_xray
    ratio_geometry = 1 / ((factor**2) * (coeff**2))
    uncertainty=1/np.sqrt(total_pairs_produced)
    total_pairs_real = total_pairs_produced * ratio_geometry
    print(f"--- DEBUG BENCHMARK ---")
    print(f"Nombre brut de chocs trouvés : {total_pairs_produced}")
    print(f"-----------------------")
    L=L*1e-1
    Ngamma=5000
    uncertainty*=ratio_geometry
    nx=N_detectors/(L**3)
    formule=Ngamma*mean_cs*1e-24*nx*L
    return total_pairs_produced,total_pairs_real,formule,uncertainty

def verify_bw(gamma_x, gamma_y, gamma_z, gamma_px, gamma_py, gamma_pz, coords, xray, xray_data, coeff):
    total_pairs_produced = 0
    side_list = []
    Ex_list, Eg_list, angle_list = [], [], []
    
    for h in range(len(gamma_x)):
        Eg = np.sqrt(gamma_px[h]**2 + gamma_py[h]**2 + gamma_pz[h]**2)
        
        x_hit = gamma_x[h]
        y_hit = gamma_y[h]
        z_hit = gamma_z[h]
        
        distances = np.sqrt((coords[:, 0] - x_hit)**2 + 
                            (coords[:, 1] - y_hit)**2 + 
                            (coords[:, 2] - z_hit)**2)
        
        index_detecteur = np.argmin(distances)
        x_xray, y_xray, z_xray, theta = xray.get_xray_coords()[index_detecteur] 
        
        r = np.sqrt(x_xray**2 + y_xray**2 + z_xray**2)
        angle_phi = np.arccos(z_xray / r) if r > 0 else 0.0
        
        Ex = 1309.7714794945582
        
        cs = cs_bw(Ex, Eg, angle_phi)
        side = np.sqrt(cs[0]) * coeff
        
        dx = x_hit - x_xray
        dy = y_hit - y_xray
        
        if (-side/2) < dx < (side/2):
            if (-side/2) < dy < (side/2):
                total_pairs_produced += 1
                side_list.append(side)
                Ex_list.append(Ex)
                Eg_list.append(Eg)
                angle_list.append(angle_phi)
                
    return total_pairs_produced, side_list, Ex_list, Eg_list, angle_list


hits=[]
formula=[]
uncertainties=[]
for i in range(5):
    result=numberofhits(1.5e9, 10, 1e9, 1e14,2,5000)
    hits.append(result[0]*1e-18)
    formula.append(result[2])
    uncertainties.append(result[0]*1e-18*(1/np.sqrt(result[0])))

