# -*- coding: utf-8 -*-
"""
Timepix3 Simulation Script - Image Generation and Raw Matrix (.npz) Export
"""
import os
import subprocess
import matplotlib.pyplot as plt
import numpy as np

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
    1000020040: "alpha",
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


def create_g4bl_file(energy, theta, particle, Events):
    particle_name = G4_PARTICLE_MAP.get(int(particle), f"particle_{particle}")

    angle_rad = np.radians(theta)
    tangent = np.tan(angle_rad)

    content = f"""* TimePix Simulation - Theta={theta}
physics QGSP_BERT_EMZ

# Beam 
beam gaussian particle={particle_name} nEvents={Events} beamZ=0.0 \\
    sigmaX=0.4 sigmaY=0.4 meanMomentum={energy} sigmaP=0

virtualdetector EPAC_detector_plane width=255*0.055 height=255*0.055 length=0.001 material=G4_Si coordinates=local
detector TimePixDetector width=255*0.055 height=255*0.055 length=0.001 material=G4_Si

"""

    for i in range(N_PLANS):
        dz = i * (0.3 / N_PLANS)
        x_pos = dz * tangent
        z_pos = Z0 + dz
        content += f"place EPAC_detector_plane x={x_pos:.6f} y=0 z={z_pos:.6f} rotation=Y{theta} format=ascii\n"

    content += f'\nlabel text="Track Theta={theta}" 1200,0,-500\n'

    filename = "Modelization_TimePix_Auto.g4bl"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return filename


def run_simulation(filename):
    cmd = [G4BL_EXE_PATH, filename]
    try:
        subprocess.run(
            cmd, check=True, capture_output=True, text=True, encoding="utf-8"
        )
        print("Simulation completed successfully.")
        return True
    except subprocess.CalledProcessError as e:
        print(
            f"Simulation Error: G4Beamline failed (Exit Code {e.returncode})."
        )
        print(f"Error Output:\n{e.stderr}")
        return False
    except Exception as e:
        print(f"Execution Error: An unexpected error occurred: {e}")
        return False


def process_simulation_events(
    energy, theta, particle, Events, save_plots=True, save_matrices=True
):
    """Executes the simulation, generates visual PNG plots, and exports raw 2D matrices (.npz)."""
    img_folder = "plots_zoom"
    matrix_folder = "dataset_matrices"
    pitch = 0.055
    half = 7.04

    # Run simulation
    run_simulation(create_g4bl_file(energy, theta, particle, Events))
    filename = "EPAC_detector_plane.txt"

    particle_name = G4_PARTICLE_MAP.get(int(particle), f"particle_{particle}")

    if save_plots and not os.path.exists(img_folder):
        os.makedirs(img_folder)

    if save_matrices and not os.path.exists(matrix_folder):
        os.makedirs(matrix_folder)

    events_data = {}

    if not os.path.exists(filename):
        print(f"Error: File '{filename}' not found!")
        return {}

    with open(filename, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            a = line.split()

            # Record all energy depositions in silicon (including secondary particles)
            event_id = int(float(a[8]))

            if event_id not in events_data:
                events_data[event_id] = {"rows": [], "cols": [], "vals": []}

            x, y = float(a[0]), float(a[1])
            px, py, pz = float(a[3]), float(a[4]), float(a[5])

            p_tot = np.sqrt(px**2 + py**2 + pz**2)

            c = int(np.floor((x + half) / pitch))
            r = int(np.floor((y + half) / pitch))

            if 0 <= c < 256 and 0 <= r < 256:
                events_data[event_id]["cols"].append(c)
                events_data[event_id]["rows"].append(r)
                events_data[event_id]["vals"].append(p_tot)

    generated_matrices = {}

    for event_id, data in events_data.items():
        if len(data["vals"]) == 0:
            continue

        matrix_2d = np.zeros((256, 256), dtype=np.float32)

        for r, c, val in zip(data["rows"], data["cols"], data["vals"]):
            matrix_2d[r, c] += abs(val)

        if np.max(matrix_2d) == 0:
            continue

        generated_matrices[event_id] = matrix_2d

        # Save binary file for CNN model
        if save_matrices:
            npz_filename = os.path.join(
                matrix_folder,
                f"event_{event_id}_P{particle}_E{energy}_T{theta}.npz",
            )
            np.savez_compressed(
                npz_filename,
                matrix=matrix_2d,
                particle_pdg=particle,
                energy=energy,
                theta=theta,
                event_id=event_id,
            )

        # Generate visual plot PNG
        if save_plots and len(data["cols"]) > 0:
            img = np.full((256, 256), np.nan)
            mask = matrix_2d > 0
            img[mask] = matrix_2d[mask]

            plt.figure(figsize=(8, 6))
            cmap = plt.cm.inferno.copy()
            cmap.set_bad(color="white")

            plt.imshow(img, origin="lower", cmap=cmap)
            plt.colorbar(label="Energy Deposited / Signal")
            plt.xlabel("Horizontal pixel")
            plt.ylabel("Vertical pixel")

            plt.title(
                f"Event {event_id} | Particle = {particle_name} | E={energy} MeV | Theta={theta}°"
            )

            margin = 10
            min_c, max_c = min(data["cols"]), max(data["cols"])
            min_r, max_r = min(data["rows"]), max(data["rows"])

            plt.xlim(max(0, min_c - margin), min(255, max_c + margin))
            plt.ylim(max(0, min_r - margin), min(255, max_r + margin))
            plot_filename = os.path.join(
                img_folder,
                f"event_{event_id}_P{particle}_E{energy}_T{theta}.png",
            )
            plt.savefig(plot_filename)
            plt.close()

    print(
        f"Processed: {len(generated_matrices)} VALID events. Matrices saved into '{matrix_folder}'."
    )
    return generated_matrices


if __name__ == "__main__":
    Energies = np.linspace(1, 250, 10)
    Thetas = np.linspace(1, 89, 10)
    for energy in Energies:
        for theta in Thetas:
            print(f"Theta: {theta}")
            print(f"Energy: {energy}")
            process_simulation_events(energy, theta, -11, 5)
            process_simulation_events(energy, theta, 11, 5)
            process_simulation_events(energy, theta, 22, 5)