# Timepix3 Detector Simulation: Pair Production Analysis & Machine Learning

This repository contains the complete work carried out during my research internship at Imperial College London. The project focuses on two main tasks involving the **Timepix3** silicon pixel detector simulations via **G4Beamline / Geant4**.

---

##  Project Overview

1. **Pair Production Counting:** Analysis of secondary $e^+e^-$ pair creation events resulting from high-energy photon interactions in silicon layers.
2. **Machine Learning Reconstruction:** A Convolutional Neural Network (CNN) built in PyTorch to classify particle types ($e^\pm$ vs $\gamma$) and estimate kinetic energy ($E$) and incident angle ($\theta$).

---

##  Repository Structure

* `particle_counting/` : Scripts and analysis tools for quantifying generated pair events.
* `machine_learning/` : PyTorch pipeline for track cropping, CNN training, feature map visualization, and inference.

---

## Installation and instructions for use
**Requirements: python3, pip3, PyTorch**
```bash
git clone https://github.com/elhaikd/MakingMatterFromLight.git
```
