# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 15:18:41 2026

@author: sophi
"""
import matplotlib.pyplot as plt
import numpy as np

"""

results=[4.8379293662312534e-06, 6.657386673122314e-06,5.2230784370127026e-06,5.510943158557706e-06]
n_samples=[10,20,40,50]



Uncertainties=[]
for i in range(len(results)):
    Y=results[i]
    N_xray=400*n_samples[i]
    N_gamma_sim=4000*13
    N=(Y*50*N_gamma_sim*N_xray*((1e8)**2)*((100)**2))/(1e16*1e7)
    Uncertainties.append((1/(np.sqrt(N)))*results[i])

plt.figure(figsize=(8, 5))
plt.errorbar(
    n_samples, 
    results, 
    yerr=Uncertainties,           # Ta liste d'incertitudes
    fmt='o',                 # 'o' affiche des points ronds (pas de ligne continue)
    color='royalblue',       # Couleur des points
    ecolor='crimson',        # Couleur des barres d'incertitude
    elinewidth=1.5,          # Épaisseur des barres
    capsize=4,               # Taille des petits traits horizontaux aux extrémités
    label='Simulation with Poisson error'
)
plt.ylabel("positrons/pC")
plt.xlabel("N_samples (Number of Xray = 400 * N_samples)")
plt.title("Evolution of the results due to the number of Xrays")
plt.show()

coefficient = np.linspace(100, 1000,5)
results=[np.float64(4.233188195452347e-06), np.float64(6.297896216395715e-07), np.float64(1.5993154929690097e-07), np.float64(5.03426572968913e-08), np.float64(7.25689404934688e-08)]
uncertainties_rel=[np.float64(0.1889822365046136), np.float64(0.15075567228888181), np.float64(0.17677669529663687), np.float64(0.22360679774997896), np.float64(0.14433756729740646)]
uncertainties_abs=[]
for i in range(len(results)):
    uncertainties_abs.append(results[i]*uncertainties_rel[i])
    
plt.figure(figsize=(8, 5))
plt.errorbar(
    coefficient, 
    results, 
    yerr=uncertainties_abs,           # Ta liste d'incertitudes
    fmt='o',                 # 'o' affiche des points ronds (pas de ligne continue)
    color='royalblue',       # Couleur des points
    ecolor='crimson',        # Couleur des barres d'incertitude
    elinewidth=1.5,          # Épaisseur des barres
    capsize=4,               # Taille des petits traits horizontaux aux extrémités
    label='Simulation with Poisson error'
)
plt.ylabel("positrons/pC")
plt.xlabel("Coefficient of the cross-section")
plt.title("Evolution of the results due to the choice of the cross section coefficient")
plt.show()

results=[np.float64(6.047411707789066e-06), np.float64(4.749005223860146e-06), np.float64(4.6069645979384756e-06), np.float64(4.775720475472218e-06), np.float64(4.690856313497824e-06)] 
uncertainties_rel=[np.float64(0.15811388300841897), np.float64(0.006929090210592839), np.float64(0.0035872030232707284), np.float64(0.002364442834802368), np.float64(0.0017952655925669563)]
uncertainties_abs=[]
for i in range(len(results)):
    uncertainties_abs.append(results[i]*uncertainties_rel[i])
coefficient = np.linspace(1e8, 1e10,5)
    
plt.figure(figsize=(8, 5))
plt.errorbar(
    coefficient, 
    results, 
    yerr=uncertainties_abs,           # Ta liste d'incertitudes
    fmt='o',                 # 'o' affiche des points ronds (pas de ligne continue)
    color='royalblue',       # Couleur des points
    ecolor='crimson',        # Couleur des barres d'incertitude
    elinewidth=1.5,          # Épaisseur des barres
    capsize=4,               # Taille des petits traits horizontaux aux extrémités
    label='Simulation with Poisson error'
)
plt.ylabel("positrons/pC")
plt.xlabel("Coefficient of the first cross-section")
plt.title("Evolution of the results due to the choice of the cross section coefficient")
plt.show()


Gamma_number=np.linspace(1000,10000,10)
results=[6.052169702838468e-07, 2.7234763662773104e-06, 3.6313018217030806e-06, 5.749561217696544e-06, 6.052169702838468e-06, 8.170429098831931e-06, 9.380863039399625e-06, 9.380863039399625e-06, 1.2104339405676935e-05, 1.3314773346244629e-05] 
uncertainties_rel=[np.float64(0.35355339059327373), np.float64(0.16666666666666666), np.float64(0.14433756729740646), np.float64(0.11470786693528087), np.float64(0.11180339887498948), np.float64(0.09622504486493763), np.float64(0.08980265101338746), np.float64(0.08980265101338746), np.float64(0.07905694150420949), np.float64(0.07537783614444091)]
uncertainties_abs4=[]
for i in range(len(results)):
    uncertainties_abs4.append(results[i]*uncertainties_rel[i])
    
plt.figure(figsize=(8, 5))
plt.errorbar(
    Gamma_number, 
    results, 
    yerr=uncertainties_abs,           # Ta liste d'incertitudes
    fmt='o',                 # 'o' affiche des points ronds (pas de ligne continue)
    color='royalblue',       # Couleur des points
    ecolor='crimson',        # Couleur des barres d'incertitude
    elinewidth=1.5,          # Épaisseur des barres
    capsize=4,               # Taille des petits traits horizontaux aux extrémités
    label='Simulation with Poisson error'
)
plt.ylabel("positrons/pC")
plt.xlabel("Number of Gamma rays (13*N_gamma)")
plt.title("Evolution of the results due to the number of gamma rays")

plt.show()
"""
results1=[4.8379293662312534e-06, 6.657386673122314e-06,5.2230784370127026e-06,5.510943158557706e-06]

results2=[np.float64(4.233188195452347e-06), np.float64(6.297896216395715e-07), np.float64(1.5993154929690097e-07), np.float64(5.03426572968913e-08), np.float64(7.25689404934688e-08)]

results3=[np.float64(6.047411707789066e-06), np.float64(4.749005223860146e-06), np.float64(4.6069645979384756e-06), np.float64(4.775720475472218e-06), np.float64(4.690856313497824e-06)] 

results4=[6.052169702838468e-07, 2.7234763662773104e-06, 3.6313018217030806e-06, 5.749561217696544e-06, 6.052169702838468e-06, 8.170429098831931e-06, 9.380863039399625e-06, 9.380863039399625e-06, 1.2104339405676935e-05, 1.3314773346244629e-05] 

n_samples=[10,20,40,50]
Uncertainties1=[]
for i in range(len(results1)):
    Y=results1[i]
    N_xray=400*n_samples[i]
    N_gamma_sim=4000*13
    N=(Y*50*N_gamma_sim*N_xray*((1e8)**2)*((100)**2))/(1e16*1e7)
    Uncertainties1.append((1/(np.sqrt(N)))*results1[i])


uncertainties_rel=[np.float64(0.1889822365046136), np.float64(0.15075567228888181), np.float64(0.17677669529663687), np.float64(0.22360679774997896), np.float64(0.14433756729740646)]
uncertainties_abs2=[]
for i in range(len(results2)):
    uncertainties_abs2.append(results2[i]*uncertainties_rel[i])
    

uncertainties_rel=[np.float64(0.15811388300841897), np.float64(0.006929090210592839), np.float64(0.0035872030232707284), np.float64(0.002364442834802368), np.float64(0.0017952655925669563)]
uncertainties_abs3=[]
for i in range(len(results3)):
    uncertainties_abs3.append(results3[i]*uncertainties_rel[i])
    
uncertainties_rel=[np.float64(0.35355339059327373), np.float64(0.16666666666666666), np.float64(0.14433756729740646), np.float64(0.11470786693528087), np.float64(0.11180339887498948), np.float64(0.09622504486493763), np.float64(0.08980265101338746), np.float64(0.08980265101338746), np.float64(0.07905694150420949), np.float64(0.07537783614444091)]
uncertainties_abs4=[]
for i in range(len(results4)):
    uncertainties_abs4.append(results4[i]*uncertainties_rel[i])

Unc=Uncertainties1+ uncertainties_abs2+  uncertainties_abs3 +   uncertainties_abs4
res=results1+results2+results3+results4

print(np.mean(res),np.mean(Unc))

#numberofhits(1.5e9,10,1e9,1e14,25,385)
actual_number=[0.004159097643516908, 0.004234006122580249, 0.003984683871369424, 0.0038840605412843376, 0.004267547232608612]
uncertainties=[np.float64(0.008197822947299411), np.float64(0.008124980957098198), np.float64(0.0083753151271601), np.float64(0.008483109975988126), np.float64(0.008092988520379088)]
hits=[14880, 15148, 14256, 13896, 15268]
hits_before_verify=[14880, 15148, 14256, 13896, 15268]

#(numberofhits(1.5e9,10,7e7)) time=np.linspace(1,100,10)
(np.float64(2.951367638272346e-08), 178574)

#(numberofhits(1.5e9,10,7e7)) time=np.linspace(1,100,10)
(np.float64(7.568186941070692e-08), 457917, np.float64(1.1184033713858981e-10))

#(numberofhits(1.5e9,10,7e7)) time=np.linspace(1,100,9)
(np.float64(1.2124681158023989e-08), 73361, np.float64(4.4764908948363165e-11))

#(numberofhits(1.5e9,10,7e7)) time=np.linspace(1,100,9)
#Correction with the density in cm^-3
(np.float64(1.1776613676408437e-05), 71255, np.float64(4.411768914927608e-08))
#Results : np.float64(1.3189807317577452e-06) +- np.float64(4.941181184718921e-09) by multiplying by 1.12 and dividing by 10 (10 shots)
(np.float64(1.3629436710311245e-06), np.float64(6.14515584334034e-07), 73630)
#With 4 shots : 
(np.float64(1.3601670643401742e-06), np.float64(6.13294517579913e-07), 29392)