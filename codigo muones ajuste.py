import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os


ruta_proyecto = r"C:\Users\Jessi Dani\OneDrive - Universidad de los andes\Semestre 2025-02\INTERMEDIO\FISICA DE MUONES\Datos"
os.chdir(ruta_proyecto)


tiempos_ns = []
with open("DatosMuones.data", "r") as archivo:
    for linea in archivo:
        if not linea.strip():
            continue
        tiempo_ns = float(linea.split()[0])
        if 80.0 <= tiempo_ns <= 22000.0: 
            tiempos_ns.append(tiempo_ns)  

tiempos_ns.sort()
N_total = len(tiempos_ns)
print(f"Decaimientos válidos: {N_total}")
print(f"Rango: {min(tiempos_ns)} - {max(tiempos_ns)} ns")

#Tomamos hasta el tiempo 22000 ns debido al cambio abrupto de la gráfica, habían pocos datos desde 22000 hasta 40000 ns para realizar un ajuste adecuado (47). Así que, lo truncamos ahí.


# Crear histogramas con diferentes números de bins
num_bins = 65  
bins = np.linspace(80, 22000, num_bins + 1)
bin_centers = (bins[:-1] + bins[1:]) / 2
bin_counts, _ = np.histogram(tiempos_ns, bins=bins)


mask = bin_counts > 0
x_data = bin_centers[mask]   
y_data = bin_counts[mask]
y_err = np.sqrt(y_data)       


def modelo_exponencial(t, A, tau, B):
    return A * np.exp(-t / tau) + B

p0 = [max(y_data), 2200.0 , min(y_data)] #A, tau, B
popt, pcov = curve_fit(modelo_exponencial, x_data, y_data, p0=p0, sigma=y_err)
A_fit, tau_fit, B_fit = popt
errors = np.sqrt(np.diag(pcov))

print("\n--- AJUSTE EN NANOSEGUNDOS ---")
print(f"τ = {tau_fit:.1f} ± {errors[1]:.1f} ns")
print(f"τ = {tau_fit/1000:.3f} ± {errors[1]/1000:.3f} µs")
print(f"A = {A_fit:.1f} ± {errors[0]:.1f}")
print(f"B = {B_fit:.1f} ± {errors[2]:.1f}")


# Crear figura con dos subgráficos
y_fit = modelo_exponencial(x_data, *popt)

# Calcular residuales normalizados
residuales_normalizados = (y_data - y_fit) / y_err


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [3, 1]})


# Graficar el ajuste con barras de error
ax1.errorbar(x_data, y_data, yerr=y_err, fmt='o', label="Datos", color="blue", alpha=0.7, capsize=3)
ax1.plot(x_data, y_fit, 'r-', label=f"Ajuste: τ = ({tau_fit:.0f} ± {errors[1]:.0f}) ns", linewidth=2)
ax1.set_ylabel("Número de decaimientos")
ax1.legend()

ax1.set_title("Ajuste exponencial con fondo (B)")
ax1.grid(alpha=0.3)

# Graficar residuales normalizados
ax2.axhline(0, color='black', linestyle='--', alpha=0.8)
ax2.scatter(x_data, residuales_normalizados, color='red', alpha=0.7)
ax2.set_xlabel("Tiempo (ns)")
ax2.set_ylabel("Residuales normalizados")
ax2.set_ylim(-3, 3)
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()

 # Ajuste sin B
N_corr = y_data - B_fit 
filtro = (N_corr > 0) & (y_data > 0)  
x_puro = x_data[filtro]   
y_puro = N_corr[filtro]    
yerr_puro = np.sqrt(y_data[filtro])  

def modelo_sin_fondo(t, A, tau):
    return A * np.exp(-t / tau)


p0_puro = [A_fit, tau_fit]  


popt_puro, pcov_puro = curve_fit(modelo_sin_fondo, x_puro, y_puro, p0=p0_puro, sigma=yerr_puro, absolute_sigma=True)

A_p, tau_p = popt_puro
err_p = np.sqrt(np.diag(pcov_puro))

print("\n--- AJUSTE SIN FONDO (MEJORADO) ---")
print(f"A'    = {A_p:.1f} ± {err_p[0]:.1f}")
print(f"τ'    = {tau_p:.1f} ± {err_p[1]:.1f} ns")
print(f"τ'    = {tau_p/1000:.3f} ± {err_p[1]/1000:.3f} µs")


y_fit_puro = modelo_sin_fondo(x_puro, *popt_puro)

#Cacular residuales normalizados
residuales_sin_fondo = y_puro - y_fit_puro
residuales_normalizados_sin = residuales_sin_fondo / yerr_puro


tt = np.linspace(x_puro.min(), x_puro.max(), 600)

# Crear figura con dos subgráficos
fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

# Graficar el ajuste con barras de error
ax[0].errorbar(x_puro, y_puro, yerr=yerr_puro, fmt='o', ms=5, label="Datos corregidos (sin fondo)", color="blue", alpha=0.7, capsize=3)
ax[0].plot(tt, modelo_sin_fondo(tt, *popt_puro), 'r-', lw=2, label=f"Ajuste: A·exp(-t/τ_obs), τ_obs = ({tau_p:.0f} ± {err_p[1]:.0f}) ns")
ax[0].set_ylabel("Número de decaimientos")
ax[0].set_title("Ajuste exponencial sin fondo")
ax[0].legend()
ax[0].grid(alpha=0.3)

# Graficar residuales normalizados
ax[1].scatter(x_puro, residuales_normalizados_sin, s=20, label="Residuales normalizados", color="red", alpha=0.7)
ax[1].axhline(0.0, ls="--", c="k", alpha=0.8, label='Línea cero')
ax[1].set_xlabel("Tiempo (ns)")
ax[1].set_ylabel("Residuales normalizados")
ax[1].set_ylim(-3.5, 3.5)
ax[1].legend(fontsize=9)
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Constantes físicas
hbar_GeV_s = 6.582119569e-25  # hbar en GeV·s
m_mu_GeV = 0.1056583755  # masa del muón en GeV/c^2
hbar_c_GeV2 = 1.973269804e-14  # hbar * c en GeV·cm
tau_mas = 2.211 * 1e-6
err_tau_mas = 0.003 * 1e-6
tau_menos = 2.043 * 1e-6
err_tau_menos = 0.003 * 1e-6


#Razón entre muones y antimuones

rho = (((tau_menos * tau_mas) - ((tau_p*1e-9) *tau_mas)))/(tau_menos * ((tau_p*1e-9)  - tau_mas))

d_p_tau_p = (tau_mas * (tau_mas - tau_menos))/(tau_menos * ((tau_p*1e-9) - tau_mas)**2)
dp_tau_mas = ((tau_p*1e-9) * (tau_menos - tau_p*1e-9)) / (tau_menos * ((tau_p*1e-9) - tau_mas)**2)
dp_tau_menos = ((tau_p*1e-9) * tau_mas)/((tau_menos**2) * (tau_p*1e-9) - tau_mas)

error_rho = np.sqrt((d_p_tau_p * (err_p[1]*1e-9))**2 + (dp_tau_mas * err_tau_mas)**2 + (dp_tau_menos * err_tau_menos)**2)

print(f"El valor de la propocion entre muones y antimuones es {rho} ± {error_rho}")


#Energía de Fermi

numerador = (192 * np.pi **3 * hbar_GeV_s)
denominador = (m_mu_GeV)**5 * tau_p*(1e-9)

G = np.sqrt(numerador/denominador)

G_error = 0.5 * G * (err_p[1] * 1e-9/ (tau_p*1e-9))

print(f"El valor de la constante de Fermi es G_F / (hbar * c)^3 {G} ± {G_error}) GeV^-2")