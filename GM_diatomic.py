import os
import numpy as np
from scipy.special import erf, erfinv
#from math import erf
from numpy.linalg import norm
from mlmm.func_postprocess import add_cluster_ellipses
from mlmm import VelocityData, plot_learn_curve, n_fold_cv, fileinfo,VelocityDataOmegaData, OmegaData
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

# --------------------------------------------------
# helper utilities for Part A analysis
# --------------------------------------------------

def load_translational_data(filepath):
    """Read translational MD file and return Nx6 matrix
    columns: vx_in, vy_in, vz_in, vx_out, vy_out, vz_out."""
    raw = np.loadtxt(filepath, skiprows=1)
    return raw[:, 0:6]


def compute_ac_h2(vel6):
    """Compute accommodation coefficients for H2 using module function."""
    return func_postprocess.compute_AC_correlation_method(vel6, 'H2', 'y')

# --------------------------------------------------

from datetime import date
today = date.today().strftime("%b-%d-%Y")
import periodictable

import sys
from mlmm import func_postprocess
import time



er_type = 'MAE'

system_6D = False
system_10D = True
system_omega = True
wall_temp = 300
Liao_Transfer_Function = True

kB,conv_v,conv_omega,av_num = 1.38064852e-23,1.0e2,1.0e12,6.022e23




x_data = [
          ]
y_data = [
          ]

x_omega = []
y_omega = []

x_MD = []
y_MD = []

path_to_data = r'D:\Q3_MASTERS\Q3_Machine learning for multiphysics\Gaastra - Nedea Silvias files - Materials_for_ML_assignment_2026\H2_IsoThermalWalls_Sw_0'
path_save_data='./'+path_to_data
#path_to_data = 'Shahin/test_data/'



for file in os.listdir(path_to_data):

    if file.endswith(".txt") and "MD" in file:
        x_MD.append(os.path.join(path_to_data,file))
        #here we are assuming that the file name contains "MD" for translational velocity data and "omega" for rotational velocity data, this can be changed based on the actual file naming convention used in the dataset
        y_MD.append('')

    if file.endswith(".txt") and "omega" in file:
        x_omega.append(os.path.join(path_to_data,file))
        y_omega.append('')
print("Data files found:",x_MD)


######################################################################################
#------------------------------- Getting translational velocity data
####--------------------------------------------------------------------------------------------------
for x_data_file,y_data_file in zip(x_MD,y_MD):
    

    conf = VelocityData(x_data_file, frames=None)#[0,30000])
    conf.getRep(rep='vxvyvz',nuc=None) #rep options: vxvyvz, vel2norm, vx2,vy2,vz2,vx,vy,vz
    file_name=x_data_file.replace('.','/')
    file_name=file_name.split('/')
    set_name = file_name[1]
    #X = conf.X
    #y = conf.y
    # ---------------- Load translational velocity data ----------------
    for tr_file in x_MD:

        raw_tr = np.loadtxt(tr_file, skiprows=1)

        X_tr_in  = raw_tr[:, 0:3]   # vx_in, vy_in, vz_in
        Y_tr_out = raw_tr[:, 3:6]   # vx_out, vy_out, vz_out

        print("Translational data shape:", raw_tr.shape)
    # ---------------- Load rotational velocity data ----------------
    for rot_file in x_omega:

        raw_rot = np.loadtxt(rot_file, skiprows=1)

        X_rot_in  = raw_rot[:, 0:2]   # Omega_1_in, Omega_2_in
        Y_rot_out = raw_rot[:, 2:4]   # Omega_1_out, Omega_2_out

        print("Rotational data shape:", raw_rot.shape)
    
    # Combine translational and rotational parts
    X  = np.concatenate((X_tr_in,  X_rot_in),  axis=1)   # (N,5)
    Y  = np.concatenate((Y_tr_out, Y_rot_out), axis=1)   # (N,5)

    print("Final input shape:", X.shape)
    print("Final output shape:", Y.shape)

    print("Y std:", np.std(Y))   # Should NOT be zero



    if "He" in path_to_data:
        mass = getattr(periodictable,'He').mass
        gas_name = 'He'
    elif "Ar" in path_to_data:
        mass = getattr(periodictable,'Ar').mass
        gas_name = 'Ar'
    elif "H2" in path_to_data:
        mass =2* getattr(periodictable,'H').mass
        gas_name = 'H2'
        l_b=0.741e-10
        mass_kg = mass * 0.001 / av_num
        I=(mass_kg/4)*l_b**2
    elif "N2" in path_to_data:
        mass =2* getattr(periodictable,'N').mass
        gas_name = 'N2'
        l_b=1.097e-10
        mass_kg = mass * 0.001 / av_num
        I=(mass_kg/4)*l_b**2
    else:
        print ("Unable to identify impinging atom type...")
        ele = str(input("Enter the impinging atom symbol : "))
        mass = getattr(periodictable,ele).mass
        v_mp = np.sqrt(2 * kB * wall_temp / mass_kg)
        omega_mp = np.sqrt(2 * kB * wall_temp / I)
    print ('Atomic mass for {} molecule is {:1.4f} \n'.format(gas_name,mass))
    n_MD = X.shape[0]# number of MD data points, should be the same as Y.shape[0] and raw_tr.shape[0]
    print('Number of MD tr velocity data points: {} \n'.format(n_MD))
    # Implementing Liao Transfer function on perpendicular velocity component
    v_TF,T_in,T_out,theta_in,theta_out=func_postprocess.liao_transform(raw_tr,mass,'y')


######################################################################################
#------------------------------- Getting angular velocity data
####--------------------------------------------------------------------------------------------------
if system_omega:
    for x_data_file2,y_data_file2 in zip(x_omega,y_omega):
        #conf2 = OmegaData(x_data_file2, frames=frames)#[0,30000])
        conf2 = OmegaData(x_data_file2, frames=None)#[0,30000])
        conf2.getRep(rep='omega1omega2',nuc=None) #rep options: vxvyvz, vel2norm, vx2,vy2,vz2,vx,vy,vz
        omega_file_name = x_data_file2.replace('.','/')
        omega_file_name = omega_file_name.split('/')
        omega_name = omega_file_name[1]
        print(omega_name)
        X2 = conf2.X2
        y2 = conf2.y2
        print('Number of MD rot velocity data points: {} \n'.format(X2.shape[0]))
        X2_TF=np.copy(X2)
        Y2_TF=np.copy(y2)
        omega_TF=np.vstack((X2_TF,-X2_TF))
        y2_TF=np.hstack((Y2_TF,-Y2_TF))
######################################################################################

######################################################################################
#------------------------------- Implementing GM model on 10D data
####--------------------------------------------------------------------------------------------------                   
                  
if system_10D:
    vel_tr = np.copy(X)
    vel_tr[:,1]=np.abs(vel_tr[:,1])
    vel_tr[:,4]=np.abs(vel_tr[:,4])
    data_for_AC_MD = np.concatenate((vel_tr,X2),axis=1)

    
    if Liao_Transfer_Function:
        v_tr=np.copy(v_TF[:n_MD,:])
        v_omega = np.copy(X2)
        v_mp = np.sqrt(2 * kB * wall_temp / mass_kg)
        omega_mp = np.sqrt(2 * kB * wall_temp / I)
        #omega_bond = np.copy(X2)
        #--- Normalazing the translational and rotational velocities
        data_train_10D = np.concatenate((v_tr*conv_v/v_mp,X2*conv_omega/omega_mp),axis=1)

        print('The total number of training points is: {} \n'.format(data_train_10D.shape[0]))
        
    else:
        data_train_10D = data_for_AC_MD
        print('The total number of training points is: {} \n'.format(data_train_10D.shape[0]))

print(X.shape)
print(Y.shape)



# --- Build FULL joint dataset: in + out (trans + rot) ---

Z_full = np.concatenate(
    (X_tr_in, Y_tr_out, X_rot_in, Y_rot_out),
    axis=1
)

# If using Liao + normalization, apply consistently here
if Liao_Transfer_Function:
    v_tr_full = v_TF[:n_MD, :]
    Z_full = np.concatenate(
        (v_tr_full[:,0:3],   # v_in
         v_tr_full[:,3:6],   # v_out
         X_rot_in,
         Y_rot_out),
        axis=1
    )

# Reduce dataset
max_points = 10000
idx = np.random.choice(Z_full.shape[0], max_points, replace=False)
Z = Z_full[idx]

print("Training on joint dataset:", Z.shape)


# Training sections removed per user request. Only data extraction is retained.



# --------------------------------------------------
# Part A evaluation using prepared 10‑D dataset
# --------------------------------------------------
# Z contains the full joint MD dataset:
# [v_in, v_out, omega_in, omega_out]
# We fit a GMM directly to `X` and compare statistics between the MD
# points and samples drawn from the mixture.

def run_partA():
    print("\n=== Running Part A on prepared dataset ===")
    print(f"Dataset shape: {Z.shape}")

    # compute accommodation coefficients from the MD dataset
    md_ac = compute_ac_h2(Z)
    # calculate and print gas temperature from velocity variance (slide formula)
    mass = 2 * getattr(periodictable,'H').mass * 0.001 / av_num  # H2 mass in kg
    # Calculate temperature from normalized velocities (for comparison)
    v2mean = np.mean(np.sum(Z[:,0:3]**2,axis=1)) * (conv_v**2)
    T_g = v2mean * mass / (4 * kB)
    

    # Calculate and print gas temperature from raw (un-normalized) velocities
    # Use the original raw_tr loaded earlier (assumes raw_tr is available in scope)
    try:
        v2mean_raw = np.mean(np.sum(raw_tr[:,0:3]**2, axis=1)) * (conv_v**2)
        T_g_raw = v2mean_raw * mass / (4 * kB)
        print(f"Gas temperature (from <v^2>, raw): {T_g_raw:.3f} K")
    except Exception as e:
        print("Could not compute gas temperature from raw velocities:", e)

    # Use raw_tr for temperature calculation
    #v2mean_raw = np.mean(np.sum(raw_tr[:,0:3]**2, axis=1)) * (conv_v**2)
    #T_g_raw = v2mean_raw * mass / (4 * kB)
    #print(f"Gas temperature (from <v^2>, raw): {T_g_raw:.3f} K")

    # option: compute alpha according to slide formula using energies
    K_i = 0.5 * mass * v2mean
    K_o = np.mean(0.5 * mass * np.sum(Z[:,3:6]**2,axis=1) * (conv_v**2))
    # assume wall energy = 0 (ideal diffuse), so alpha = (K_i-K_o)/(K_i-0)
    alpha_slide = (K_i - K_o) / K_i
    print(f"Slide-style alpha_K (trans.): {alpha_slide:.4f}")
 
    print("MD ACs", md_ac[:7])
    if Z.shape[1] >= 10:
        # rotational/mac_latent entries follow after the first 7
        print("MD rotational/energy ACs", md_ac[7:])



    Ks = range(1, 11)
    bics = []
    for k in Ks:
        gm = GaussianMixture(n_components=k, covariance_type="full", random_state=42, n_init=5, max_iter=500, tol=1e-6)
        gm.fit(Z)
        bics.append(gm.bic(Z))
        print("K:", k, "BIC:", bics[-1])
    plt.figure()
    plt.plot(list(Ks), bics, marker="o")
    plt.xlabel("K (n_components)")
    plt.ylabel("BIC (lower is better)")
    plt.title("GMM Model Selection: BIC vs K")
    plt.tight_layout()
    plt.savefig("BIC_vs_K.png", dpi=300)
    plt.close()
    print("Saved: BIC_vs_K.png")
    best_k = list(Ks)[int(np.argmin(bics))]
    print("Best K by BIC:", best_k)



    # fit a Gaussian mixture to the full MD joint data
    gm6 = GaussianMixture(
    n_components=best_k,
    covariance_type='full',
    random_state=42,
    max_iter=500,
    tol=1e-6,
    n_init=5,
    verbose=1
    )
    gm6.fit(Z)
    print("Train avg log-likelihood (score):", gm6.score(Z))
    print("BIC:", gm6.bic(Z))
    print("AIC:", gm6.aic(Z))

    print("Converged:", gm6.converged_)
    print("Iterations used:", gm6.n_iter_) 
    if hasattr(gm6, "lower_bounds_"):
        plt.figure()
        plt.plot(gm6.lower_bounds_, marker='o')
        plt.xlabel("EM Iteration")
        plt.ylabel("Log-Likelihood Lower Bound")
        plt.title("EM Convergence of GMM (K=4)")
        plt.tight_layout()
        plt.savefig("EM_convergence_K6.png", dpi=300)
        plt.close()
        print("Saved: EM_convergence_K6.png") 
    samples, _ = gm6.sample(Z.shape[0])
    lb = gm6.lower_bounds_
    delta_lb = np.diff(lb)

    plt.figure()
    
    plt.semilogy(np.abs(delta_lb), marker='o')
    plt.axhline(y=gm6.tol, linestyle='--')
    plt.xlabel("EM Iteration")
    plt.ylabel("Change in Log-Likelihood")
    plt.title("EM Convergence (Δ Log-Likelihood)")
    plt.tight_layout()
    plt.savefig("EM_delta_convergence.png", dpi=300)
    plt.close()
 
    # plt.figure(figsize=(6,4))
    # plt.plot(hist_data, label='GMM log-likelihood')
    # plt.xlabel('Iteration')
    # plt.ylabel('Log-likelihood')
    # plt.title('GMM Training Convergence')
    # plt.legend()
    # plt.savefig('partA_gmm_convergence.png', dpi=300)
    # plt.close()
    # compute ACs for GM-generated samples
    gm_ac = compute_ac_h2(samples)
    print("GM ACs", gm_ac[:7])
    if samples.shape[1] >= 10:
        print("GM rotational/energy ACs", gm_ac[7:])
    

    # plot incoming & outgoing for MD before/after GM similar to slide
    comps = ['vx','vy','vz']
    fig, axes = plt.subplots(3, 2, figsize=(10,12))
    for i, comp in enumerate(comps):
        axes[i,0].hist(Z[:,i], bins=40, alpha=0.6, label='MD in')
        axes[i,0].hist(samples[:,i], bins=40, alpha=0.4, label='GM in')
        axes[i,0].set_title(f'{comp}_in')
        axes[i,0].legend()

        axes[i,1].hist(Z[:,i+3], bins=40, alpha=0.6, label='MD out')
        axes[i,1].hist(samples[:,i+3], bins=40, alpha=0.4, label='GM out')
        axes[i,1].set_title(f'{comp}_out')
        axes[i,1].legend()
    plt.tight_layout()
    fname = 'partA_in_out_comparison.png'
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"Saved: {fname}")
    # rotational components (omega_out) if present
    if Z.shape[1] >= 10:
        omega_comps = ['omega1_out', 'omega2_out']
        fig, axes = plt.subplots(2, 2, figsize=(10,8))
        for i, comp in enumerate(omega_comps):
            # MD vs GM omega_in
            axes[i,0].hist(Z[:,i+6], bins=40, alpha=0.6, label='MD in')
            axes[i,0].hist(samples[:,i+6], bins=40, alpha=0.4, label='GM in')
            axes[i,0].set_title(f'{comp.replace("_out","_in")}')
            axes[i,0].legend()
            # MD vs GM omega_out
            axes[i,1].hist(Z[:,i+8], bins=40, alpha=0.6, label='MD out')
            axes[i,1].hist(samples[:,i+8], bins=40, alpha=0.4, label='GM out')
            axes[i,1].set_title(f'{comp}_out')
            axes[i,1].legend()
        plt.tight_layout()
        fname = 'partA_omega_in_out_comparison.png'
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"Saved: {fname}")

    # Cluster (scatter/density) plot: v_in vs v_out for each velocity component (MD only)
    for i, comp in enumerate(['vx', 'vy', 'vz']):
        plt.figure(figsize=(5,5))
        plt.hexbin(Z[:,i], Z[:,i+3], gridsize=60, cmap='viridis', bins='log')
        plt.plot([-1,1], [-1,1], 'r--', lw=2, label='Specular (y=x)')
        plt.xlabel(f'{comp}_in')
        plt.ylabel(f'{comp}_out')
        plt.title(f'{comp}_in vs {comp}_out (MD)')
        plt.legend()
        plt.axis('equal')
        plt.tight_layout()
        fname = f'partA_{comp}_in_vs_out.png'
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"Saved: {fname}")

# --------------------------------------------------
# Full accommodation coefficient comparison (H2)
# --------------------------------------------------

    md_ac = np.array(md_ac)
    gm_ac = np.array(gm_ac)

    coeff_labels = [
        'MAC_x',
        'MAC_y',
        'MAC_z',
        'EAC_x',
        'EAC_y',
        'EAC_z',
        'EAC_tr (vel)',
        'EAC_tr (energy)',
        'EAC_rot (vel)',
        'EAC_rot (energy)',
        'EAC_total (energy)'
    ]

    n_coeff = len(md_ac)
    x = np.arange(n_coeff)
    width = 0.35

    plt.figure(figsize=(14,6))

    plt.bar(x - width/2, md_ac, width, label='MD')
    plt.bar(x + width/2, gm_ac, width, label='GM')

    plt.xticks(x, coeff_labels, rotation=45, ha='right')
    plt.ylabel('Accommodation Coefficient')
    plt.title('H2 Accommodation Coefficients: MD vs Gaussian Mixture')
    plt.ylim(0, 1.2)
    plt.legend()

    plt.tight_layout()
    plt.savefig('partA_all_AC_comparison.png', dpi=300)
    plt.close()

    print("Saved: partA_all_AC_comparison.png")
    return md_ac, gm_ac, gm6
if __name__ == '__main__':

    md_ac, gm_ac, gm6 = run_partA()

    # ---- Combined Cluster Visualization (vx, vy, vz in one figure) ----
    labels = gm6.predict(Z)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    components = ['vx', 'vy', 'vz']

    for i, comp in enumerate(components):
        axes[i].scatter(
            Z[:, i],        # v_in
            Z[:, i+3],      # v_out
            c=labels,
            cmap='tab10',
            s=8,
            alpha=0.6
        )

        axes[i].plot([-1,1], [-1,1], 'k--', lw=2)
        axes[i].set_xlabel(f'{comp}_in')
        axes[i].set_ylabel(f'{comp}_out')
        axes[i].set_title(f'{comp}_in vs {comp}_out')
        axes[i].axis('equal')

    plt.tight_layout()
    plt.savefig("clusters_all_velocity_components.png", dpi=300)
    plt.close()

    print("Saved: clusters_all_velocity_components.png")

