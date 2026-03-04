
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 15 15:32:41 2021

@author: s20180384
"""

import numpy as np
from scipy.special import erf, erfinv
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import colors
from matplotlib import cm
import itertools
from scipy.stats import entropy
from scipy.interpolate import interpn
from matplotlib.patches import Ellipse
kB=1.38064852e-23;
conv_v=1.0e2; #convert [An/ps] to [m/s]


def liao_transform(vel: np.array,mass: float,direction: str) -> (np.array,float,float,float,float):
    """Function that implements Liao transfer function on MD results"""
    v_mean_in=np.mean(((np.linalg.norm(vel[:,0:3],axis=1).reshape(-1,1))*conv_v)**2)
    v_mean_out=np.mean(((np.linalg.norm(vel[:,3:6],axis=1).reshape(-1,1))*conv_v)**2)
    T_in=v_mean_in*(mass*0.001/6.023e23)/4/kB
    T_out=v_mean_out*(mass*0.001/6.023e23)/4/kB
    theta_in=kB*T_in/(mass*0.001/6.023e23)
    theta_out=kB*T_out/(mass*0.001/6.023e23)
    v_x_in=np.hstack((vel[:,0],-vel[:,0])).reshape(-1,1)
    v_x_out=np.hstack((vel[:,3],-vel[:,3])).reshape(-1,1)
    v_y_in=np.hstack((vel[:,1],-vel[:,1])).reshape(-1,1)
    v_y_out=np.hstack((vel[:,4],-vel[:,4])).reshape(-1,1)
    v_z_in=np.hstack((vel[:,2],-vel[:,2])).reshape(-1,1)
    v_z_out=np.hstack((vel[:,5],-vel[:,5])).reshape(-1,1)
    if direction=='y':
        v_y_in_TF=((np.sqrt(2*theta_in)*erfinv(1.0-2.0*np.exp(-1.0*((v_y_in*conv_v)**2)/(2*theta_in))))/conv_v).reshape(-1,1)
        v_y_out_TF=((np.sqrt(2*theta_out)*erfinv(1.0-2.0*np.exp(-1.0*((v_y_out*conv_v)**2)/(2*theta_out))))/conv_v).reshape(-1,1)
        v_TR=np.concatenate((v_x_in,v_y_in_TF,v_z_in,v_x_out,v_y_out_TF,v_z_out),axis=1)
        return v_TR,T_in,T_out,theta_in,theta_out
    if direction=='z':
        v_z_in_TF=((np.sqrt(2*theta_in)*erfinv(1.0-2.0*np.exp(-1.0*((v_z_in*conv_v)**2)/(2*theta_in))))/conv_v).reshape(-1,1)
        v_z_out_TF=((np.sqrt(2*theta_out)*erfinv(1.0-2.0*np.exp(-1.0*((v_z_out*conv_v)**2)/(2*theta_out))))/conv_v).reshape(-1,1)
        v_TR=np.concatenate((v_x_in,v_y_in,v_z_in_TF,v_x_out,v_y_out,v_z_out_TF),axis=1)
        return v_TR,T_in,T_out,theta_in,theta_out
#---------------------------------------------------------------------------------------------------
def liao_R_transform(vel: np.array,theta_in: float,theta_out: float,direction: str) -> np.array:
    """Function that implements Liao R-transfer function on results"""
    if direction=='y':
        v_y_in_RTF=(np.sqrt(-2.0*theta_in*np.log(0.5-0.5*erf((vel[:,1]*conv_v)/(np.sqrt(2*theta_in))))))/conv_v
        v_y_out_RTF=(np.sqrt(-2.0*theta_out*np.log(0.5-0.5*erf((vel[:,4]*conv_v)/(np.sqrt(2*theta_out))))))/conv_v
        vel2=np.copy(vel)
        vel2[:,1]=v_y_in_RTF
        vel2[:,4]=v_y_out_RTF
        return vel2
    if direction=='z':
        v_z_in_RTF=(np.sqrt(-2.0*theta_in*np.log(0.5-0.5*erf((vel[:,2]*conv_v)/(np.sqrt(2*theta_in))))))/conv_v
        v_z_out_RTF=(np.sqrt(-2.0*theta_out*np.log(0.5-0.5*erf((vel[:,5]*conv_v)/(np.sqrt(2*theta_out))))))/conv_v
        vel2=np.copy(vel)
        vel2[:,2]=v_z_in_RTF
        vel2[:,-1]=v_z_out_RTF
        return vel2
#######################################################################################3

def compute_AC_correlation_method(vel: np.array, gas_type: str, direction: str):

    # ------------------------------
    # Zero-intercept slope
    # ------------------------------
    def slope_origin(x, y):
        denom = np.dot(x, x)# + 1e-8  # add small value to prevent division by zero
        if denom == 0:
            return 0.0
        return np.dot(x, y) / denom # this is the slope of the line through the origin that best fits (x,y) in the least squares sense 

    mono = ['Ar', 'He']

    # ==============================
    # Translational – component-wise
    # ==============================
    a = slope_origin(vel[:, 0], vel[:, 3])
    MAC_x = 1 - a

    a = slope_origin(vel[:, 0]**2, vel[:, 3]**2)
    EAC_x = 1 - a

    a = slope_origin(vel[:, 1]**2, vel[:, 4]**2)
    EAC_y = 1 - a

    a = slope_origin(vel[:, 2]**2, vel[:, 5]**2)
    EAC_z = 1 - a

    # ==============================
    # Total translational energy
    # ==============================
    tr_in  = vel[:,0]**2 + vel[:,1]**2 + vel[:,2]**2
    tr_out = vel[:,3]**2 + vel[:,4]**2 + vel[:,5]**2

    a = slope_origin(tr_in, tr_out)
    EAC_tr = 1 - a

    # ==============================
    # Monoatomic gases
    # ==============================
    if gas_type in mono:

        if direction == 'y':
            a = slope_origin(np.abs(vel[:,1]), np.abs(vel[:,4]))
            MAC_y = 1 - a
            a = slope_origin(vel[:,2], vel[:,5])
            MAC_z = 1 - a

        if direction == 'z':
            a = slope_origin(vel[:,1], vel[:,4])
            MAC_y = 1 - a
            a = slope_origin(np.abs(vel[:,2]), np.abs(vel[:,5]))
            MAC_z = 1 - a

        return MAC_x, MAC_y, MAC_z, EAC_x, EAC_y, EAC_z, EAC_tr

    # ==============================
    # H2 (Diatomic)
    # ==============================
    if gas_type == 'H2':

        mg = 2 * 1.0079 * 0.001 / (6.022e23)  # kg
        mu = mg / 4
        b_l = 0.741e-10
        I = mu * b_l**2

        conv_omega = 1.0e12
        conv_J_2_eV = 6.24e18

        vel_tr_SI = vel[:, 0:6] * conv_v
        omega_SI  = vel[:, 6:10] * conv_omega

        tr_energy_in  = 0.5 * mg * np.linalg.norm(vel_tr_SI[:,0:3], axis=1)**2
        tr_energy_out = 0.5 * mg * np.linalg.norm(vel_tr_SI[:,3:6], axis=1)**2

        rot_energy_in  = 0.5 * I * (omega_SI[:,0]**2 + omega_SI[:,1]**2)
        rot_energy_out = 0.5 * I * (omega_SI[:,2]**2 + omega_SI[:,3]**2)

        tot_energy_in  = tr_energy_in + rot_energy_in
        tot_energy_out = tr_energy_out + rot_energy_out

        # --- Energy accommodation (through origin regression)

        a = slope_origin(tr_energy_in * conv_J_2_eV,
                         tr_energy_out * conv_J_2_eV)
        EAC_tr_energy = 1 - a

        rot_in_sq  = vel[:,6]**2 + vel[:,7]**2
        rot_out_sq = vel[:,8]**2 + vel[:,9]**2

        a = slope_origin(rot_in_sq, rot_out_sq)
        EAC_rot = 1 - a

        a = slope_origin(rot_energy_in * conv_J_2_eV,
                         rot_energy_out * conv_J_2_eV)
        EAC_rot_energy = 1 - a

        a = slope_origin(tot_energy_in * conv_J_2_eV,
                         tot_energy_out * conv_J_2_eV)
        EAC_tot_energy = 1 - a

        # Momentum accommodation (normal direction)
        if direction == 'y':
            a = slope_origin(np.abs(vel[:,1]), np.abs(vel[:,4]))
            MAC_y = 1 - a
            a = slope_origin(vel[:,2], vel[:,5])
            MAC_z = 1 - a

        if direction == 'z':
            a = slope_origin(np.abs(vel[:,1]), np.abs(vel[:,4]))
            MAC_y = 1 - a
            a = slope_origin(vel[:,2], vel[:,5])
            MAC_z = 1 - a

        return (MAC_x, MAC_y, MAC_z,
                EAC_x, EAC_y, EAC_z, EAC_tr,
                EAC_tr_energy,
                EAC_rot,
                EAC_rot_energy,
                EAC_tot_energy)

    # ==============================
    # N2 (same structure as H2)
    # ==============================
    if gas_type == 'N2':

        mg = 2 * 14.006 * 0.001 / (6.022e23)
        mu = mg / 4
        b_l = 1.097e-10
        I = mu * b_l**2

        conv_omega = 1.0e12
        conv_J_2_eV = 6.24e18

        vel_tr_SI = vel[:, 0:6] * conv_v
        omega_SI  = vel[:, 6:10] * conv_omega

        tr_energy_in  = 0.5 * mg * np.linalg.norm(vel_tr_SI[:,0:3], axis=1)**2
        tr_energy_out = 0.5 * mg * np.linalg.norm(vel_tr_SI[:,3:6], axis=1)**2

        rot_energy_in  = 0.5 * I * (omega_SI[:,0]**2 + omega_SI[:,1]**2)
        rot_energy_out = 0.5 * I * (omega_SI[:,2]**2 + omega_SI[:,3]**2)

        tot_energy_in  = tr_energy_in + rot_energy_in
        tot_energy_out = tr_energy_out + rot_energy_out

        a = slope_origin(tr_energy_in * conv_J_2_eV,
                         tr_energy_out * conv_J_2_eV)
        EAC_tr_energy = 1 - a

        rot_in_sq  = vel[:,6]**2 + vel[:,7]**2
        rot_out_sq = vel[:,8]**2 + vel[:,9]**2

        a = slope_origin(rot_in_sq, rot_out_sq)
        EAC_rot = 1 - a

        a = slope_origin(rot_energy_in * conv_J_2_eV,
                         rot_energy_out * conv_J_2_eV)
        EAC_rot_energy = 1 - a

        a = slope_origin(tot_energy_in * conv_J_2_eV,
                         tot_energy_out * conv_J_2_eV)
        EAC_tot_energy = 1 - a

        if direction == 'y':
            a = slope_origin(np.abs(vel[:,1]), np.abs(vel[:,4]))
            MAC_y = 1 - a
            a = slope_origin(vel[:,2], vel[:,5])
            MAC_z = 1 - a

        if direction == 'z':
            a = slope_origin(np.abs(vel[:,1]), np.abs(vel[:,4]))
            MAC_y = 1 - a
            a = slope_origin(vel[:,2], vel[:,5])
            MAC_z = 1 - a

        return (MAC_x, MAC_y, MAC_z,
                EAC_x, EAC_y, EAC_z, EAC_tr,
                EAC_tr_energy,
                EAC_rot,
                EAC_rot_energy,
                EAC_tot_energy)


# --------------------------------------------------
# Function to visualize and save GMM fits for all velocity components
# --------------------------------------------------
from scipy.stats import multivariate_normal

def plot_and_save_gmm_fits(Z, gm_model, comps_labels=None, save_dir='./gmm_plots'):
    """
    Visualize and save Gaussian Mixture fits for each velocity component.

    Parameters
    ----------
    Z : ndarray
        MD data (full joint dataset) shape (N, D)
    gm_model : GaussianMixture
        Trained Gaussian Mixture model
    comps_labels : list of str
        Optional: names of components
    save_dir : str
        Directory where plots will be saved
    """
    import os
    import matplotlib.pyplot as plt
    import numpy as np
    
    os.makedirs(save_dir, exist_ok=True)
    
    n_components = gm_model.n_components
    D = Z.shape[1]
    
    if comps_labels is None:
        comps_labels = [f'comp_{i}' for i in range(D)]
    
    for i in range(D):
        plt.figure(figsize=(6,4))
        # Histogram of MD data
        hist_vals, bins, _ = plt.hist(Z[:,i], bins=50, density=True, alpha=0.5, label='MD data')
        
        # x-grid for PDF
        x = np.linspace(np.min(Z[:,i]), np.max(Z[:,i]), 500)
        pdf_total = np.zeros_like(x)
        
        # Sum over all GMM components
        for j in range(n_components):
            mean = gm_model.means_[j, i]
            std = np.sqrt(gm_model.covariances_[j][i,i])
            weight = gm_model.weights_[j]
            pdf = weight * multivariate_normal.pdf(x, mean=mean, cov=std**2)
            pdf_total += pdf
            plt.plot(x, pdf, '--', label=f'Comp {j+1}')
        
        plt.plot(x, pdf_total, 'r-', lw=2, label='GMM total')
        plt.title(f'GMM fit for {comps_labels[i]}')
        plt.xlabel('Velocity')
        plt.ylabel('PDF')
        plt.legend()
        plt.tight_layout()
        
        # Save figure
        fname = os.path.join(save_dir, f'gmm_fit_{comps_labels[i]}.png')
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"Saved: {fname}")

        from matplotlib.patches import Ellipse

def add_cluster_ellipses(ax, x, y, labels, n_std=2.0, min_points=30, cmap='tab10', lw=2):
    labels = np.asarray(labels)
    x = np.asarray(x); y = np.asarray(y)

    uniq = np.unique(labels)
    colors = plt.get_cmap(cmap)(np.linspace(0, 1, max(len(uniq), 1)))

    for idx, lab in enumerate(uniq):
        m = labels == lab
        if m.sum() < min_points:
            continue

        pts = np.column_stack([x[m], y[m]])
        mean = pts.mean(axis=0)
        cov = np.cov(pts, rowvar=False)

        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]

        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        width, height = 2.0 * n_std * np.sqrt(np.maximum(vals, 0))

        ax.add_patch(Ellipse(
            xy=mean, width=width, height=height, angle=angle,
            facecolor='none', edgecolor=colors[idx % len(colors)], lw=lw, alpha=0.9
        ))
