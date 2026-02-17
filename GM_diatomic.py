import os
import numpy as np
from scipy.special import erf, erfinv
#from math import erf
from numpy.linalg import norm
from mlmm import VelocityData, plot_learn_curve, n_fold_cv, fileinfo,VelocityDataOmegaData, OmegaData

import matplotlib.pyplot as plt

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
    n_MD = X.shape[0]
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
        #omega_bond = np.copy(X2)
        v_tr=np.copy(v_TF[:n_MD,:])
        v_omega = np.copy(X2)
        v_mp = np.sqrt(2 * kB * wall_temp / mass_kg)
        omega_mp = np.sqrt(2 * kB * wall_temp / I)
        #--- Normalazing the translational and rotational velocities
        data_train_10D = np.concatenate((v_tr*conv_v/v_mp,X2*conv_omega/omega_mp),axis=1)

        print('The total number of training points is: {} \n'.format(data_train_10D.shape[0]))
        
    else:
        data_train_10D = data_for_AC_MD
        print('The total number of training points is: {} \n'.format(data_train_10D.shape[0]))

print(X.shape)
print(Y.shape)

# -------- Reduce dataset first (important) ----------
max_points = 4000
idx = np.random.choice(data_train_10D.shape[0], max_points, replace=False)

X = data_train_10D[idx]
y = Y[idx]

print("Training on reduced dataset:", X.shape)

# -------- Model: Gaussian Process Regression (supervised) ----------
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.decomposition import PCA

# Use the first output dimension as the supervised target for visualization
# If you want a different output column, change `target_col` accordingly.
target_col = 0
y_target = y[:, target_col]

# Define a kernel and fit GPR
kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1e1))
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=0)
gpr.fit(X, y_target)
print("GPR kernel after fit:", gpr.kernel_)

# Evaluate on training data for a quick diagnostic
y_pred_train, y_std_train = gpr.predict(X, return_std=True)
mse = np.mean((y_pred_train - y_target) ** 2)
print("Train MSE (target {}):".format(target_col), mse)
print("y mean:", np.mean(Y))
print("y std:", np.std(Y))

# -------- Contour plot (PCA projection of predicted target) ----------
# Project features to 2D with PCA for visualization
pca = PCA(n_components=2, random_state=0)
X_pca = pca.fit_transform(X)

# Create grid in PCA space
pad = 0.5 * np.std(X_pca, axis=0)
x_min, x_max = X_pca[:, 0].min() - pad[0], X_pca[:, 0].max() + pad[0]
y_min, y_max = X_pca[:, 1].min() - pad[1], X_pca[:, 1].max() + pad[1]
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
grid_pca = np.column_stack([xx.ravel(), yy.ravel()])

# Map grid back to original feature space before predicting
grid_orig = pca.inverse_transform(grid_pca)

# Predict mean on the grid
y_mean = gpr.predict(grid_orig)
y_mean = y_mean.reshape(xx.shape)

# Plot contour of predicted mean and overlay training points colored by true target
plt.figure(figsize=(8, 6))
cf = plt.contourf(xx, yy, y_mean, levels=25, cmap='viridis')
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_target, s=8, cmap='plasma', linewidths=0)
plt.title('GPR predicted target{} (PCA projection)'.format(target_col))
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.colorbar(cf, label='predicted target')
plt.tight_layout()
plt.savefig('gpr_contour_target{}.png'.format(target_col), dpi=300)
plt.close()

# -------- Bayesian Gaussian Mixture: automatic component inference ----------
from sklearn.mixture import BayesianGaussianMixture

# Fit a BayesianGaussianMixture with a generous upper bound on components
bgm = BayesianGaussianMixture(
    n_components=20,
    weight_concentration_prior_type='dirichlet_process',
    weight_concentration_prior=1e-2,
    covariance_type='full',
    random_state=0,
    max_iter=500
)
bgm.fit(X)
weights = bgm.weights_
effective_components = np.sum(weights > 1e-3)
labels_bgm = bgm.predict(X)
print('BayesianGMM effective components (weight>1e-3):', int(effective_components))
print('BayesianGMM weights (top 10):', np.round(np.sort(weights)[-10:], 4))

# Evaluate BGM density on the same PCA grid (grid_orig computed above)
logprob_bgm = bgm.score_samples(grid_orig)
pdf_bgm = np.exp(logprob_bgm).reshape(xx.shape)

# Plot BGM density contour with cluster labels
plt.figure(figsize=(8, 6))
cf = plt.contourf(xx, yy, pdf_bgm, levels=25, cmap='viridis')
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_bgm, s=8, cmap='tab10', linewidths=0)
plt.title('BayesianGMM density and labels (PCA projection)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.colorbar(cf, label='density')
plt.tight_layout()
plt.savefig('bgm_contour_labels.png', dpi=300)
plt.close()

# -------- 3D surface plot of BayesianGMM density (PCA grid) ----------
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

# Use the previously computed grid (xx, yy) and Bayesian GMM pdf (pdf_bgm)
# Plot a smooth surface; convert to float to avoid dtype issues
Xsurf = xx.astype(float)
Ysurf = yy.astype(float)
Zsurf = pdf_bgm.astype(float)

surf = ax.plot_surface(Xsurf, Ysurf, Zsurf, cmap='viridis', linewidth=0, antialiased=True, rcount=200, ccount=200)
ax.set_title('BayesianGMM density (3D, PCA projection)')
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_zlabel('density')
fig.colorbar(surf, ax=ax, shrink=0.6, aspect=10, pad=0.1)
plt.tight_layout()
plt.savefig('bgm_3d_surface.png', dpi=300)
plt.close()











