import numpy as np
import matplotlib.pyplot as plt
import torch

#Vf = np.fromfile('v0_xyz_16_16_128.dat').reshape(3,16,16,128)


def decompose(Vf):
    _, NX, NY, NZ = Vf.shape

    Vfx = Vf[0] #[Nx, Ny, Nz]
    Vfy = Vf[1]
    Vfz = Vf[2]

    vx_f = np.fft.fftn(Vfx)
    vy_f = np.fft.fftn(Vfy)
    vz_f = np.fft.fftn(Vfz)

    kx = np.fft.fftfreq(NX).reshape(NX,1,1) # [Nx, 1, 1]
    ky = np.fft.fftfreq(NY).reshape(NY,1)   # [Ny, 1]
    kz = np.fft.fftfreq(NZ)                 # [Nz]
    k2 = kx**2 + ky**2 + kz**2              # [Nx, Ny, Nz]
    k2[0,0,0] = 1. # to avoid inf. we do not care about the k=0 component

    # k_dot_V_f is the Fourier transform of divergence, without the 'i' factor
    k_dot_V_f = (vx_f * kx +  vy_f * ky + vz_f * kz)
    
    # Calculate compressive velocity component in Fourier space
    V_compressive_k_x = (k_dot_V_f / k2) * kx
    V_compressive_k_y = (k_dot_V_f / k2) * ky
    V_compressive_k_z = (k_dot_V_f / k2) * kz

    # Transform back to spatial domain
    # The result should be real for a real input, so we take .real to discard numerical noise
    V_compressive_x = np.fft.ifftn(V_compressive_k_x).real
    V_compressive_y = np.fft.ifftn(V_compressive_k_y).real
    V_compressive_z = np.fft.ifftn(V_compressive_k_z).real

    V_solenoidal_x = Vfx - V_compressive_x
    V_solenoidal_y = Vfy - V_compressive_y
    V_solenoidal_z = Vfz - V_compressive_z

    # Optional: check if the solenoidal part is really divergence-free
    # divVs = np.fft.ifftn((np.fft.fftn(V_solenoidal_x) * kx + np.fft.fftn(V_solenoidal_y) * ky + np.fft.fftn(V_solenoidal_z) * kz) * 1j * 2. * np.pi)
    
    compress = np.stack([V_compressive_x, V_compressive_y, V_compressive_z])
    solen = np.stack([V_solenoidal_x, V_solenoidal_y, V_solenoidal_z])
    return solen, compress


def fft_integral(V):
    # 参数设置
    U_x_k = np.fft.fft2(V[0])
    U_y_k = np.fft.fft2(V[1])
    _, Ny, Nx = V.shape

    # 频率分量
    kx = np.fft.fftfreq(Nx, 1.)
    ky = np.fft.fftfreq(Ny, 1.)
    KX = kx[None, :]
    KY = ky[:, None]
    K_sq = KX**2 + KY**2
    K_sq[0, 0] = 1.0

    # The user has confirmed the original formulation is correct for their context.
    # Reverting to the original expressions for divergence and curl.
    div_U_k = 1j * (KY * U_x_k + KX * U_y_k)
    curl_U_k = 1j * (KY * U_x_k - KX * U_y_k)
    
    # Solve for scalar potential phi and compressive velocity
    # k . U_k must be consistent with the divergence calculation.
    # The original div_U_k corresponds to FT(d(U_x)/dy + d(U_y)/dx).
    # To maintain consistency for the Helmholtz decomposition, the projection
    # must use the same "swapped" vector dot product.
    k_dot_U_k = (KY * U_x_k + KX * U_y_k)

    # Compressive velocity in Fourier space
    Vc_x_k = (k_dot_U_k / K_sq) * KX
    Vc_y_k = (k_dot_U_k / K_sq) * KY
    Vc_x_k[0, 0] = 0
    Vc_y_k[0, 0] = 0
    V_compressive_x = np.fft.ifft2(Vc_x_k).real
    V_compressive_y = np.fft.ifft2(Vc_y_k).real
    
    # In this context, the 2*pi scaling factor from the Fourier derivative is omitted
    # for consistency with the calculation of div and curl.
    # phi_k = -i * (k . U_k) / K_sq
    phi_k = -1j * k_dot_U_k / K_sq
    phi_k[0, 0] = 0  # Set mean to zero

    # Transform back to spatial domain
    phi = np.fft.ifft2(phi_k).real
    div = np.fft.ifft2(div_U_k).real
    curl = np.fft.ifft2(curl_U_k).real

    V_compressive = np.stack([V_compressive_x, V_compressive_y])
    return phi, div, curl, V_compressive


def torch_fft_integral(V):
    # V: (B, 2, Ny, Nx) or (2, Ny, Nx); we handle both
    if V.dim() == 3:
        V = V.unsqueeze(0)  # Add batch dim
    B, _, Ny, Nx = V.shape

    U_x_k = torch.fft.fft2(V[:, 0])
    U_y_k = torch.fft.fft2(V[:, 1])

    kx = torch.fft.fftfreq(Nx, 1.).to(V.device)
    ky = torch.fft.fftfreq(Ny, 1.).to(V.device)
    KX = kx[None, None, :]
    KY = ky[None, :, None]
    K_sq = KX**2 + KY**2
    K_sq[:, 0, 0] = 1.0  # For each batch

    div_U_k = 1j * (KY * U_x_k + KX * U_y_k)
    curl_U_k = 1j * (KY * U_x_k - KX * U_y_k)

    k_dot_U_k = (KY * U_x_k + KX * U_y_k)

    Vc_x_k = (k_dot_U_k / K_sq) * KX
    Vc_y_k = (k_dot_U_k / K_sq) * KY
    Vc_x_k[:, 0, 0] = 0
    Vc_y_k[:, 0, 0] = 0

    V_compressive_x = torch.fft.ifft2(Vc_x_k).real
    V_compressive_y = torch.fft.ifft2(Vc_y_k).real

    phi_k = -1j * k_dot_U_k / K_sq
    phi_k[:, 0, 0] = 0

    phi = torch.fft.ifft2(phi_k).real
    div = torch.fft.ifft2(div_U_k).real
    curl = torch.fft.ifft2(curl_U_k).real

    V_compressive = torch.stack([V_compressive_x, V_compressive_y], dim=1)

    if B == 1:
        return phi.squeeze(0), div.squeeze(0), curl.squeeze(0), V_compressive.squeeze(0)
    return phi, div, curl, V_compressive