import torch
from torch.nn.functional import grid_sample
import torch.nn.functional as F
import numpy as np
import fastremap

from skimage import morphology
from scipy.ndimage import mean, find_objects, binary_fill_holes
from scipy.ndimage.filters import maximum_filter1d
from numba import njit, prange
#import line_profiler
from .cellpose_tools import transforms
import cv2
from skimage.segmentation import watershed
#from m2f2 import run_iterations
torch_GPU = torch.device("cuda")
torch_CPU = torch.device("cpu")

def labels_to_flows(labels, use_gpu=False, device=None, redo_flows=False):
    """
    Convert labels (list of masks or flows) to flows for training model
    """

    # Labels b x 1 x h x w
    #优化：不要转numpy了吧
    if not isinstance(labels, np.ndarray):
        labels = labels.cpu().numpy().astype(np.int16)
    nimg = len(labels)

    if labels[0].ndim < 3:
        labels = [labels[n][np.newaxis, :, :] for n in range(nimg)]

    # Flows need to be recomputed
    if labels[0].shape[0] == 1 or labels[0].ndim < 3 or redo_flows:
        # compute flows; labels are fixed here to be unique, so they need to be passed back
        # make sure labels are unique!
        labels = [fastremap.renumber(label, in_place=True)[0] for label in labels]
        # time1 = time.time()
        veci = [
            masks_to_flows(labels[n][0], use_gpu=use_gpu, device=device)
            for n in range(nimg)
        ]
        # time2 = time.time()
        # logger.info(f"masks_to_flows_total: {time2 - time1}")

        # concatenate labels, distance transform, vector flows, heat (boundary and mask are computed in augmentations)
        flows = [
            np.concatenate((labels[n], labels[n] > 0.5, veci[n]), axis=0).astype(
                np.float32
            )
            for n in range(nimg)
        ]

    return np.array(flows)

"""
def labels_to_flows(labels, use_gpu=False, device=None, redo_flows=False):
    # Labels b x 1 x h x w
    #优化：不要转numpy了吧
    nimg = len(labels)
    # Flows need to be recomputed
    if labels[0].shape[0] == 1 or labels[0].ndim < 3 or redo_flows:
        # compute flows; labels are fixed here to be unique, so they need to be passed back
        # make sure labels are unique!
        # labels = [fastremap.renumber(label, in_place=True)[0] for label in labels]
        time1 = time.time()
        veci = [
            masks_to_flows(labels[n][0], use_gpu=use_gpu, device=device)
            for n in range(nimg)
        ]
        time2 = time.time()
        logger.info(f"masks_to_flows_total: {time2 - time1}")

        # concatenate labels, distance transform, vector flows, heat (boundary and mask are computed in augmentations)
        flows = [
            np.concatenate((labels[n], labels[n] > 0.5, veci[n]), axis=0).astype(
                np.float32
            )
            for n in range(nimg)
        ]

    return np.array(flows)
"""

def compute_masks(
    dP,
    cellprob,
    p=None,
    niter=200,
    cellprob_threshold=0.4,
    flow_threshold=0.4,
    interp=True,
    resize=None,
    use_gpu=True,
    device=None,
    min_size=15,
    return_inds=False,
):
    """compute masks using dynamics from dP, cellprob, and boundary"""

    cp_mask = cellprob > cellprob_threshold
    cp_mask = morphology.remove_small_holes(cp_mask, area_threshold=16)
    cp_mask = morphology.remove_small_objects(cp_mask, min_size=16)

    if np.any(cp_mask):  # mask at this point is a cell cluster binary map, not labels
        # follow flows
        if p is None:
            p, inds = follow_flows(
                dP * cp_mask / 5.0,
                niter=niter,
                interp=interp,
                use_gpu=use_gpu,
                device=device,
            )
            if inds is None:
                shape = resize if resize is not None else cellprob.shape
                mask = np.zeros(shape, np.uint16)
                p = np.zeros((len(shape), *shape), np.uint16)
                return mask, p

        # calculate masks
        mask = get_masks(p, iscell=cp_mask)
        # mask = get_masks_v2(p, iscell=cp_mask)
        # mask = get_masks_watershed(p, iscell=cp_mask)
        
        # flow thresholding factored out of get_masks
        if mask.max() > 0 and flow_threshold is not None and flow_threshold > 0:
            # make sure labels are unique at output of get_masks
            mask = remove_bad_flow_masks(
                mask, dP, threshold=flow_threshold, use_gpu=use_gpu, device=device
            )
    else:  # nothing to compute, just make it compatible
        shape = resize if resize is not None else cellprob.shape
        mask = np.zeros(shape, np.uint16)
        p = np.zeros((len(shape), *shape), np.uint16)
        if return_inds:
            return mask, p, None
        return mask, p
    
    mask = fill_holes_and_remove_small_masks(mask, min_size=min_size)
    if return_inds:
        return mask, p, inds
    return mask, p



def fill_holes_and_remove_small_masks(masks, min_size=15):
    """ Fills holes in masks (2D/3D) and discards masks smaller than min_size.

    This function fills holes in each mask using scipy.ndimage.morphology.binary_fill_holes.
    It also removes masks that are smaller than the specified min_size.

    Parameters:
    masks (ndarray): Int, 2D or 3D array of labelled masks.
        0 represents no mask, while positive integers represent mask labels.
        The size can be [Ly x Lx] or [Lz x Ly x Lx].
    min_size (int, optional): Minimum number of pixels per mask.
        Masks smaller than min_size will be removed.
        Set to -1 to turn off this functionality. Default is 15.

    Returns:
    ndarray: Int, 2D or 3D array of masks with holes filled and small masks removed.
        0 represents no mask, while positive integers represent mask labels.
        The size is [Ly x Lx] or [Lz x Ly x Lx].
    """

    if masks.ndim > 3 or masks.ndim < 2:
        raise ValueError("masks_to_outlines takes 2D or 3D array, not %dD array" %
                         masks.ndim)

    slices = find_objects(masks)
    j = 0
    for i, slc in enumerate(slices):
        if slc is not None:
            msk = masks[slc] == (i + 1)
            npix = msk.sum()
            if min_size > 0 and npix < min_size:
                masks[slc][msk] = 0
            elif npix > 0:
                if msk.ndim == 3:
                    for k in range(msk.shape[0]):
                        msk[k] = binary_fill_holes(msk[k])
                else:
                    msk = binary_fill_holes(msk)
                masks[slc][msk] = (j + 1)
                j += 1
    return masks

""" # mediar
def _extend_centers_gpu(
    neighbors, centers, isneighbor, Ly, Lx, n_iter=200, device=torch.device("cuda")
):
    if device is not None:
        device = device
    nimg = neighbors.shape[0] // 9
    pt = torch.from_numpy(neighbors).to(device)

    T = torch.zeros((nimg, Ly, Lx), dtype=torch.double, device=device)
    meds = torch.from_numpy(centers.astype(int)).to(device).long()
    isneigh = torch.from_numpy(isneighbor).to(device)
    for i in range(n_iter):
        T[:, meds[:, 0], meds[:, 1]] += 1
        Tneigh = T[:, pt[:, :, 0], pt[:, :, 1]]
        Tneigh *= isneigh
        T[:, pt[0, :, 0], pt[0, :, 1]] = Tneigh.mean(axis=1)
    del meds, isneigh, Tneigh
    T = torch.log(1.0 + T)
    # gradient positions
    grads = T[:, pt[[2, 1, 4, 3], :, 0], pt[[2, 1, 4, 3], :, 1]]
    del pt
    dy = grads[:, 0] - grads[:, 1]
    dx = grads[:, 2] - grads[:, 3]
    del grads
    mu_torch = np.stack((dy.cpu().squeeze(), dx.cpu().squeeze()), axis=-2)
    return mu_torch
"""

@njit("(float64[:], int32[:], int32[:], int32, int32, int32, int32)", nogil=True)
def _extend_centers_cpu(T, y, x, ymed, xmed, Lx, niter):
    """Run diffusion from the center of the mask on the mask pixels.

    Args:
        T (numpy.ndarray): Array of shape (Ly * Lx) where diffusion is run.
        y (numpy.ndarray): Array of y-coordinates of pixels inside the mask.
        x (numpy.ndarray): Array of x-coordinates of pixels inside the mask.
        ymed (int): Center of the mask in the y-coordinate.
        xmed (int): Center of the mask in the x-coordinate.
        Lx (int): Size of the x-dimension of the masks.
        niter (int): Number of iterations to run diffusion.

    Returns:
        numpy.ndarray: Array of shape (Ly * Lx) representing the amount of diffused particles at each pixel.
    """
    for t in range(niter):
        T[ymed * Lx + xmed] += 1
        T[y * Lx +
          x] = 1 / 9. * (T[y * Lx + x] + T[(y - 1) * Lx + x] + T[(y + 1) * Lx + x] +
                         T[y * Lx + x - 1] + T[y * Lx + x + 1] +
                         T[(y - 1) * Lx + x - 1] + T[(y - 1) * Lx + x + 1] +
                         T[(y + 1) * Lx + x - 1] + T[(y + 1) * Lx + x + 1])
    return T

# @line_profiler.profile
def _extend_centers_gpu(neighbors, meds, isneighbor, shape, n_iter=200, 
                        device=torch.device("cpu")):
    """Runs diffusion on GPU to generate flows for training images or quality control.

    Args:
        neighbors (torch.Tensor): 9 x pixels in masks.
        meds (torch.Tensor): Mask centers.
        isneighbor (torch.Tensor): Valid neighbor boolean 9 x pixels.
        shape (tuple): Shape of the tensor.
        n_iter (int, optional): Number of iterations. Defaults to 200.
        device (torch.device, optional): Device to run the computation on. Defaults to torch.device("cpu").

    Returns:
        torch.Tensor: Generated flows.

    """
    if torch.prod(torch.tensor(shape)) > 4e7:
        T = torch.zeros(shape, dtype=torch.float, device=device)
    else:
        T = torch.zeros(shape, dtype=torch.double, device=device)

    for i in range(n_iter):
        T[tuple(meds.T)] += 1
        Tneigh = T[tuple(neighbors)]
        Tneigh *= isneighbor
        T[tuple(neighbors[:, 0])] = Tneigh.mean(axis=0)
    del meds, isneighbor, Tneigh

    if T.ndim == 2:
        grads = T[neighbors[0, [2, 1, 4, 3]], neighbors[1, [2, 1, 4, 3]]]
        del neighbors
        dy = grads[0] - grads[1]
        dx = grads[2] - grads[3]
        del grads
        mu_torch = np.stack((dy.cpu().squeeze(0), dx.cpu().squeeze(0)), axis=-2)
    else:
        grads = T[tuple(neighbors[:, 1:])]
        del neighbors
        dz = grads[0] - grads[1]
        dy = grads[2] - grads[3]
        dx = grads[4] - grads[5]
        del grads
        mu_torch = np.stack(
            (dz.cpu().squeeze(0), dy.cpu().squeeze(0), dx.cpu().squeeze(0)), axis=-2)
    return mu_torch


def _extend_centers_cuda(neighbors, meds, isneighbor, shape, n_iter=200, 
                        device=torch.device("cpu")):
    from m2f_cuda import run_iterations
    if device is None:
        device = torch.device("cuda")

    T = torch.zeros(shape, dtype=torch.double, device=device) # [X+1, Y+1]

    neighbors = neighbors.to(torch.int32).contiguous()
    meds = meds.to(torch.int32).contiguous()
    isneighbor = isneighbor.to(torch.bool).contiguous()
    run_iterations(T, meds, neighbors, isneighbor, n_iter)
    del meds, isneighbor

    grads = T[neighbors[0, [2, 1, 4, 3]], neighbors[1, [2, 1, 4, 3]]]
    del neighbors
    dy = grads[0] - grads[1]
    dx = grads[2] - grads[3]
    del grads
    mu_torch = np.stack((dy.cpu().squeeze(0), dx.cpu().squeeze(0)), axis=-2)
    return mu_torch

def diameters(masks):
    _, counts = np.unique(np.int32(masks), return_counts=True)
    counts = counts[1:]
    md = np.median(counts ** 0.5)
    if np.isnan(md):
        md = 0
    md /= (np.pi ** 0.5) / 2
    return md, counts ** 0.5

""" # mediar
def masks_to_flows_gpu(masks, device=None):
    if device is None:
        device = torch.device("cuda")

    Ly0, Lx0 = masks.shape
    Ly, Lx = Ly0 + 2, Lx0 + 2

    masks_padded = np.zeros((Ly, Lx), np.int64)
    masks_padded[1:-1, 1:-1] = masks

    # get mask pixel neighbors
    y, x = np.nonzero(masks_padded)
    neighborsY = np.stack((y, y - 1, y + 1, y, y, y - 1, y - 1, y + 1, y + 1), axis=0)
    neighborsX = np.stack((x, x, x, x - 1, x + 1, x - 1, x + 1, x - 1, x + 1), axis=0)
    neighbors = np.stack((neighborsY, neighborsX), axis=-1)

    # get mask centers
    slices = find_objects(masks)

    centers = np.zeros((masks.max(), 2), "int")
    for i, si in enumerate(slices):
        if si is not None:
            sr, sc = si

            ly, lx = sr.stop - sr.start + 1, sc.stop - sc.start + 1
            yi, xi = np.nonzero(masks[sr, sc] == (i + 1))
            yi = yi.astype(np.int32) + 1  # add padding
            xi = xi.astype(np.int32) + 1  # add padding
            ymed = np.median(yi)
            xmed = np.median(xi)
            imin = np.argmin((xi - xmed) ** 2 + (yi - ymed) ** 2)
            xmed = xi[imin]
            ymed = yi[imin]
            centers[i, 0] = ymed + sr.start
            centers[i, 1] = xmed + sc.start

    # get neighbor validator (not all neighbors are in same mask)
    neighbor_masks = masks_padded[neighbors[:, :, 0], neighbors[:, :, 1]]
    isneighbor = neighbor_masks == neighbor_masks[0]
    ext = np.array(
        [[sr.stop - sr.start + 1, sc.stop - sc.start + 1] for sr, sc in slices]
    )
    n_iter = 2 * (ext.sum(axis=1)).max()
    # run diffusion
    mu = _extend_centers_gpu(
        neighbors, centers, isneighbor, Ly, Lx, n_iter=n_iter, device=device
    )

    # normalize
    mu /= 1e-20 + (mu ** 2).sum(axis=0) ** 0.5

    # put into original image
    mu0 = np.zeros((2, Ly0, Lx0))
    mu0[:, y - 1, x - 1] = mu
    mu_c = np.zeros_like(mu0)
    return mu0, mu_c
"""

@njit(nogil=True)
def get_centers(masks, slices):
    """
    Get the centers of the masks and their extents.

    Args:
        masks (ndarray): The labeled masks.
        slices (ndarray): The slices of the masks.

    Returns:
        tuple containing
            - centers (ndarray): The centers of the masks.
            - ext (ndarray): The extents of the masks.
    """
    centers = np.zeros((len(slices), 2), "int32")
    ext = np.zeros((len(slices),), "int32")
    for p in prange(len(slices)):
        si = slices[p]
        i = si[0]
        sr, sc = si[1:3], si[3:5]
        # find center in slice around mask
        yi, xi = np.nonzero(masks[sr[0]:sr[-1], sc[0]:sc[-1]] == (i + 1))
        ymed = yi.mean()
        xmed = xi.mean()
        # center is closest point to (ymed, xmed) within mask
        imin = ((xi - xmed)**2 + (yi - ymed)**2).argmin()
        ymed = yi[imin] + sr[0]
        xmed = xi[imin] + sc[0]
        centers[p] = np.array([ymed, xmed])
        ext[p] = (sr[-1] - sr[0]) + (sc[-1] - sc[0]) + 2
    return centers, ext

def masks_to_flows_gpu(masks, device=torch.device("cuda"), niter=None):
    if device is None:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('mps') if torch.backends.mps.is_available() else None
    # time0 = time.time()
    Ly0, Lx0 = masks.shape
    Ly, Lx = Ly0 + 2, Lx0 + 2
    
    masks_padded = torch.from_numpy(masks.astype("int64")).to(device)
    # time001 = time.time()
    masks_padded = F.pad(masks_padded, (1, 1, 1, 1))
    shape = masks_padded.shape
    # time01 = time.time()
    ### get mask pixel neighbors
    y, x = torch.nonzero(masks_padded, as_tuple=True)
    y = y.int()
    x = x.int()
    neighbors = torch.zeros((2, 9, y.shape[0]), dtype=torch.int, device=device)
    yxi = [[0, -1, 1, 0, 0, -1, -1, 1, 1], [0, 0, 0, -1, 1, -1, 1, -1, 1]]
    for i in range(9):
        neighbors[0, i] = y + yxi[0][i]
        neighbors[1, i] = x + yxi[1][i]
    # time02 = time.time()
    isneighbor = torch.ones((9, y.shape[0]), dtype=torch.bool, device=device)
    m0 = masks_padded[neighbors[0, 0], neighbors[1, 0]]
    for i in range(1, 9):
        isneighbor[i] = masks_padded[neighbors[0, i], neighbors[1, i]] == m0
    del m0, masks_padded
    
    ### get center-of-mass within cell
    # time1 = time.time()
    slices = find_objects(masks)
    # turn slices into array
    # time2 = time.time()
    slices = np.array([
        np.array([i, si[0].start, si[0].stop, si[1].start, si[1].stop])
        for i, si in enumerate(slices)
        if si is not None
    ])
    centers, ext = get_centers(masks, slices)
    meds_p = torch.from_numpy(centers).to(device).long()
    meds_p += 1  # for padding

    ### run diffusion
    n_iter = 2 * ext.max() if niter is None else niter
    # mu = _extend_centers_gpu(neighbors, meds_p, isneighbor, shape, n_iter=n_iter,
    #                          device=device)
    # time3 = time.time()
    mu = _extend_centers_cuda(neighbors, meds_p, isneighbor, shape, n_iter=n_iter,
                             device=device)
    # time4 = time.time()
    mu = mu.astype("float64")

    # new normalization
    mu /= (1e-60 + (mu**2).sum(axis=0)**0.5)

    # put into original image
    mu0 = np.zeros((2, Ly0, Lx0))
    mu0[:, y.cpu().numpy() - 1, x.cpu().numpy() - 1] = mu
    # time5 = time.time()
    # logger.info(f"time0-001:{time001 - time0:.4f}, time001-01:{time01 - time001:.4f}, time01-02:{time02 - time01:.4f}, before find_objects:{time1 - time02:.4f}, find_objects:{time2 - time1:.4f}, ob to extend:{time3 - time2:.4f}, extend:{time4 - time3:.4f}, after extend:{time5 - time4:.4f}")
    return mu0, meds_p.cpu().numpy() - 1
"""

def masks_to_flows_gpu(masks, niter=None):
    device = masks.device
    
    time0 = time.time()
    Ly0, Lx0 = masks.shape
    Ly, Lx = Ly0 + 2, Lx0 + 2
    
    masks_padded = masks.clone()
    time001 = time.time()
    masks_padded = F.pad(masks_padded, (1, 1, 1, 1))
    shape = masks_padded.shape
    time01 = time.time()
    ### get mask pixel neighbors
    y, x = torch.nonzero(masks_padded, as_tuple=True)
    y = y.int()
    x = x.int()
    neighbors = torch.zeros((2, 9, y.shape[0]), dtype=torch.int, device=device)
    yxi = [[0, -1, 1, 0, 0, -1, -1, 1, 1], [0, 0, 0, -1, 1, -1, 1, -1, 1]]
    for i in range(9):
        neighbors[0, i] = y + yxi[0][i]
        neighbors[1, i] = x + yxi[1][i]
    time02 = time.time()
    isneighbor = torch.ones((9, y.shape[0]), dtype=torch.bool, device=device)
    m0 = masks_padded[neighbors[0, 0], neighbors[1, 0]]
    for i in range(1, 9):
        isneighbor[i] = masks_padded[neighbors[0, i], neighbors[1, i]] == m0
    del m0, masks_padded
    
    ### get center-of-mass within cell
    time1 = time.time()
    masks_cpu = masks.cpu().long().numpy()
    slices = find_objects(masks_cpu)
    # turn slices into array
    time2 = time.time()
    slices = np.array([
        np.array([i, si[0].start, si[0].stop, si[1].start, si[1].stop])
        for i, si in enumerate(slices)
        if si is not None
    ])
    centers, ext = get_centers(masks_cpu, slices)
    meds_p = torch.from_numpy(centers).to(device).long()
    meds_p += 1  # for padding

    ### run diffusion
    n_iter = 2 * ext.max() if niter is None else niter
    # mu = _extend_centers_gpu(neighbors, meds_p, isneighbor, shape, n_iter=n_iter,
    #                          device=device)
    time3 = time.time()
    mu = _extend_centers_cuda(neighbors, meds_p, isneighbor, shape, n_iter=n_iter,
                             device=device)
    time4 = time.time()
    mu = mu.astype("float64")

    # new normalization
    mu /= (1e-60 + (mu**2).sum(axis=0)**0.5)

    # put into original image
    mu0 = np.zeros((2, Ly0, Lx0))
    mu0[:, y.cpu().numpy() - 1, x.cpu().numpy() - 1] = mu
    time5 = time.time()
    logger.info(f"time0-001:{time001 - time0:.4f}, time001-01:{time01 - time001:.4f}, time01-02:{time02 - time01:.4f}, before find_objects:{time1 - time02:.4f}, find_objects:{time2 - time1:.4f}, ob to extend:{time3 - time2:.4f}, extend:{time4 - time3:.4f}, after extend:{time5 - time4:.4f}")
    return mu0, meds_p.cpu().numpy() - 1
"""

#from cellpose.dynamics import masks_to_flows_cpu

def masks_to_flows_cpu(masks, niter=None):
    """Convert masks to flows using diffusion from center pixel.

    Center of masks where diffusion starts is defined to be the closest pixel to the mean of all pixels that is inside the mask.
    Result of diffusion is converted into flows by computing the gradients of the diffusion density map.

    Args:
        masks (int, 2D or 3D array): Labelled masks 0=NO masks; 1,2,...=mask labels

    Returns:
        tuple containing
            - mu (float, 3D or 4D array): Flows in Y = mu[-2], flows in X = mu[-1].
                If masks are 3D, flows in Z = mu[0].
            - meds (float, 2D or 3D array): cell centers
    """
    Ly, Lx = masks.shape
    mu = np.zeros((2, Ly, Lx), np.float64)

    slices = find_objects(masks)
    meds = []
    for i in prange(len(slices)):
        si = slices[i]
        if si is not None:
            sr, sc = si
            ly, lx = sr.stop - sr.start + 2, sc.stop - sc.start + 2
            ### get center-of-mass within cell
            y, x = np.nonzero(masks[sr, sc] == (i + 1))
            y = y.astype(np.int32) + 1
            x = x.astype(np.int32) + 1
            ymed = y.mean()
            xmed = x.mean()
            imin = ((x - xmed)**2 + (y - ymed)**2).argmin()
            xmed = x[imin]
            ymed = y[imin]

            n_iter = 2 * np.int32(ly + lx) if niter is None else niter
            T = np.zeros((ly) * (lx), np.float64)
            T = _extend_centers_cpu(T, y, x, ymed, xmed, np.int32(lx), np.int32(n_iter))
            dy = T[(y + 1) * lx + x] - T[(y - 1) * lx + x]
            dx = T[y * lx + x + 1] - T[y * lx + x - 1]
            mu[:, sr.start + y - 1, sc.start + x - 1] = np.stack((dy, dx))
            meds.append([ymed - 1, xmed - 1])

    # new normalization
    mu /= (1e-60 + (mu**2).sum(axis=0)**0.5)

    return mu, meds

def masks_to_flows(masks, use_gpu=False, device=None):
    if masks.max() == 0 or (masks != 0).sum() == 1:
        # dynamics_logger.warning('empty masks!')
        if isinstance(masks, torch.Tensor):
            shape = tuple(masks.shape)
        else:
            shape = masks.shape
        return torch.zeros((2, *shape), dtype=torch.float32)

    if use_gpu:
        mu, mu_c = masks_to_flows_gpu(masks)
    else:
        mu, mu_c = masks_to_flows_cpu(masks)

    return mu

def steps2D_interp(p, dP, niter, use_gpu=False, device=None):
    shape = dP.shape[1:]
    if use_gpu:
        if device is None:
            device = torch_GPU
        shape = (
            np.array(shape)[[1, 0]].astype("float") - 1
        )  # Y and X dimensions (dP is 2.Ly.Lx), flipped X-1, Y-1
        pt = (
            torch.from_numpy(p[[1, 0]].T).float().to(device).unsqueeze(0).unsqueeze(0)
        )  # p is n_points by 2, so pt is [1 1 2 n_points]
        im = (
            torch.from_numpy(dP[[1, 0]]).float().to(device).unsqueeze(0)
        )  # covert flow numpy array to tensor on GPU, add dimension
        # normalize pt between  0 and  1, normalize the flow
        for k in range(2):
            im[:, k, :, :] *= 2.0 / shape[k]
            pt[:, :, :, k] /= shape[k]

        # normalize to between -1 and 1
        pt = pt * 2 - 1

        # here is where the stepping happens
        for t in range(niter):
            # align_corners default is False, just added to suppress warning
            dPt = grid_sample(im, pt, mode='bicubic', align_corners=False)
            #dPt = dPt + (torch.rand_like(dPt) - 0.5) * 1e-3 

            for k in range(2):  # clamp the final pixel locations
                pt[:, :, :, k] = torch.clamp(
                    pt[:, :, :, k] + dPt[:, k, :, :], -1.0, 1.0
                )

        # undo the normalization from before, reverse order of operations
        pt = (pt + 1) * 0.5
        for k in range(2):
            pt[:, :, :, k] *= shape[k]

        p = pt[:, :, :, [1, 0]].cpu().numpy().squeeze().T
        return p

    else:
        dPt = np.zeros(p.shape, np.float32)

        for t in range(niter):
            map_coordinates(dP.astype(np.float32), p[0], p[1], dPt)
            for k in range(len(p)):
                p[k] = np.minimum(shape[k] - 1, np.maximum(0, p[k] + dPt[k]))
        return p


@njit([
    "(int16[:,:,:], float32[:], float32[:], float32[:,:])",
    "(float32[:,:,:], float32[:], float32[:], float32[:,:])"
], cache=True)
def map_coordinates(I, yc, xc, Y):
    """
    Bilinear interpolation of image "I" in-place with y-coordinates yc and x-coordinates xc to Y.
    
    Args:
        I (numpy.ndarray): Input image of shape (C, Ly, Lx).
        yc (numpy.ndarray): New y-coordinates.
        xc (numpy.ndarray): New x-coordinates.
        Y (numpy.ndarray): Output array of shape (C, ni).
    
    Returns:
        None
    """
    C, Ly, Lx = I.shape
    yc_floor = yc.astype(np.int32)
    xc_floor = xc.astype(np.int32)
    yc = yc - yc_floor
    xc = xc - xc_floor
    for i in range(yc_floor.shape[0]):
        yf = min(Ly - 1, max(0, yc_floor[i]))
        xf = min(Lx - 1, max(0, xc_floor[i]))
        yf1 = min(Ly - 1, yf + 1)
        xf1 = min(Lx - 1, xf + 1)
        y = yc[i]
        x = xc[i]
        for c in range(C):
            Y[c, i] = (np.float32(I[c, yf, xf]) * (1 - y) * (1 - x) +
                       np.float32(I[c, yf, xf1]) * (1 - y) * x +
                       np.float32(I[c, yf1, xf]) * y * (1 - x) +
                       np.float32(I[c, yf1, xf1]) * y * x)

def follow_flows(dP, mask=None, niter=200, interp=True, use_gpu=True, device=None):
    shape = np.array(dP.shape[1:]).astype(np.int32)
    niter = np.uint32(niter)

    p = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    p = np.array(p).astype(np.float32)

    #inds = np.array(np.nonzero(np.abs(dP[0]) > 1e-3)).astype(np.int32).T
    if mask is None:
        inds = np.array(np.nonzero(np.abs(dP[0] **2 + dP[1] **2) > 1e-3)).astype(np.int32).T
    else:
        inds = np.array(np.nonzero(mask)).astype(np.int32).T

    if inds.ndim < 2 or inds.shape[0] < 5:
        return p, None

    if not interp:
        assert print("woo")
    else:
        p_interp = steps2D_interp(
            p[:, inds[:, 0], inds[:, 1]], dP, niter, use_gpu=use_gpu, device=device
        )
        p[:, inds[:, 0], inds[:, 1]] = p_interp

    return p, inds


def flow_error(maski, dP_net, use_gpu=False, device=None):
    if dP_net.shape[1:] != maski.shape:
        print("ERROR: net flow is not same size as predicted masks")
        return

    # flows predicted from estimated masks
    dP_masks = masks_to_flows(maski, use_gpu=use_gpu, device=device)
    # difference between predicted flows vs mask flows
    flow_errors = np.zeros(maski.max())
    for i in range(dP_masks.shape[0]):
        flow_errors += mean(
            (dP_masks[i] - dP_net[i] / 5.0) ** 2,
            maski,
            index=np.arange(1, maski.max() + 1),
        )

    return flow_errors, dP_masks


def remove_bad_flow_masks(masks, flows, threshold=0.4, use_gpu=False, device=None):
    merrors, _ = flow_error(masks, flows, use_gpu, device)
    badi = 1 + (merrors > threshold).nonzero()[0]
    masks[np.isin(masks, badi)] = 0
    return masks


def get_masks(p, iscell=None, rpad=20):
    pflows = []
    edges = []
    shape0 = p.shape[1:]
    dims = len(p)

    for i in range(dims):
        pf = p[i].flatten().astype("float32").astype("int32")
        pf = np.clip(pf, -rpad, shape0[i] + rpad - 1)
        pflows.append(pf)
        edges.append(np.arange(-0.5 - rpad, shape0[i] + 0.5 + rpad, 1))

    h, _ = np.histogramdd(tuple(pflows), bins=edges)
    hmax = h.copy()
    for i in range(dims):
        hmax = maximum_filter1d(hmax, 5, axis=i)

    seeds = np.nonzero(np.logical_and(h - hmax > -1e-6, h > 10))
    Nmax = h[seeds]
    isort = np.argsort(Nmax)[::-1]
    for s in seeds:
        s = s[isort]

    pix = list(np.array(seeds).T)
    # pidx = [[y1,x1], [y2,x2], ..., [yN,xN]]
    shape = h.shape
    if dims == 3:
        expand = np.nonzero(np.ones((3, 3, 3)))
    else:
        expand = np.nonzero(np.ones((3, 3)))
    # expand ([0,1,2, 0,1,2, 0,1,2] [0, 0, 0, 1, 1, 1, 2, 2, 2])
   
    for e in expand:  # no use?
        e = np.expand_dims(e, 1)
    # expand[0] = ([[0],[1],[2]], [[0],[1],[2]], [[0],[1],[2]])
    # expand[1] = ([[0],[0],[0]], [[1],[1],[1]], [[2],[2],[2]])

    for iter in range(5):
        for k in range(len(pix)):
            if iter == 0:
                pix[k] = list(pix[k])
            newpix = []
            iin = []
            for i, e in enumerate(expand):
                epix = e[:, np.newaxis] + np.expand_dims(pix[k][i], 0) - 1
                epix = epix.flatten()
                iin.append(np.logical_and(epix >= 0, epix < shape[i]))
                newpix.append(epix)
            iin = np.all(tuple(iin), axis=0)
            for p in newpix: # no use?
                p = p[iin]
            newpix = tuple(newpix)
            igood = h[newpix] > 2
            for i in range(dims):
                pix[k][i] = newpix[i][igood]
            if iter == 4:
                pix[k] = tuple(pix[k])

    M = np.zeros(h.shape, np.uint32)
    for k in range(len(pix)):
        M[pix[k]] = 1 + k

    for i in range(dims):
        pflows[i] = pflows[i] + rpad
        np.clip(pflows[i], 0, M.shape[i] - 1, out=pflows[i])
    M0 = M[tuple(pflows)]

    # remove big masks
    uniq, counts = fastremap.unique(M0, return_counts=True)
    big = np.prod(shape0) * 0.9
    bigc = uniq[counts > big]
    if len(bigc) > 0 and (len(bigc) > 1 or bigc[0] != 0):
        M0 = fastremap.mask(M0, bigc)
    fastremap.renumber(M0, in_place=True)  # convenient to guarantee non-skipped labels
    M0 = np.reshape(M0, shape0)
    return M0

def resize_and_compute_masks(dP, cellprob, p=None, niter=200, cellprob_threshold=0.0,
                             flow_threshold=0.4, interp=True, do_3D=False, min_size=15,
                             resize=None, device=None, return_inds=False):
    """Compute masks using dynamics from dP and cellprob, and resizes masks if resize is not None.

    Args:
        dP (numpy.ndarray): The dynamics flow field array.
        cellprob (numpy.ndarray): The cell probability array.
        p (numpy.ndarray, optional): The pixels on which to run dynamics. Defaults to None
        niter (int, optional): The number of iterations for mask computation. Defaults to 200.
        cellprob_threshold (float, optional): The threshold for cell probability. Defaults to 0.0.
        flow_threshold (float, optional): The threshold for quality control metrics. Defaults to 0.4.
        interp (bool, optional): Whether to interpolate during dynamics computation. Defaults to True.
        do_3D (bool, optional): Whether to perform mask computation in 3D. Defaults to False.
        min_size (int, optional): The minimum size of the masks. Defaults to 15.
        resize (tuple, optional): The desired size for resizing the masks. Defaults to None.
        device (str, optional): The torch device to use for computation. Defaults to None.

    Returns:
        tuple: A tuple containing the computed masks and the final pixel locations.
    """
    dynamics_out = compute_masks(dP, cellprob, p=p, niter=niter,
                                 cellprob_threshold=cellprob_threshold,
                                 flow_threshold=flow_threshold, interp=interp,
                                 use_gpu=True if device.type == 'cuda' else False,
                                 min_size=min_size, device=device, return_inds=return_inds)
    mask, p, inds = dynamics_out if return_inds else (*dynamics_out, None)

    if resize is not None:
        mask = transforms.resize_image(mask, resize[0], resize[1],
                                       interpolation=cv2.INTER_NEAREST)
        p = np.array([
            transforms.resize_image(pi, resize[0], resize[1],
                                    interpolation=cv2.INTER_NEAREST) for pi in p
        ])
        if return_inds and inds is not None:
            orig_shape = mask.shape
            scale_y = resize[0] / orig_shape[0]
            scale_x = resize[1] / orig_shape[1]
            inds = np.round(
                inds.astype(np.float32) * np.array([scale_y, scale_x], dtype=np.float32)
            ).astype(np.int32)
            inds[:, 0] = np.clip(inds[:, 0], 0, resize[0] - 1)
            inds[:, 1] = np.clip(inds[:, 1], 0, resize[1] - 1)

    if return_inds:
        return mask, p, inds
    return mask, p


def angle_bins_to_flow(angle_bins, num_bins=8, magnitude=1.0, onehot=True):
    """
    Args:
        angle_bins: 
        num_bins: Number of angle bins
        magnitude: Flow magnitude to use (default 1.0, or can be a 2D array of shape (height, width))
    
    Returns:
        flow: np.ndarray of shape (2, height, width) representing the reconstructed flow field
    """
    _, height, width = angle_bins.shape
    flow = np.zeros((2, height, width), dtype=np.float32)
    
    if onehot:
        # First num_bins channels contain bin membership
        bin_activations = angle_bins[:num_bins+1]
        valid_mask = np.argmax(bin_activations, axis=0) > 0
        # Find the most likely bin for each pixel
        bin_indices = np.argmax(bin_activations, axis=0) 
        angle_offsets = angle_bins[num_bins+1:2*num_bins+1]
    else:
        valid_mask = angle_bins[0] > 0
        bin_indices = angle_bins[0] - 1 
        angle_offsets = angle_bins[1:]

    
    # Calculate bin centers
    bin_size = 2*np.pi / num_bins
    bin_centers = np.arange(num_bins) * bin_size + bin_size/2
    
    # Reconstruct the angle for each pixel
    angle = np.zeros((height, width), dtype=np.float32)
    
    for i in range(num_bins):
        bin_mask = (bin_indices == (i+1)) & valid_mask
        if np.any(bin_mask):
            # Get the bin center
            center_angle = bin_centers[i]
            # Get the normalized offset
            offset = angle_offsets[i][bin_mask]
            # Convert offset back to radians
            angle_offset = offset * bin_size
            # Compute the final angle
            reconstructed_angle = center_angle + angle_offset
            # Ensure angle is in [0, 2π]
            reconstructed_angle = (reconstructed_angle + 2*np.pi) % (2*np.pi)
            angle[bin_mask] = reconstructed_angle
    
    # Convert angle to flow components
    if isinstance(magnitude, (int, float)):
        # Use uniform magnitude
        mag = np.ones((height, width), dtype=np.float32) * magnitude
    else:
        # Use provided magnitude map
        mag = magnitude
        
    # Apply magnitude only to valid pixels
    mag = mag * valid_mask
    
    # Convert polar (magnitude, angle) to cartesian (fx, fy)
    flow[0] = mag * np.cos(angle)  # fx
    flow[1] = mag * np.sin(angle)  # fy
    
    return flow


def batched_angle_bins_to_flow(angle_bins, num_bins=8, magnitude=1.0, onehot=True):
    """
    Args:
        angle_bins: 
        num_bins: Number of angle bins
        magnitude: Flow magnitude to use (default 1.0, or can be a 2D array of shape (height, width))
    
    Returns:
        flow: np.ndarray of shape (2, height, width) representing the reconstructed flow field
    """
    B, _, height, width = angle_bins.shape
    flow = np.zeros((B, 2, height, width), dtype=np.float32)
    
    if onehot:
        # First num_bins channels contain bin membership
        bin_activations = angle_bins[:, :num_bins+1]
        bin_indices = np.argmax(bin_activations, axis=1) 
        valid_mask = bin_indices > 0
        angle_offsets = angle_bins[:, num_bins+1:2*num_bins+1]
    else:
        valid_mask = angle_bins[:, 0] > 0
        bin_indices = angle_bins[:, 0] - 1 
        angle_offsets = angle_bins[:, 1:]

    
    # Calculate bin centers
    bin_size = 2*np.pi / num_bins
    bin_centers = np.arange(num_bins) * bin_size + bin_size/2
    
    # Reconstruct the angle for each pixel
    angle = np.zeros((B, height, width), dtype=np.float32)
    
    for i in range(num_bins):
        bin_mask = (bin_indices == (i+1)) & valid_mask
        if np.any(bin_mask):
            # Get the bin center
            center_angle = bin_centers[i]
            # Get the normalized offset
            offset = angle_offsets[:, i][bin_mask]
            # Convert offset back to radians
            angle_offset = offset * bin_size
            # Compute the final angle
            reconstructed_angle = center_angle + angle_offset
            # Ensure angle is in [0, 2π]
            reconstructed_angle = (reconstructed_angle + 2*np.pi) % (2*np.pi)
            angle[bin_mask] = reconstructed_angle
    
    # Convert angle to flow components
    if isinstance(magnitude, (int, float)):
        # Use uniform magnitude
        mag = np.ones((B, height, width), dtype=np.float32) * magnitude
    else:
        # Use provided magnitude map
        mag = magnitude
        
    # Apply magnitude only to valid pixels
    mag = mag * valid_mask
    
    # Convert polar (magnitude, angle) to cartesian (fx, fy)
    flow[:, 0] = mag * np.cos(angle)  # fx
    flow[:, 1] = mag * np.sin(angle)  # fy
    
    return flow