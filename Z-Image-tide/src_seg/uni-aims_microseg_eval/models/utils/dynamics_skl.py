import torch
from torch.nn.functional import grid_sample
import torch.nn.functional as F
import numpy as np
import fastremap
from concurrent.futures import ThreadPoolExecutor

import cv2
from .cellpose_tools import transforms
from skimage import morphology
from scipy.ndimage import mean, find_objects, binary_fill_holes
from scipy.ndimage.filters import maximum_filter1d
from numba import njit, prange
from m2f_cuda import run_iterations
from skimage.morphology import skeletonize
import heapq

torch_GPU = torch.device("cuda")
torch_CPU = torch.device("cpu")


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
    mask, p, middle_info = compute_masks(dP, cellprob, p=p, niter=niter,
                            cellprob_threshold=cellprob_threshold,
                            flow_threshold=flow_threshold, interp=interp,
                            use_gpu=True if device.type == 'cuda' else False,
                            min_size=min_size, device=device)

    if resize is not None:
        mask = transforms.resize_image(mask, resize[0], resize[1],
                                       interpolation=cv2.INTER_NEAREST)
        p = np.array([
            transforms.resize_image(pi, resize[0], resize[1],
                                    interpolation=cv2.INTER_NEAREST) for pi in p
        ])
    mask = fastremap.renumber(mask, in_place=True)[0]
    return mask, p

def labels_to_flows_skeleton(labels, use_gpu=False, device=None, redo_flows=False):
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
        veci = [
            masks_to_flows_skeleton_gpu(labels[n][0], use_gpu=use_gpu, device=device)[0]
            for n in range(nimg)
        ]
        flows = [
            np.concatenate((labels[n], labels[n] > 0.5, veci[n]), axis=0).astype(
                np.float32
            )
            for n in range(nimg)
        ]

    return np.array(flows)

def masks_to_flows_skeleton_gpu(masks, device=torch.device("cuda"), niter=None, use_gpu=True):
    if device is None:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('mps') if torch.backends.mps.is_available() else None
    Ly0, Lx0 = masks.shape

    skeleton = np.zeros((Ly0, Lx0), dtype=bool)
    
    # find_objects函数可以高效地找到每个标签对象的边界框
    slices = find_objects(masks)
    
    for i, slc in enumerate(slices):
        if slc is None:
            continue
        
        # Crop the mask to the bounding box of the current object.
        # The label for this slice is i + 1.
        label_id = i + 1
        cropped_mask = (masks[slc] == label_id)
        
        # On the smaller cropped mask, compute the skeleton.
        cropped_skeleton = skeletonize(cropped_mask)
        
        # Add the cropped skeleton back to the main skeleton image.
        skeleton[slc] |= cropped_skeleton
    
    masks_padded = torch.from_numpy(masks.astype("int64")).to(device)
    masks_padded = F.pad(masks_padded, (1, 1, 1, 1))
    shape = masks_padded.shape

    # get mask pixel neighbors
    y, x = torch.nonzero(masks_padded, as_tuple=True)
    y = y.int()
    x = x.int()
    neighbors = torch.zeros((2, 9, y.shape[0]), dtype=torch.int, device=device)
    yxi = [[0, -1, 1, 0, 0, -1, -1, 1, 1], [0, 0, 0, -1, 1, -1, 1, -1, 1]]
    for i in range(9):
        neighbors[0, i] = y + yxi[0][i]
        neighbors[1, i] = x + yxi[1][i]

    isneighbor = torch.ones((9, y.shape[0]), dtype=torch.bool, device=device)
    m0 = masks_padded[neighbors[0, 0], neighbors[1, 0]]
    for i in range(1, 9):
        isneighbor[i] = masks_padded[neighbors[0, i], neighbors[1, i]] == m0
    del m0, masks_padded

    # get skeleton points as 'meds'
    yy, xx = np.nonzero(skeleton)
    meds = np.stack((yy, xx), axis=1)
    meds_p = torch.from_numpy(meds).to(device).int().contiguous()
    meds_p += 1  # for padding

    # run diffusion from skeleton points
    n_iter = 200 if niter is None else niter  # adjust as needed
    mu = _extend_centers_cuda(neighbors, meds_p, isneighbor, shape, n_iter=n_iter, device=device)
    mu = mu.astype("float64")

    # normalization
    mu /= (1e-60 + (mu**2).sum(axis=0)**0.5)

    # put into original image
    mu0 = np.zeros((2, Ly0, Lx0))
    mu0[:, y.cpu().numpy() - 1, x.cpu().numpy() - 1] = mu
    return mu0, meds_p.cpu().numpy() - 1

def follow_flows_skeleton(dP, mask=None, niter=200, interp=True, use_gpu=True, device=None):
    shape = np.array(dP.shape[1:]).astype(np.int32)
    niter = np.uint32(niter)

    p = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    p = np.array(p).astype(np.float32)

    if mask is None:
        inds = np.array(np.nonzero(np.abs(dP[0] **2 + dP[1] **2) > 1e-3)).astype(np.int32).T
    else:
        inds = np.array(np.nonzero(mask)).astype(np.int32).T

    if inds.ndim < 2 or inds.shape[0] < 5:
        return p, None

    if interp:
        p_interp = steps2D_interp(p[:, inds[:, 0], inds[:, 1]], dP, niter, use_gpu=use_gpu, device=device)
        p[:, inds[:, 0], inds[:, 1]] = p_interp

    return p, inds

def steps2D_interp(p, dP, niter, use_gpu=False, device=None):
    shape = dP.shape[1:]
    if use_gpu:
        if device is None:
            device = torch_GPU
        shape = (np.array(shape)[[1, 0]].astype("float") - 1)  # Y and X dimensions (dP is 2.Ly.Lx), flipped X-1, Y-1
        pt = (torch.from_numpy(p[[1, 0]].T).float().to(device).unsqueeze(0).unsqueeze(0))  # p is n_points by 2, so pt is [1 1 2 n_points]
        im = (torch.from_numpy(dP[[1, 0]]).float().to(device).unsqueeze(0))  # covert flow numpy array to tensor on GPU, add dimension
        # normalize pt between  0 and  1, normalize the flow
        for k in range(2):
            im[:, k, :, :] *= 2.0 / shape[k]
            pt[:, :, :, k] /= shape[k]

        # normalize to between -1 and 1
        pt = pt * 2 - 1

        # here is where the stepping happens
        for t in range(niter):
            dPt = grid_sample(im, pt, mode='bicubic', align_corners=False)
            for k in range(2):  # clamp the final pixel locations
                pt[:, :, :, k] = torch.clamp(pt[:, :, :, k] + dPt[:, k, :, :], -1.0, 1.0)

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

def _extend_centers_cuda(neighbors, meds, isneighbor, shape, n_iter=200, 
                        device=torch.device("cpu")):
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
        mask, middle_info = get_masks_skeleton(p, dP / 5.0, iscell=cp_mask)
        middle_info['mask_sk'] = mask.copy()
        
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
        return mask, p, {}
    
    mask = fill_holes_and_remove_small_masks(mask, min_size=min_size)
    return mask, p, middle_info#p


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
            #msk = masks[slc] == (i + 1)
            msk = masks[slc] > 0
            npix = msk.sum()
            if min_size > 0 and npix < min_size:
                masks[slc][msk] = 0
            elif npix > 0:
                msk2 = binary_fill_holes(msk)
                
                masks[slc][msk ^ msk2] = (j + 1)
                #tmp[tmp==0] = (j + 1)
                j += 1
    return masks


def flow_error(maski, dP_net, use_gpu=False, device=None):
    if dP_net.shape[1:] != maski.shape:
        print("ERROR: net flow is not same size as predicted masks")
        return

    # flows predicted from estimated masks
    dP_masks, _ = masks_to_flows_skeleton_gpu(maski, use_gpu=use_gpu, device=device)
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


################ get masks #################
from ..utils import helmholtz

class DSU:
    def __init__(self, n):
        self.parent = list(range(n))
    def find(self, i):
        if self.parent[i] != i:
            self.parent[i] = self.find(self.parent[i])
        return self.parent[i]
    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[rj] = ri
            return True
        return False


def group_by_both(
    terrain, flow, sources, h,
    terrain_climb_height=1.5,  # bigger, more merged
    h_min_threshold=3,         # smaller, more merged
    flow_align_threshold=0.80, # smaller, more merged
    iscell=None,
):
    """
    根据地形流动对源点进行分组。

    Args:
        terrain (np.array): HxW的二维数组，代表地形高度。
        sources (list of tuples): 包含(x, y)初始坐标的列表。

    Returns:
        dict: 一个字典，键是组的代表ID，值是属于该组的初始源点索引列表。
    """
    H, W = terrain.shape
    num_sources = len(sources)

    # 1. 初始化
    owner = np.full((H, W), -1, dtype=int)
    dsu = DSU(num_sources + 1)
    if iscell is None:
        iscell = np.ones((H, W), dtype=bool)
    # 优先队列：(height, x, y, source_id)
    # source_id 是源点在原始 sources 列表中的索引
    pq = []
    xy_id = []

    # 定义邻居的相对坐标 (8个方向)
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    for i, (x, y) in enumerate(sources):
        if 0 <= x < H and 0 <= y < W:
            owner[x, y] = i + 1
            heapq.heappush(pq, (terrain[x, y], x, y, i + 1))
            #xy_id.append((x, y, i + 1))


    # 2. 主循环 - 扩散
    while pq:
        height, x, y, source_id = heapq.heappop(pq)
        
        current_root = dsu.find(source_id)

        for dx, dy in neighbors:
            nx, ny = x + dx, y + dy
            if 0 <= nx < H and 0 <= ny < W and iscell[nx, ny]:
                neighbor_owner = owner[nx, ny]
                f = flow[:, nx, ny]
                
                if neighbor_owner == -1: # 情况A: 未访问
                    owner[nx, ny] = current_root
                    norm_factor = (dx ** 2 + dy ** 2) ** (1/2)
                    if (terrain[nx, ny] - height) / norm_factor <= terrain_climb_height \
                        or h[max(0, nx-1), max(0, ny-1)] >= h_min_threshold \
                        or (f[0] * dx + f[1] * dy) / norm_factor / max(5, (f[0] ** 2 + f[1] ** 2) ** (1/2) + 1e-6) <= - flow_align_threshold \
                        or (f[0] ** 2 + f[1] ** 2) ** (1/2) <  -1e-3:
                        heapq.heappush(pq, (terrain[nx, ny], nx, ny, source_id))
                    #xy_id.append((nx, ny, source_id))
                else: # 情况B: 已被占据
                    neighbor_root = dsu.find(neighbor_owner)
                    if current_root != neighbor_root:
                        dsu.union(current_root, neighbor_root)

    # 3. 生成最终分组结果
    groups = {}
    for i in range(num_sources+1):
        root = dsu.find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(i)
        
    return groups, owner, xy_id

def get_interest_point(points, rpad=0, shape=None):
    dims = points.shape[1]
    if shape is None:
        edges = []
        for i in range(dims):
            edges.append(np.arange(-0.5 - rpad, points[:, i].max() + 0.5 + rpad, 1))
        h, _ = np.histogramdd(tuple(points.T), bins=edges)
    else:
        bins = [shape[i] + 2 * rpad for i in range(dims)]
        ranges = [(0 - rpad, shape[i] + rpad) for i in range(dims)]
        h, _ = np.histogramdd(tuple(points.T), bins=bins, range=ranges)

    hmax = h.copy()
    for i in range(dims):
        hmax = maximum_filter1d(hmax, 5, axis=i)

    seeds = np.nonzero(np.logical_and(h - hmax > -1e-6, h > 10))
    return seeds, h

def get_masks_skeleton(p, flow, iscell=None, rpad=0):
    """flow has already divided by 5.0"""
    pp = p.reshape(2, -1).transpose(1, 0)
    shape0 = p.shape[1:]
    i_p, h = get_interest_point(pp, rpad=rpad, shape=shape0)
    #source = np.array([i_p[0], i_p[1]])
    offset = int(np.floor(rpad + 0.5))
    h = h[offset : offset + shape0[0], offset : offset + shape0[1]]
    adjusted_i = i_p[0] - offset
    adjusted_j = i_p[1] - offset
    valid_mask = (adjusted_i >= 0) & (adjusted_i < shape0[0]) & (adjusted_j >= 0) & (adjusted_j < shape0[1])
    adjusted_i = adjusted_i[valid_mask]
    adjusted_j = adjusted_j[valid_mask]
    source = np.array([adjusted_i, adjusted_j])
    
    phi, div, curl, V_compressive = helmholtz.fft_integral(flow)
    groups, owner, xy_id = group_by_both(-phi, flow, source.T, h, iscell=iscell)
    owner += owner < 0
    indexing = np.zeros((owner.max() + 2), dtype=np.int32)
    for g in groups.keys():
        for i in groups[g]:
            indexing[i] = g
        
    xy = (pp).T.astype(np.int32)
    M0 = indexing[owner[xy[0], xy[1]]] # merge source
    M0_middle = M0.copy().reshape(*p.shape[1:])
    #M0 = owner[xy[0], xy[1]]  # single source
    M0, _ = fastremap.renumber(M0)
    M0 = M0.reshape(*p.shape[1:])
    return M0, {'h':h, 'phi':phi, 'div':div, 'owner':owner, 'groups':groups, 'indexing':indexing, 'M0_middle':M0_middle}