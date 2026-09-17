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
from m2f_cuda import run_iterations
#from m2f2 import run_iterations
torch_GPU = torch.device("cuda")
torch_CPU = torch.device("cpu")


def labels_to_flows_omnipose(labels, use_gpu=False, device=None, redo_flows=False):
    pass