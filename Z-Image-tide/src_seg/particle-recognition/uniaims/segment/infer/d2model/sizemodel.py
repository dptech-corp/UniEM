import numpy as np
import torch
from .registry import register_model
from .utils import configurable
import fastremap

def get_seg_diameters(mask):
    """
    Calculate the diameters of the objects in the given masks.

    Parameters:
    masks (ndarray): masks (0=no cells, 1=first cell, 2=second cell,...)

    """
    uniq, counts = fastremap.unique(mask.astype("int32"), return_counts=True)
    uniq = uniq[1:]
    counts = counts[1:]
    md = np.median(counts**0.5)
    if np.isnan(md):
        md = 0
    md /= (np.pi**0.5) / 2
    return md, counts**0.5, uniq

class SizeModel():
    """ 
    Linear regression model for determining the size of objects in image
    used to rescale before input to cp_model.
    Uses styles from cp_model.

    Attributes:
        pretrained_size (str): Path to pretrained size model.
        cp (UnetModel or CellposeModel): Model from which to get styles.
        device (torch device): Device used for model running / training 
            (torch.device("cuda") or torch.device("cpu")), overrides gpu input,
            recommended if you want to use a specific GPU (e.g. torch.device("cuda:1")).
        diam_mean (float): Mean diameter of objects.
        
    Methods:
        eval(self, x, channels=None, channel_axis=None, normalize=True, invert=False,
             augment=False, tile=True, batch_size=8, progress=None, interp=True):
            Use images x to produce style or use style input to predict size of objects in image.

    Raises:
        ValueError: If no pretrained cellpose model is specified, cannot compute size.
    """
    @configurable
    def __init__(self, pretrained_size=None, diam_mean=None, **kwargs):
        super(SizeModel, self).__init__(**kwargs)
        """ 
        Initialize size model.

        Args:
            cp_model (UnetModel or CellposeModel): Model from which to get styles.
            device (torch device, optional): Device used for model running / training 
                (torch.device("cuda") or torch.device("cpu")), overrides gpu input,
                recommended if you want to use a specific GPU (e.g. torch.device("cuda:1")).
            pretrained_size (str): Path to pretrained size model.
        """

        self.pretrained_size = pretrained_size
        self.params = np.load(self.pretrained_size, allow_pickle=True).item()
        self.diam_mean = diam_mean

    @classmethod
    def from_config(cls, cfg):
        pretrained_size = cfg['PRETRAINED_SIZE']
        diam_mean = cfg['DIAM_MEAN']
        return {
            'pretrained_size': pretrained_size,
            'diam_mean': diam_mean
        }
    
    def __call__(self, x, encoder):
        """Use images x to produce style or use style input to predict size of objects in image.

        Object size estimation is done in two steps:
        1. Use a linear regression model to predict size from style in image.
        2. Resize image to predicted size and run CellposeModel to get output masks.
           Take the median object size of the predicted masks as the final predicted size.

        """

        styles = encoder.run_cp(x, return_style=True)

        diams = self._size_estimation(np.array(styles))
        diams1 = diams.copy()
        diams[diams == 0] = self.diam_mean
        diams[np.isnan(diams)] = self.diam_mean

        masks = encoder.run_cp(x, diameters=diams)
        diams = np.array([get_seg_diameters(mask)[0] for mask in masks])

        diams2 = diams.copy()
        diams[diams == 0] = self.diam_mean
        diams[np.isnan(diams)] = self.diam_mean

        if np.isnan(styles[0].sum()):
            print('style is nan:', styles[0].sum(), diams1, diams2, diams)
        return diams

    def _size_estimation(self, style):
        """ linear regression from style to size 
        
            sizes were estimated using "diameters" from square estimates not circles; 
            therefore a conversion factor is included (to be removed)
        
        """
        szest = np.exp(self.params["A"] @ (style - self.params["smean"]).T +
                       np.log(self.diam_mean) + self.params["ymean"])
        szest = np.maximum(5., szest)
        return szest
    
@register_model('cpsz')
def get_cpsz(cfg):
    return SizeModel(cfg['MODEL']['SIZE'])