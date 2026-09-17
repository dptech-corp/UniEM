import numpy as np
from detectron2.data import transforms as T
from detectron2.data.transforms import FixedSizeCrop
from datasets.utils.datautils import get_masks_around_random_diameter, get_masks_around_median_diameter
from models.utils.cellpose_tools.transforms import pad_image_ND
import lmdb
import pickle
from datasets.utils.datautils import flow_to_angle_bins
import albumentations as A
import cv2

def percentile_normalize(x, low=1, high=99):
    p_low = np.quantile(x, low/100)
    p_high = np.quantile(x, high/100)
    # 防止分母为 0
    if p_high - p_low < 1e-3:
        return x * 0
    return (x - p_low) / (p_high - p_low)

class AffineTransform(T.Transform):
    def __init__(
        self,
        do_flip=True, 
        do_rotate=True, 
        do_rescale=True,
        rescale_range=1.0,
        crop_size=(224, 224)
    ):
        super().__init__()
        self.do_flip = do_flip
        self.do_rotate = do_rotate
        self.do_rescale = do_rescale
        self.rescale_range = max(0, min(2, float(rescale_range)))
        self.crop_size = crop_size
        self.A_transform = self.get_albumentations_transform()

    def apply_image(self, image):
        pass

    def apply_coords(self, coords):
        pass
    
    def get_albumentations_transform(self):
        A_transform = [
            #A.RandomScale(scale_limit=0.5, p=0.4),
            #A.PadIfNeeded(min_height=512, min_width=512),
            #A.RandomCrop(width=512, height=512,p=1),
            #A.HorizontalFlip(p=0.5),
            #A.VerticalFlip(p=0.5),
            #A.Rotate(limit=45, p=0.2),
            A.GaussNoise(p=0.2),
            # A.OneOf(
            #     [
            #         A.CLAHE(p=1),
            #         A.RandomBrightnessContrast(p=1),
            #         A.RandomGamma(p=1),
            #     ],
            #     p=0.1,
            # ),
            A.OneOf(
                [
                    A.Sharpen(p=1),
                    A.Blur(blur_limit=3, p=1),
                    A.MotionBlur(blur_limit=3, p=1),
                ],
                p=1.0,
            ),
            # A.OneOf(
            #     [
            #         A.RandomBrightnessContrast(p=1),
            #         A.HueSaturationValue(p=1),
            #     ],
            #     p=0.1,
            # ),
        ]
        return A.Compose(A_transform)

    def apply_image_mask_pair(self, image, mask):
        Ly, Lx = image.shape[:2]
        if self.do_rescale:
            scale = (1 - self.rescale_range / 2) + self.rescale_range * np.random.rand()
        else:
            scale = 1.0

        dxy = np.maximum(0, np.array([Lx * scale - self.crop_size[1],
                                        Ly * scale - self.crop_size[0]]))
        dxy = (np.random.rand(2,) - .5) * dxy
        
        # create affine transform
        flip = np.random.rand() > .5
        theta = np.random.rand() * np.pi * 2 if self.do_rotate else 0.
        cc = np.array([Lx / 2, Ly / 2])
        cc1 = cc - np.array([Lx - self.crop_size[1], Ly - self.crop_size[0]]) / 2 + dxy 
        pts1 = np.float32([cc, cc + np.array([1, 0]), cc + np.array([0, 1])])
        pts2 = np.float32([
            cc1,
            cc1 + scale * np.array([np.cos(theta), np.sin(theta)]),
            cc1 + scale * np.array([np.cos(np.pi / 2 + theta), np.sin(np.pi / 2 + theta)])
        ])
        M = cv2.getAffineTransform(pts1, pts2)
        
        if flip and self.do_flip:
            if image.shape[-1] <=4:
                image = image[..., ::-1, :]
            else:
                image = image[..., ::-1]
            if mask is not None:
                mask = mask[:, ::-1]
                
        image = cv2.warpAffine(image, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.warpAffine(mask, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_NEAREST)
        return image, mask


    def apply_image_mask_flow_pair(self, image, mask, flow=None):
        Ly, Lx = image.shape[:2]
        if self.do_rescale:
            scale = (1 - self.rescale_range / 2) + self.rescale_range * np.random.rand()
        else:
            scale = 1.0

        dxy = np.maximum(0, np.array([Lx * scale - self.crop_size[1],
                                        Ly * scale - self.crop_size[0]]))
        dxy = (np.random.rand(2,) - .5) * dxy

        # create affine transform
        flip = np.random.rand() > .5
        theta = np.random.rand() * np.pi * 2 if self.do_rotate else 0.
        cc = np.array([Lx / 2, Ly / 2])
        cc1 = cc - np.array([Lx - self.crop_size[1], Ly - self.crop_size[0]]) / 2 + dxy 
        pts1 = np.float32([cc, cc + np.array([1, 0]), cc + np.array([0, 1])])
        pts2 = np.float32([
            cc1,
            cc1 + scale * np.array([np.cos(theta), np.sin(theta)]),
            cc1 + scale * np.array([np.cos(np.pi / 2 + theta), np.sin(np.pi / 2 + theta)])
        ])
        M = cv2.getAffineTransform(pts1, pts2)

        if flip and self.do_flip:
            if image.shape[-1] <=4:
                image = image[..., ::-1, :]
            else:
                image = image[..., ::-1]
            if mask is not None:
                mask = mask[..., ::-1]
            if flow is not None:
                flow = flow[..., ::-1] # [cn, h, w]
                flow[-1] = - flow[-1] # [y_flow, x_flow] -> [y_flow, -x_flow]
        
        image = cv2.warpAffine(image, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR) # left top crop？
        mask = cv2.warpAffine(mask, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_NEAREST) 
        if flow is not None:
            new_flow = np.zeros((flow.shape[0], self.crop_size[0], self.crop_size[1]), dtype=np.float32)
            for i in range(flow.shape[0]):
                new_flow[i] = cv2.warpAffine(flow[i], M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR)
            v1 = new_flow[-1].copy()
            v2 = new_flow[-2].copy()
            new_flow[-2] = (-v1 * np.sin(-theta) + v2 * np.cos(-theta))
            new_flow[-1] = (v1 * np.cos(-theta) + v2 * np.sin(-theta))
            flow = new_flow
        image = self.A_transform(image=image)["image"]
        
        return image, mask, flow

    def apply_image_mask_depth_normal_pair(self, image, mask, depth, normal):
        Ly, Lx = image.shape[:2]
        if self.do_rescale:
            scale = (1 - self.rescale_range / 2) + self.rescale_range * np.random.rand()
        else:
            scale = 1.0

        dxy = np.maximum(0, np.array([Lx * scale - self.crop_size[1],
                                        Ly * scale - self.crop_size[0]]))
        dxy = (np.random.rand(2,) - .5) * dxy

        # create affine transform
        flip = np.random.rand() > .5
        theta = np.random.rand() * np.pi * 2 if self.do_rotate else 0.
        cc = np.array([Lx / 2, Ly / 2])
        cc1 = cc - np.array([Lx - self.crop_size[1], Ly - self.crop_size[0]]) / 2 + dxy 
        pts1 = np.float32([cc, cc + np.array([1, 0]), cc + np.array([0, 1])])
        pts2 = np.float32([
            cc1,
            cc1 + scale * np.array([np.cos(theta), np.sin(theta)]),
            cc1 + scale * np.array([np.cos(np.pi / 2 + theta), np.sin(np.pi / 2 + theta)])
        ])
        M = cv2.getAffineTransform(pts1, pts2)

        if flip and self.do_flip:
            if image.shape[-1] <=4:
                image = image[..., ::-1, :]
            else:
                image = image[..., ::-1]
            if mask is not None:
                mask = mask[:, ::-1]
            if depth is not None:
                depth = depth[:, ::-1]
            if normal is not None:
                normal = normal[:, ::-1, :] # [h, w, 3]
                normal[:, :, -1] = - normal[:, :, -1] # [y_normal, x_normal] -> [y_normal, -x_normal]
        
        image = cv2.warpAffine(image, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR) # left top crop？
        mask = cv2.warpAffine(mask, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_NEAREST)
        depth = cv2.warpAffine(depth, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR)
        if normal is not None:
            new_normal = cv2.warpAffine(normal, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR)
            v1 = new_normal[:, :, -1].copy() # x_normal
            v2 = new_normal[:, :, -2].copy() # y_normal
            new_normal[:, :, -1] = (v1 * np.cos(-theta) + v2 * np.sin(-theta))
            new_normal[:, :, -2] = (-v1 * np.sin(-theta) + v2 * np.cos(-theta))
            normal = new_normal
        image = self.A_transform(image=image)["image"]
        return image, mask, depth, normal

class DiameterAffineTransform(T.Transform):
    def __init__(
        self, 
        diam_target=32, 
        filter_diameter_range=None, 
        mode='median', 
        do_flip=True, 
        do_rotate=True, 
        do_rescale=True,
        rescale_range=1.0,
        crop_size=(224, 224)
    ):
        super().__init__()
        self.diam_target = diam_target
        self.filter_diameter_range = filter_diameter_range
        self.mode = mode
        self.do_flip = do_flip
        self.do_rotate = do_rotate
        self.do_rescale = do_rescale
        self.rescale_range = max(0, min(2, float(rescale_range)))
        self.crop_size = crop_size
        self.pre_crop = False
        self.A_transform = self.get_albumentations_transform()

    def apply_image(self, image):
        pass

    def apply_coords(self, coords):
        pass
    
    def get_albumentations_transform(self):
        A_transform = [
            #A.RandomScale(scale_limit=0.5, p=0.4),
            #A.PadIfNeeded(min_height=512, min_width=512),
            #A.RandomCrop(width=512, height=512,p=1),
            #A.HorizontalFlip(p=0.5),
            #A.VerticalFlip(p=0.5),
            #A.Rotate(limit=45, p=0.2),
            A.GaussNoise(p=0.2),
            # A.OneOf(
            #     [
            #         A.CLAHE(p=1),
            #         A.RandomBrightnessContrast(p=1),
            #         A.RandomGamma(p=1),
            #     ],
            #     p=0.1,
            # ),
            A.OneOf(
                [
                    A.Sharpen(p=1),
                    A.Blur(blur_limit=3, p=1),
                    A.MotionBlur(blur_limit=3, p=1),
                ],
                p=0.1,
            ),
            # A.OneOf(
            #     [
            #         A.RandomBrightnessContrast(p=1),
            #         A.HueSaturationValue(p=1),
            #     ],
            #     p=0.1,
            # ),
        ]
        return A.Compose(A_transform)

    def apply_image_mask_flow_pair(self, image, mask, flow=None):

        if self.pre_crop:
            fixed_size_crop = FixedSizeCrop((896, 896), pad=False)
            crop = fixed_size_crop.get_transform(image=image)
            image = crop.apply_image(image)
            mask = crop.apply_image(mask)
            if flow is not None:
                flow = crop.apply_image(flow.transpose(1, 2, 0)).transpose(2, 0, 1)

        if self.mode == 'median':
            mask, diameter = get_masks_around_median_diameter(mask, self.filter_diameter_range)
        elif self.mode == 'random':
            mask, diameter = get_masks_around_random_diameter(mask, self.filter_diameter_range)
        else:
            raise ValueError(f"Invalid diameter selection mode: {self.mode}")
        if diameter < 5:
            diameter = 5
        
        Ly, Lx = image.shape[:2]
        if self.do_rescale and diameter > 0:
            scale = (1 - self.rescale_range / 2) + self.rescale_range * np.random.rand()
            # if diameter > 1:
            #     scale *= self.diam_target / diameter
        else:
            scale = 1.0

        dxy = np.maximum(0, np.array([Lx * scale - self.crop_size[1],
                                        Ly * scale - self.crop_size[0]]))
        dxy = (np.random.rand(2,) - .5) * dxy

        # create affine transform
        flip = np.random.rand() > .5
        theta = np.random.rand() * np.pi * 2 if self.do_rotate else 0.
        cc = np.array([Lx / 2, Ly / 2])
        cc1 = cc - np.array([Lx - self.crop_size[1], Ly - self.crop_size[0]]) / 2 + dxy 
        pts1 = np.float32([cc, cc + np.array([1, 0]), cc + np.array([0, 1])])
        pts2 = np.float32([
            cc1,
            cc1 + scale * np.array([np.cos(theta), np.sin(theta)]),
            cc1 + scale * np.array([np.cos(np.pi / 2 + theta), np.sin(np.pi / 2 + theta)])
        ])
        M = cv2.getAffineTransform(pts1, pts2)

        if flip and self.do_flip:
            if image.shape[-1] <=4:
                image = image[..., ::-1, :]
            else:
                image = image[..., ::-1]
            if mask is not None:
                mask = mask[..., ::-1]
            if flow is not None:
                flow = flow[..., ::-1] # [cn, h, w]
                flow[-1] = - flow[-1] # [y_flow, x_flow] -> [y_flow, -x_flow]
        
        image = cv2.warpAffine(image, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR) # left top crop？
        mask = cv2.warpAffine(mask, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_NEAREST) 
        if flow is not None:
            new_flow = np.zeros((flow.shape[0], self.crop_size[0], self.crop_size[1]), dtype=np.float32)
            for i in range(flow.shape[0]):
                new_flow[i] = cv2.warpAffine(flow[i], M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR)
            v1 = new_flow[-1].copy()
            v2 = new_flow[-2].copy()
            new_flow[-2] = (-v1 * np.sin(-theta) + v2 * np.cos(-theta))
            new_flow[-1] = (v1 * np.cos(-theta) + v2 * np.sin(-theta))
            flow = new_flow
        image = self.A_transform(image=image)["image"]
        
        return image, mask, flow

class CopyPasteTransform(T.Transform):
    """
    Copy-Paste augmentation for SEM particle image segmentation.
    
    This transform randomly copies particles from a source image and pastes them onto a target image.
    It also handles the corresponding masks and flow fields.
    """
    def __init__(
        self,
        blend=True,
        sigma=3,
        p=0.5,
        pct_objects_paste=0.5,
        max_paste_objects=None,
        empty_only=True,
        enabled_if_occ_under=0.7
    ):
        """
        Args:
            blend (bool): Whether to blend the pasted objects with the target image.
            sigma (float): Sigma for gaussian blending of the pasted objects.
            p (float): Probability of applying the copy-paste augmentation.
            pct_objects_paste (float): Percentage of objects to paste from source image.
            max_paste_objects (int): Maximum number of objects to paste from source image.
            empty_only (bool): Whether to paste objects only in empty areas.
        """
        super(CopyPasteTransform, self).__init__()
        self.blend = blend
        self.sigma = sigma
        self.p = p
        self.pct_objects_paste = pct_objects_paste
        self.max_paste_objects = max_paste_objects
        self.empty_only = empty_only
        self.enabled_if_occ_under = enabled_if_occ_under

    def _gaussian_blur(self, mask, sigma=3):
        """Apply Gaussian blur to mask for smooth blending"""
        return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
        
    def apply_image(self, image):
        pass

    def apply_coords(self, coords):
        pass
        
    def apply_image_mask_flow_pair(self, image, mask, flow=None, paste_image=None, paste_mask=None, paste_flow=None):
        """
        Apply copy-paste augmentation to image, mask and flow.
        
        Args:
            image: Target image
            mask: Target mask
            flow: Target flow field
            paste_image: Source image to copy objects from (if None, no augmentation)
            paste_mask: Source mask to copy objects from (if None, no augmentation)
            paste_flow: Source flow field (if None, no augmentation)
            
        Returns:
            Augmented image, mask and flow
        """
        # If no paste data is provided or with probability 1-p, return original
        if paste_image is None or paste_mask is None or random.random() > self.p:
            return image, mask, flow
            
        # Get unique instance IDs from the paste mask
        instance_ids = np.unique(paste_mask)
        instance_ids = instance_ids[instance_ids > 0]  # Exclude background (0)
        
        if len(instance_ids) == 0:
            return image, mask, flow
            
        # Determine number of instances to paste
        n_objects = len(instance_ids)
        n_select = int(n_objects * self.pct_objects_paste)
        if self.max_paste_objects is not None:
            n_select = min(n_select, self.max_paste_objects)
        
        if n_select == 0:
            return image, mask, flow

        if np.sum(mask > 0)/(mask.shape[0] * mask.shape[1]) > self.enabled_if_occ_under:
            return image, mask, flow
            
        # Randomly select instances to paste
        selected_ids = np.random.choice(instance_ids, size=min(n_select, len(instance_ids)), replace=False)
        
        # Create new mask starting with original mask
        new_mask = mask.copy()
        
        # Calculate max instance ID in target mask to avoid ID conflicts
        max_id = np.max(mask) if np.max(mask) > 0 else 0
        
        # For each selected instance, check if it can be pasted in an empty area
        alpha = np.zeros_like(new_mask, dtype=np.float32)
        
        for i, instance_id in enumerate(selected_ids):
            # Extract the current instance
            instance_mask = (paste_mask == instance_id).astype(np.uint8)
            
            # Resize instance_mask if needed
            if instance_mask.shape != new_mask.shape:
                instance_mask = cv2.resize(instance_mask, (new_mask.shape[1], new_mask.shape[0]), 
                                          interpolation=cv2.INTER_NEAREST)
            
            # If empty_only is True, check if instance would overlap with existing objects
            if self.empty_only:
                # Calculate overlap with existing objects
                overlap = np.logical_and(instance_mask > 0, new_mask > 0)
                overlap_ratio = np.sum(overlap) / np.sum(instance_mask > 0) if np.sum(instance_mask > 0) > 0 else 0
                
                # Skip this instance if significant overlap
                if overlap_ratio > 0.3:  # More than 30% overlap, skip it
                    continue
                
                # If some overlap, modify the instance mask to avoid existing objects
                # if overlap_ratio > 0:
                #     instance_mask = np.logical_and(instance_mask, new_mask == 0).astype(np.uint8)
                #     # Skip if too little remains after removing overlap
                #     if np.sum(instance_mask) < 10:  # Arbitrary small threshold
                #         continue
            
            # Add the instance to the alpha mask
            alpha = np.logical_or(alpha, instance_mask > 0).astype(np.float32)
            
            # Add the pasted instance with new ID to the mask
            new_id = max_id + i + 1
            new_mask = np.where(instance_mask > 0, new_id, new_mask)
        
        # If no instances could be pasted, return original
        if np.max(alpha) == 0:
            return image, mask, flow
            
        # Apply gaussian blur to alpha for smooth blending if enabled
        if self.blend:
            alpha = self._gaussian_blur(alpha, self.sigma)
            
        # Ensure image dimensions match
        if image.shape != paste_image.shape:
            # Resize paste_image and alpha to match target image size
            paste_image = cv2.resize(paste_image, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(alpha, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
            
        # Apply copy-paste to image
        alpha_3d = alpha[..., None]
        blended_image = paste_image * alpha_3d + image * (1 - alpha_3d)
        blended_image = blended_image.astype(image.dtype)
        
        # Handle flow field if provided
        if flow is not None and paste_flow is not None:
            if flow.shape != paste_flow.shape:
                # Resize paste_flow to match target flow
                resized_paste_flow = np.zeros_like(flow)
                for i in range(paste_flow.shape[0]):
                    resized_paste_flow[i] = cv2.resize(paste_flow[i], (flow.shape[2], flow.shape[1]), 
                                                     interpolation=cv2.INTER_LINEAR)
                paste_flow = resized_paste_flow
                
            # Create alpha mask suitable for flow dimensions (channels, height, width)
            flow_alpha = np.stack([alpha] * flow.shape[0], axis=0)
            blended_flow = paste_flow * flow_alpha + flow * (1 - flow_alpha)
            blended_flow = blended_flow.astype(flow.dtype)
        else:
            blended_flow = flow
            
        return blended_image, new_mask, blended_flow
    
class ImageStitchingTransform(T.Transform):
    """
    Image Stitching augmentation for SEM particle image segmentation.
    
    This transform stitches together 2 or 4 images to create a larger composite image.
    It properly handles the corresponding masks and flow fields.
    """
    def __init__(
        self,
        p=0.5,
        grid_mode='random',  # Options: '2x1', '1x2', '2x2', 'random'
    ):
        """
        Args:
            p (float): Probability of applying the stitching augmentation.
            grid_mode (str): Grid arrangement for stitching:
                '2x1': Two images horizontally
                '1x2': Two images vertically
                '2x2': Four images in a 2x2 grid
                'random': Randomly choose from the above modes
        """
        super(ImageStitchingTransform, self).__init__()
        self.p = p
        self.grid_mode = grid_mode
        
    def apply_image(self, image):
        pass

    def apply_coords(self, coords):
        pass
    
    def _stitch_images(self, images, mode='2x2'):
        """
        Stitch multiple images together based on the specified mode.
        
        Args:
            images: List of images to stitch
            mode: Stitching mode ('2x1', '1x2', or '2x2')
            
        Returns:
            Stitched image
        """
        if len(images) == 0:
            return None
            
        # If only one image provided, return it
        if len(images) == 1:
            return images[0]
            
        # Get dimensions from all images
        h, w = [], []
        c = images[0].shape[2]  # Assume all images have same number of channels
        dtype = images[0].dtype
        
        for img in images:
            h.append(img.shape[0])
            w.append(img.shape[1])
        
        # Initialize the stitched image
        if mode == '2x1':
            stitched = np.zeros((max(h), w[0] + w[1], c), dtype=dtype)
        elif mode == '1x2':
            stitched = np.zeros((h[0] + h[1], max(w), c), dtype=dtype)
        elif mode == '2x2':
            stitched = np.zeros((max(h) * 2, max(w) * 2, c), dtype=dtype)
        else:
            return images[0]
            
        # Place images in the stitched image
        if mode == '2x1' and len(images) >= 2:
            # Place first image
            stitched[:h[0], :w[0], :] = images[0]
            # Place second image
            stitched[:h[1], w[0]:(w[0] + w[1]), :] = images[1]
            
        elif mode == '1x2' and len(images) >= 2:
            # Place first image
            stitched[:h[0], :w[0], :] = images[0]
            # Place second image
            stitched[h[0]:(h[0] + h[1]), :w[1], :] = images[1]
            
        elif mode == '2x2' and len(images) >= 4:
            # Top-left
            stitched[max(h) - h[0]:max(h), max(w) - w[0]:max(w), :] = images[0]
            # Top-right
            stitched[max(h) - h[1]:max(h), max(w):max(w) + w[1], :] = images[1]
            # Bottom-left
            stitched[max(h):max(h) + h[2], max(w) - w[2]:max(w), :] = images[2]
            # Bottom-right
            stitched[max(h):max(h) + h[3], max(w):max(w) + w[3], :] = images[3]
            
        return stitched
        
    def _stitch_masks(self, masks, mode='2x2'):
        """
        Stitch multiple masks together, renumbering instance IDs to avoid conflicts.
        
        Args:
            masks: List of instance masks to stitch
            mode: Stitching mode ('2x1', '1x2', or '2x2')
            
        Returns:
            Stitched mask with unique instance IDs
        """
        if len(masks) == 0:
            return None
            
        # If only one mask provided, return it
        if len(masks) == 1:
            return masks[0]
            
        # Get dimensions from the first mask
        h, w = [], []
        for m in masks:
            h.append(m.shape[0])
            w.append(m.shape[1])
        
        # Initialize the stitched mask
        if mode == '2x1':
            stitched = np.zeros((max(h), w[0] + w[1]), dtype=np.int32)
        elif mode == '1x2':
            stitched = np.zeros((h[0] + h[1], max(w)), dtype=np.int32)
        elif mode == '2x2':
            stitched = np.zeros((max(h) * 2, max(w) * 2), dtype=np.int32)
        else:
            return masks[0]
            
        # Track max instance ID for renumbering
        max_id = 0
        
        # Place masks in the stitched image with renumbered instance IDs
        if mode == '2x1' and len(masks) >= 2:
            # Renumber and place first mask
            mask1 = masks[0].copy()
            stitched[:h[0], :w[0]] = mask1
            max_id = np.max(stitched) if np.max(stitched) > 0 else 0
            
            # Renumber and place second mask
            mask2 = masks[1].copy()
            if np.max(mask2) > 0:
                non_zero_idx = mask2 > 0
                mask2[non_zero_idx] += max_id
                stitched[:h[1], w[0]:(w[0] + w[1])] = mask2
                
        elif mode == '1x2' and len(masks) >= 2:
            # Renumber and place first mask
            mask1 = masks[0].copy()
            stitched[:h[0], :w[0]] = mask1
            max_id = np.max(stitched) if np.max(stitched) > 0 else 0
            
            # Renumber and place second mask
            mask2 = masks[1].copy()
            if np.max(mask2) > 0:
                non_zero_idx = mask2 > 0
                mask2[non_zero_idx] += max_id
                stitched[h[0]:(h[0] + h[1]), :w[1]] = mask2
                
        elif mode == '2x2' and len(masks) >= 4:
            # Top-left
            mask1 = masks[0].copy()
            stitched[max(h) - h[0]:max(h), max(w) - w[0]:max(w)] = mask1
            max_id = np.max(stitched) if np.max(stitched) > 0 else 0
            
            # Top-right
            mask2 = masks[1].copy()
            if np.max(mask2) > 0:
                non_zero_idx = mask2 > 0
                mask2[non_zero_idx] += max_id
                stitched[max(h) - h[1]:max(h), max(w):max(w) + w[1]] = mask2
                max_id = np.max(stitched) if np.max(stitched) > max_id else max_id
            
            # Bottom-left
            mask3 = masks[2].copy()
            if np.max(mask3) > 0:
                non_zero_idx = mask3 > 0
                mask3[non_zero_idx] += max_id
                stitched[max(h):max(h) + h[2], max(w) - w[2]:max(w)] = mask3
                max_id = np.max(stitched) if np.max(stitched) > max_id else max_id
            
            # Bottom-right
            mask4 = masks[3].copy()
            if np.max(mask4) > 0:
                non_zero_idx = mask4 > 0
                mask4[non_zero_idx] += max_id
                stitched[max(h):max(h) + h[3], max(w):max(w) + w[3]] = mask4
                
        return stitched
        
    def _stitch_flows(self, flows, mode='2x2'):
        """
        Stitch multiple flow fields together.
        
        Args:
            flows: List of flow fields to stitch [channels, height, width]
            mode: Stitching mode ('2x1', '1x2', or '2x2')
            
        Returns:
            Stitched flow field
        """
        if len(flows) == 0:
            return None
            
        # If only one flow field provided, return it
        if len(flows) == 1:
            return flows[0]
            
        # Get dimensions from all flow fields
        c = flows[0].shape[0]  # Number of channels (typically 2 for flow)
        h, w = [], []
        dtype = flows[0].dtype
        
        for flow in flows:
            h.append(flow.shape[1])
            w.append(flow.shape[2])
        
        # Initialize the stitched flow field
        if mode == '2x1':
            stitched = np.zeros((c, max(h), w[0] + w[1]), dtype=dtype)
        elif mode == '1x2':
            stitched = np.zeros((c, h[0] + h[1], max(w)), dtype=dtype)
        elif mode == '2x2':
            stitched = np.zeros((c, max(h) * 2, max(w) * 2), dtype=dtype)
        else:
            return flows[0]
            
        # Place flow fields in the stitched image
        if mode == '2x1' and len(flows) >= 2:
            # Place first flow field
            stitched[:, :h[0], :w[0]] = flows[0]
            # Place second flow field
            stitched[:, :h[1], w[0]:(w[0] + w[1])] = flows[1]
                
        elif mode == '1x2' and len(flows) >= 2:
            # Place first flow field
            stitched[:, :h[0], :w[0]] = flows[0]
            # Place second flow field
            stitched[:, h[0]:(h[0] + h[1]), :w[1]] = flows[1]
                
        elif mode == '2x2' and len(flows) >= 4:
            # Top-left
            stitched[:, max(h) - h[0]:max(h), max(w) - w[0]:max(w)] = flows[0]
            # Top-right
            stitched[:, max(h) - h[1]:max(h), max(w):max(w) + w[1]] = flows[1]
            # Bottom-left
            stitched[:, max(h):max(h) + h[2], max(w) - w[2]:max(w)] = flows[2]
            # Bottom-right
            stitched[:, max(h):max(h) + h[3], max(w):max(w) + w[3]] = flows[3]
                
        return stitched
        
    def apply_image_mask_flow_pair(self, image, mask, flow, additional_samples=None):
        """
        Apply image stitching augmentation to image, mask and flow.
        
        Args:
            image: Target image
            mask: Target mask
            flow: Target flow field
            additional_samples: List of tuples (image, mask, flow) for stitching
            
        Returns:
            Stitched image, mask and flow
        """
        # If no additional samples or with probability 1-p, return original
        if additional_samples is None or len(additional_samples) == 0 or random.random() > self.p:
            return image, mask, flow
            
        # Choose stitching mode
        if self.grid_mode == 'random':
            if len(additional_samples) >= 3:  # We have enough samples for 2x2
                modes = ['2x1', '1x2', '2x2']
            else:  # Only enough for 2x1 or 1x2
                modes = ['2x1', '1x2']
            mode = random.choice(modes)
        else:
            mode = self.grid_mode
            
        # Prepare data for stitching
        all_images = [image]
        all_masks = [mask]
        all_flows = [flow]
        
        # Add additional samples
        needed_samples = 1  # already have the original image
        if mode == '2x1' or mode == '1x2':
            needed_samples = 2
        elif mode == '2x2':
            needed_samples = 4
            
        # Limit to what we need
        additional_samples = additional_samples[:needed_samples-1]
        
        # Add additional samples
        for img, msk, flw in additional_samples:
            all_images.append(img)
            all_masks.append(msk)
            all_flows.append(flw)
            
        # Pad with original if not enough samples
        while len(all_images) < needed_samples:
            all_images.append(image)
            all_masks.append(mask)
            all_flows.append(flow)
            
        # Perform stitching
        stitched_image = self._stitch_images(all_images, mode)
        stitched_mask = self._stitch_masks(all_masks, mode)
        stitched_flow = self._stitch_flows(all_flows, mode)
        
        return stitched_image, stitched_mask, stitched_flow
