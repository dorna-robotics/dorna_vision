import cv2 as cv
import numpy as np
import colorsys


def rotate_and_flip(img, rotate=0, flip_h=False, flip_v=False):    
    # Step 1: Rotation
    if rotate not in [0, 90, 180, 270]:
        return img
    
    if rotate == 90:
        img = cv.rotate(img, cv.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        img = cv.rotate(img, cv.ROTATE_180)
    elif rotate == 270:
        img = cv.rotate(img, cv.ROTATE_90_COUNTERCLOCKWISE)  # Equivalent to 270° clockwise
    
    # Step 2: Horizontal flip (mirror over y-axis)
    if flip_h:
        img = cv.flip(img, 1)
    
    # Step 3: Vertical flip (mirror over x-axis)
    if flip_v:
        img = cv.flip(img, 0)
    
    return img

def color_mask(bgr_img, low_hsv=[0, 0, 0], high_hsv=[255, 255, 255], inv=False):
    if low_hsv in [[0, 0, 0], []] and high_hsv in [[255, 255, 255], []] and not inv:
        return bgr_img
    
    hsv_img = cv.cvtColor(bgr_img, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv_img, np.array(low_hsv), np.array(high_hsv))
    
    if inv:
        mask = cv.bitwise_not(mask)
    
    # Apply the mask to the image
    masked_img = cv.bitwise_and(hsv_img, hsv_img, mask=mask)
    
    # Convert the final masked image back to BGR
    bgr_img = cv.cvtColor(masked_img, cv.COLOR_HSV2BGR)
    
    return bgr_img


def intensity(img, a=1.0, b=0):
    if a == 1.0 and b == 0:
        return img
    if img.dtype == np.uint8:
        # A pixel's output depends on its own value only: the same expression on
        # the 256 values, as a table (uint8 arithmetic included — an integer `a`
        # wraps as it does on the image) — identical, ~25x faster at 1080p.
        return cv.LUT(img, np.clip(a * np.arange(256, dtype=np.uint8) + b, 0, 255).astype(np.uint8))
    return np.clip(a * img + b, 0, 255).astype(np.uint8)


def hex_to_hsv(hex_color):
    # Remove '#' from the hex color string
    hex_color = hex_color.lstrip('#')
    
    # Convert hex to RGB
    rgb_color = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    # Normalize RGB values to the range [0, 1]
    normalized_rgb = tuple(value / 255.0 for value in rgb_color)
    
    # Convert RGB to HSV
    hsv_color = colorsys.rgb_to_hsv(*normalized_rgb)
    
    # adjust
    ratio = [179, 255, 255]
    hsv_adj = np.array([int(hsv_color[i] * ratio[i]) for i in range(3)])

    return hsv_adj


class poly_select(object):
    """docstring for poly_select"""
    def __init__(self, widget):
        super(poly_select, self).__init__()
        self.widget = widget
        self.vert = []

    def onselect(self, vert):
        self.vert = [[round(v[0],2), round(v[1],2)]for v in vert]
        self.widget.value = str(self.vert)

class ROI(object):

    """The part of an image a detection looks at: the image inside the area,
    ``color`` outside it, cropped to the area's bounding box with ``crop``."""
    def __init__(self, img, corners=[], inv=False, crop=False, offset=0, color=(128, 128, 128), exclude=[]):
        """
        Parameters
        ----------
        img : numpy array
            Original image
        corners : polygon, or list of polygons
            The area: one polygon [[x, y], ...], or several
            [[[x, y], ...], ...] (their union). A polygon of 1 point is that
            pixel, of 2 points the rectangle they span. [] = the whole image.
        exclude : polygon, or list of polygons
            Cut out of the area (same forms as corners), e.g. what moves in
            front of it. [] = nothing cut out.
        inv : bool
            Invert the final mask (keep what is outside the area)
        crop : bool
            Crop to the bounding box of `corners` (the whole image when
            corners is [])
        offset : int
            px each `corners` polygon grows (+) or shrinks (-) around its
            centroid; `exclude` is used as given
        color : tuple
            The fill outside the area

        Attributes
        ----------
        img : numpy array
            The masked (and cropped) image
        polygons, exclude : lists of (N, 2) int32 arrays
            The area's polygons and the cut-outs, in original pixels
        x, y, w, h : int
            The box `img` was taken from, in original pixels
        """
        super(ROI, self).__init__()
        self.x = 0
        self.y = 0
        self.h, self.w = img.shape[0:2]

        def bound(p):
            return np.clip(p, 0, [self.w - 1, self.h - 1]).astype(np.int32)
        self.polygons = [bound(self.offset_polygon(p, offset) if offset else p) for p in self._polygons(corners)]
        self.exclude = [bound(p) for p in self._polygons(exclude)]

        self.mask = None
        if not self.polygons and not self.exclude:
            self.img = img.copy()
            return

        if crop and self.polygons:
            self.x, self.y, self.w, self.h = cv.boundingRect(np.vstack(self.polygons))

        # The image inside the area, color outside — made only within
        # (x, y, w, h): the bounding box when cropping, the whole image when
        # not. Each polygon filled on its own, so overlaps stay filled.
        x, y, w, h = self.x, self.y, self.w, self.h
        shift = np.array([x, y], dtype=np.int32)
        mask = np.zeros((h, w), dtype=np.uint8) if self.polygons else np.ones((h, w), dtype=np.uint8)
        for p in self.polygons:
            cv.fillPoly(mask, [p - shift], 1)
        for p in self.exclude:
            cv.fillPoly(mask, [p - shift], 0)

        if inv:
            mask = 1 - mask
        self.mask = mask

        # the fill drawn, not np.full(shape, color): a tuple fill is ~15x slower
        out = np.empty((h, w) + img.shape[2:], dtype=img.dtype)
        cv.rectangle(out, (0, 0), (w - 1, h - 1), color, cv.FILLED)
        self.img = cv.copyTo(img[y:y+h, x:x+w], mask, out)

    def outlines(self):
        """What is looked at, as polygons [[[x, y], ...], ...] in original
        pixels: the area with offset, exclude and inv applied, polygons that
        overlap joined into one, a hole its own polygon, the other way
        round. [] = the whole image."""
        if self.mask is None:
            return []
        found, _ = cv.findContours(self.mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        found = [cv.approxPolyDP(c, 2.0, True).reshape(-1, 2) + (self.x, self.y) for c in found]
        return [p.tolist() for p in found if len(p) >= 3]

    @staticmethod
    def _polygons(corners):
        """corners as a list of (N, 2) int32 polygons: one polygon or a list
        of them; 1 point = that pixel, 2 points = the rectangle they span."""
        if corners is None or len(corners) == 0:
            return []
        if np.ndim(corners[0][0]) == 0:     # [[x, y], ...]: one polygon
            corners = [corners]
        polygons = []
        for p in corners:
            p = np.array(p, dtype=np.int32).reshape(-1, 2)
            if len(p) == 1:
                (x, y), = p
                p = np.array([[x, y], [x+1, y], [x+1, y+1], [x, y+1]], dtype=np.int32)
            elif len(p) == 2:
                (x1, y1), (x2, y2) = p
                p = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
            if len(p):
                polygons.append(p)
        return polygons

    def offset_polygon(self, polygon, offset_px):
        """
        Offset a polygon by a fixed pixel distance around its centroid.
        :param polygon: List of [x, y] points.
        :param offset_px: Positive to expand, negative to shrink.
        :return: Offset polygon as list of points.
        """
        polygon_np = np.array(polygon, dtype=np.float32)
        
        # Compute centroid
        moments = cv.moments(polygon_np.astype(np.int32))
        if moments["m00"] == 0:
            return polygon  # Avoid division by zero
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        centroid = np.array([cx, cy], dtype=np.float32)

        # Compute vectors from centroid to polygon points
        vectors = polygon_np - centroid
        
        # Compute distances and directions
        distances = np.linalg.norm(vectors, axis=1, keepdims=True)
        directions = vectors / np.where(distances > 0, distances, 1e-8)  # Avoid division by zero
        
        # Apply offset (expand/shrink along radial direction)
        new_vectors = vectors + directions * offset_px
        new_polygon = centroid + new_vectors
        
        return new_polygon.astype(np.int32)

    def adjust_aspect_ratio(self, image, target_ratio):
        """
        Adjust image to a target aspect ratio by adding black margins.
        
        Args:
            image: Input image (numpy array).
            target_ratio: Target width/height ratio (e.g., 16/9 for 16:9).
            
        Returns:
            Padded image with exact target aspect ratio.
        """
        h, w = image.shape[:2]
        current_ratio = w / h

        if current_ratio < target_ratio:
            # Image is taller: add right margin
            new_width = int(round(h * target_ratio))
            new_height = h
            #pad_x = new_width - w
            #pad_y = 0
        else:
            # Image is wider: add bottom margin
            new_height = int(round(w / target_ratio))
            new_width = w
            #pad_x = 0
            #pad_y = new_height - h

        # Create black canvas
        if len(image.shape) == 3:
            canvas = np.zeros((new_height, new_width, image.shape[2]), dtype=image.dtype)
        else:
            canvas = np.zeros((new_height, new_width), dtype=image.dtype)
            
        # Place original image in top-left corner
        canvas[:h, :w] = image        
        return canvas


    def pxl_to_orig(self, pxl):
        #return [int(pxl[0] + self.x), int(pxl[1] + self.y)]
        return [pxl[0] + self.x, pxl[1] + self.y]


    def pxl_orig_to_roi(self, pxl):
        #return [int(pxl[0] - self.x), int(pxl[1] - self.y)]
        return [pxl[0] - self.x, pxl[1] - self.y]
