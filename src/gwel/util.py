
import math

def rotate_bbox(x, y, w, h, angle):
    cx = x + w / 2
    cy = y + h / 2
    corners = [
        (x, y),
        (x, y + h),
        (x + w, y + h),
        (x + w, y)
    ]
    angle_rad = math.radians(angle)
    
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    
    rotated = []
    for px, py in corners:
        dx = px - cx
        dy = py - cy
        rx = cx + dx * cos_a - dy * sin_a
        ry = cy + dx * sin_a + dy * cos_a
        rotated.extend([rx, ry])

    return rotated


def scale_contours(contours, scale_t, scale_y):
    scaled_contours = []
    for contour in contours:
        if np.issubdtype(contour.dtype, np.integer):
            contour = contour.astype(np.float32)
            contour = contour + 0.5
        if len(contour.shape) > 2:
            contour = contour[0, :] if contour.shape[0] == 1 else np.squeeze(contour)      
        contour[:, 0] *= scale_x 
        contour[:, 1] *= scale_y
        if scale_x * scale_y > 1:
            contour = np.round(contour).astype(np.int32)
        scaled_contours.append(contour)
    return scaled_contours


