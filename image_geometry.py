"""Full sensor-frame contract for the new nuScenes release (height, width)."""

HEIGHT = 900
WIDTH = 1600
POLICY = dict(mode='full_frame', height=HEIGHT, width=WIDTH,
              crop_xyxy=[0, 0, WIDTH, HEIGHT], resize=False, padding=False)


def require_camera_geometry(cameras):
    heights = cameras.height.reshape(-1).tolist()
    widths = cameras.width.reshape(-1).tolist()
    if not heights or len(heights) != len(widths) or any(
            (h, w) != (HEIGHT, WIDTH) for h, w in zip(heights, widths)):
        raise ValueError('Require uncropped 900x1600 cameras; rebuild capture metadata with the full-frame parser')


def require_image_geometry(arrays):
    for name, value in arrays.items():
        if tuple(value.shape[:2]) != (HEIGHT, WIDTH):
            raise ValueError(f'{name} must be 900x1600, got {tuple(value.shape)}')


def full_frame_gt(image):
    if image.size != (WIDTH, HEIGHT):
        raise ValueError(f'Original nuScenes image must be 1600x900, got {image.size}; no padding or resizing allowed')
    return image.convert('RGB')
