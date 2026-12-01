"""Restore alpha evidence exported as an aspect-preserving thumbnail crop."""


def restore_reference_alpha(rgba, crop_box, source_size, target_size):
    from PIL import Image
    if len(crop_box)!=4 or any(not isinstance(value,int) for value in crop_box):
        raise ValueError('Reference crop must have four integer pixel coordinates')
    x0,y0,x1,y1=crop_box
    width,height=x1-x0,y1-y0
    if not (0<=x0<x1<=source_size[0] and 0<=y0<y1<=source_size[1]):
        raise ValueError('Reference crop outside the bound source image')
    if rgba.mode!='RGBA':raise ValueError('Reference evidence must retain RGBA alpha')
    if rgba.width>width or rgba.height>height:
        raise ValueError('Unexpected upscaled reference mask')
    # The exporter calls PIL.thumbnail on the cropped RGBA. Integer rounding
    # may change the small dimension by one pixel; independent axis distortion
    # is not a valid thumbnail transform.
    ratio=min(rgba.width/width,rgba.height/height)
    if abs(rgba.width-width*ratio)>1.01 or abs(rgba.height-height*ratio)>1.01:
        raise ValueError('Reference mask aspect ratio does not match its crop')
    alpha=rgba.getchannel('A')
    if alpha.size!=(width,height):
        alpha=alpha.resize((width,height),Image.Resampling.BILINEAR)
    canvas=Image.new('L',target_size)
    canvas.paste(alpha,(x0,y0))
    return canvas,dict(stored_size=list(rgba.size),native_crop_size=[width,height],
        source_size=list(source_size),target_size=list(target_size),
        restored_thumbnail=rgba.size!=(width,height),
        alpha_resampling='bilinear' if rgba.size!=(width,height) else 'none')
