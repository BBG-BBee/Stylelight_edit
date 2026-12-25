import os
import subprocess

import numpy as np
import imageio.v2 as imageio

__version__ = "0.6.2"


try:
    # import ezexr
    from skylibs import ezexr
except ImportError as e:
    print("Could not import exr module:", e)

imsave_ldr = imageio.imwrite


def imwrite(data, filename):
    _, ext = os.path.splitext(filename.lower())
    if ext == '.exr':
        ezexr.imwrite(filename, data)
    elif ext in ['.hdr', '.pic']:
        _hdr_write(filename, data)
    else:
        imsave_ldr(filename, np.clip(255.*data, 0, 255).astype('uint8'))


def imsave(filename, data):
    imwrite(data, filename)


def imread(filename, format_="float32"):
    """Reads an image. Supports exr, hdr, cr2, tiff, jpg, png and
    everything SciPy/PIL supports.

    :filename: file path.
    :format_: format in which to return the value. If set to "native", the
              native format of the file will be given (e.g. uint8 for jpg).
    """
    ldr = False
    _, ext = os.path.splitext(filename.lower())

    if ext == '.exr':
        im = ezexr.imread(filename)
    elif ext in ['.hdr', '.pic']:
        im = _hdr_read(filename)
    elif ext in ['.cr2', '.nef', '.raw']:
        im = _raw_read(filename)
    elif ext in ['.tiff', '.tif']:
        try:
            import tifffile as tiff
        except ImportError:
            print('Install tifffile for better tiff support. Fallbacking to '
                  'imageio.')
            im = imageio.imread(filename)
        else:
            im = tiff.imread(filename)
    else:
        im = imageio.imread(filename)
        ldr = True

    if format_ == "native":
        return im
    elif ldr and not 'int' in format_:
        return im.astype(format_) / 255.
    else:
        return im.astype(format_)


def _raw_read(filename):
    """Calls the dcraw program to unmosaic the raw image."""
    fn, _ = os.path.splitext(filename.lower())
    target_file = "{}.tiff".format(fn)
    if not os.path.exists(target_file):
        ret = subprocess.call('dcraw -v -T -4 -t 0 -j {}'.format(filename))
        if ret != 0:
            raise Exception('Could not execute dcraw. Make sure the executable'
                            ' is available.')
    try:
        import tifffile as tiff
    except ImportError:
        raise Exception('Install tifffile to read the converted tiff file.')
    else:
        return tiff.imread(target_file)


def _hdr_write(filename, data, **kwargs):
    """Write a Radiance hdr file.
Refer to the ImageIO API ( http://imageio.readthedocs.io/en/latest/userapi.html
) for parameter description."""

    imageio.imwrite(filename, data, **kwargs)


def read_hdr_exposure(filename):
    """Radiance 헤더의 EXPOSURE 값을 모두 곱해 반환한다. 파일 값 / 이 값 = W/sr/m²."""
    exposure = 1.0
    with open(filename, "rb") as f:
        for _ in range(1024):
            line = f.readline(4096)
            if not line or not line.strip():
                break
            if line.startswith(b"EXPOSURE="):
                exposure *= float(line.split(b"=", 1)[1])
    return exposure


def _hdr_read(filename):
    """Radiance hdr 파일을 읽어 EXPOSURE를 되돌린 RGB float32를 반환한다 (W/sr/m²)."""
    import cv2
    bgr = cv2.imread(filename, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError("Could not read Radiance file: {}".format(filename))
    return bgr[..., ::-1].astype(np.float32) / read_hdr_exposure(filename)


__all__ = ['imwrite', 'imsave', 'imread']
