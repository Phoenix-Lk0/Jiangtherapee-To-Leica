import struct
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import imagecodecs
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import linear_dng


def private_gain_map(shape):
    data = bytearray(b'JCam\0N7Lens\x01\x00\x01\x01\x02')
    data += struct.pack('>I', 4)
    for (row, col), gain in zip(np.ndindex(2, 2), (1.25, 1.5, 2.5, 1.75)):
        block = struct.pack('>10I4dIf', row, col, *shape, 0, 1, 2, 2, 1, 1, 1., 1., 0., 0., 1, gain)
        data += struct.pack('>4I', 9, 0, 0, len(block)) + block
    return bytes(data)


def write_dng(path, image, *, lens=b'', compressed=False):
    matrix = np.rint(linear_dng.XYZ_SRGB * 1000000).astype(int).ravel()
    rationals = tuple(entry for value in matrix for entry in (int(value), 1000000))
    tags = [(50706, 'B', 4, (1, 4, 0, 0), False),
            (50714, 'H', 3, (8192,) * 3, False),
            (50717, 'H', 3, (65535,) * 3, False),
            (50721, '2i', 9, rationals, False),
            (50728, '2I', 3, (1, 1) * 3, False),
            (50730, '2i', 1, (1, 1), False)]
    if lens:
        tags.append((50740, 'B', len(lens), lens, False))
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((8, 8, 3), 'u1'), photometric='rgb', subfiletype=1,
                     subifds=1, software='JCam N7 V5', metadata=None, extratags=tags)
        raw = image
        if compressed:
            raw = (imagecodecs.jpeg_encode(image[y:y+16], lossless=True, bitspersample=16,
                                          colorspace='RGB', outcolorspace='RGB')
                   for y in range(0, len(image), 16))
        writer.write(raw, shape=image.shape, dtype=image.dtype, rowsperstrip=16,
                     photometric=34892, compression=7 if compressed else 1,
                     metadata=None, extratags=tags[1:3])


class LinearDng(unittest.TestCase):
    def test_n7_strips_and_highlight_order_match_at_preview_and_export_size(self):
        shape = (64, 96)
        codes = np.full((*shape, 3), (17000, 15000, 12000), dtype='u2')
        codes[20:42, 32:64] = (60000, 65535, 65535)
        with tempfile.TemporaryDirectory() as folder:
            plain, shaded = (Path(folder) / (stem + '.dng') for stem in ('plain', 'shaded'))
            write_dng(plain, codes)
            write_dng(shaded, codes, lens=private_gain_map(shape), compressed=True)
            base, _ = linear_dng.read(plain, None, lambda: False)
            full, edge = linear_dng.read(shaded, None, lambda: False)
            preview, _ = linear_dng.read(shaded, 48, lambda: False)
            self.assertEqual(edge, 96)
            np.testing.assert_allclose(base[0, 0], 2 * (codes[0, 0].astype(float) - 8192) / (65535 - 8192), atol=2e-6)
            np.testing.assert_allclose(full, base * [1.25, 2., 1.75], atol=3e-6)
            np.testing.assert_allclose(preview, cv2.resize(full, (48, 32), interpolation=cv2.INTER_AREA), atol=2e-6)


if __name__ == '__main__':
    unittest.main()
