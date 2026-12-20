"""Quick pipeline checks with artificial patterns, no webcam required."""
import tempfile
import unittest
import numpy as np
import cv2 as cv
from engine import Studio, crop


class TestStudio(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            studio = Studio(folder)
            with self.assertRaises(ValueError):
                studio.train()
            for label, angle in [('Happy', 0), ('Funny', 90)]:
                for i in range(10):
                    pattern = np.zeros((80, 80), np.uint8)
                    cv.ellipse(pattern, (35+i, 40), (27, 8), angle, 0, 360, 255, 3)
                    studio.add(label, pattern)
            with self.assertRaises(ValueError):
                studio.add('Sad', pattern)
            studio.train()
            restored = Studio(folder)
            self.assertEqual(restored.predict(pattern), 'Funny')
            self.assertEqual(restored.predict(pattern.T.copy()), 'Happy')

    def test_empty_frame(self):
        blank = cv.imencode('.png', np.zeros((200, 200), np.uint8))[1]
        with self.assertRaises(ValueError):
            crop(blank.tobytes())
