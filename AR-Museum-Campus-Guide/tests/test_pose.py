import unittest
import numpy as np
from app.pose_estimation import marker_object_points

class PoseGeometryTests(unittest.TestCase):
    def test_marker_corners_have_expected_size(self):
        points = marker_object_points(0.10)
        self.assertEqual(points.shape, (4, 3))
        self.assertAlmostEqual(float(points[0, 0]), -0.05, places=6)
        self.assertAlmostEqual(float(points[1, 0]), 0.05, places=6)
        self.assertTrue(np.allclose(points[:, 2], 0.0))

if __name__ == "__main__":
    unittest.main()
