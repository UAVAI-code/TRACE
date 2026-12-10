"""Regression cases for regional pairing and the ensemble aggregation order."""
import unittest
import numpy as np

from trace_hsi.regional import aggregate_regional_tables


def example_tables():
    tables = np.zeros((2, 3, 2, 4, 4))
    for member in range(2):
        tables[member, 0, 0, 0, 0] = 1
        tables[member, 0, 1, 3, 3] = 1
        tables[member, 1, 0, 3, 0] = 1
        tables[member, 1, 1, 0, 3] = 1
    tables[0, 2, :, 3, 3] = 1
    tables[1, 2, :, 0, 0] = 1
    return tables


class RegionalTests(unittest.TestCase):
    def test_same_marginals_different_overlap(self):
        result = aggregate_regional_tables(example_tables(), [.5, .5])
        np.testing.assert_allclose(result['joint_failure_area'][:2], [.5, 0])
        np.testing.assert_allclose(result['joint_qualified_area'][:2], [.5, 0])
        np.testing.assert_allclose(result['pooled_product_joint_failure_area'][:2], [.25, .25])
        np.testing.assert_allclose(result['aggregate_table'][0].sum(0), result['aggregate_table'][1].sum(0))
        np.testing.assert_allclose(result['aggregate_table'][0].sum(1), result['aggregate_table'][1].sum(1))

    def test_products_precede_ensemble_average(self):
        result = aggregate_regional_tables(example_tables(), [.5, .5])
        self.assertAlmostEqual(result['pooled_product_joint_failure_area'][2], .5)
        table = result['aggregate_table'][2]
        wrong_order = table.sum(0)[2:].sum() * table.sum(1)[2:].sum()
        self.assertAlmostEqual(wrong_order, .25)

    def test_unequal_area_weights(self):
        result = aggregate_regional_tables(example_tables(), [.25, .75])
        np.testing.assert_allclose(result['joint_failure_area'], [.75, 0, .5])
        np.testing.assert_allclose(result['joint_qualified_area'], [.25, 0, .5])
        np.testing.assert_allclose(result['pooled_product_joint_failure_area'], [.5625, .1875, .5])

    def test_all_nine_tolerance_pairs(self):
        tables = np.zeros((1, 1, 1, 4, 4))
        tables[0, 0, 0, 1, 2] = 1  # u in (.01,.02], v in (.02,.05]
        for u in [.01, .02, .05]:
            for v in [.01, .02, .05]:
                result = aggregate_regional_tables(tables, [1], estimation_tolerance=u, spatial_tolerance=v)
                self.assertEqual(result['joint_failure_area'][0], float(u == .01 and v < .05))
                self.assertEqual(result['joint_qualified_area'][0], float(u >= .02 and v == .05))

    def test_rejects_invalid_weights(self):
        for weights in [[.2, .2], [-.5, 1.5], [float('nan'), .5], [1, 0, 0]]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                aggregate_regional_tables(example_tables(), weights)

    def test_rejects_unsupported_limits_and_invalid_tables(self):
        for limit in [.03, -1, float('nan')]:
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                aggregate_regional_tables(example_tables(), [.5, .5], estimation_tolerance=limit)
        with self.assertRaises(ValueError):
            aggregate_regional_tables(example_tables() * .5, [.5, .5])


if __name__ == '__main__':
    unittest.main()
