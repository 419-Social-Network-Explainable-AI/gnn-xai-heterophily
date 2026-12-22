"""
Güven aralığının elle kontrolü. Çalıştırma: cd /scripts && python -m unittest test_accuracy_table -v
"""
import unittest

from accuracy_table import mean_ci


class TestMeanCI(unittest.TestCase):
    def test_against_hand_calculation(self):
        values = [0.80, 0.82, 0.79, 0.81, 0.83, 0.78, 0.80, 0.82, 0.81, 0.79]
        # Elle: ortalama = 8,05 / 10 = 0,805
        #       sapmaların kareleri toplamı = 0,00225, varyans = 0,00225 / 9 = 0,00025
        #       standart hata = √(0,00025 / 10) = √0,000025 = 0,005
        #       t(0,975; sd = 9) = 2,262 (t tablosu), yarı genişlik = 2,262 × 0,005 = 0,01131
        mean, half = mean_ci(values)
        self.assertAlmostEqual(mean, 0.805, places=9)
        self.assertAlmostEqual(half, 0.01131, places=5)


if __name__ == "__main__":
    unittest.main()
