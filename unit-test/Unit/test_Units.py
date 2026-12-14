####################################################################################################
#
# InSpice - A Spice Package for Python
# Copyright (C) 2014 Fabrice Salvaire
# Copyright (C) 2025 Innovoltive
# Modified by Innovoltive on April 18, 2025
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
####################################################################################################

####################################################################################################

import math
import unittest

import numpy as np
from numpy import testing as np_test

####################################################################################################

import InSpice.Logging.Logging as Logging
logger = Logging.setup_logging()

####################################################################################################

from InSpice.Unit import *
from InSpice.Unit.SiUnits import *
from InSpice.Unit.Unit import *

import InSpice.Unit.Unit as _Unit

####################################################################################################

class TestUnits(unittest.TestCase):

    ##############################################

    # @unittest.skip('')
    def test_unit_prefix(self):

        # for unit_prefix in UnitPrefixMetaclass.prefix_iter():
        #     print(repr(unit_prefix))
        for power in range(-24, 25, 3):
            self.assertEqual(UnitPrefixMetaclass.get(power).power, power)
        self.assertEqual(UnitPrefixMetaclass.get(3).prefix, 'k')
        self.assertEqual(_Unit._zero_power.power, 0)

    ##############################################

    # @unittest.skip('')
    def test_unit_prefix_shortcut(self):

        self.assertEqual(micro(1).power.power, -6)

    ##############################################

    # @unittest.skip('')
    def test_si_derived_unit(self):

        self.assertEqual(SiDerivedUnit().is_unit_less(), True)
        self.assertEqual(bool(SiDerivedUnit()), False)

        si_power1 = SiDerivedUnit('m')
        si_power2 = SiDerivedUnit('s')

        self.assertEqual(bool(si_power1), True)

        self.assertEqual(si_power1, SiDerivedUnit(powers={'m': 1}))
        self.assertEqual(si_power2, SiDerivedUnit(powers={'s': 1}))

        self.assertEqual(si_power1.is_base_unit(), True)
        self.assertEqual((si_power1 * si_power2).is_base_unit(), False)

        self.assertEqual(si_power1.reciprocal(), SiDerivedUnit(powers={'m': -1}))
        self.assertEqual(si_power1 * si_power2, SiDerivedUnit(powers={'m': 1, 's': 1}))
        self.assertEqual(si_power1 / si_power2, SiDerivedUnit(powers={'m': 1, 's': -1}))

        self.assertEqual(si_power1 * si_power2, SiDerivedUnit('m*s'))
        self.assertEqual(si_power1 / si_power2, SiDerivedUnit('m*s^-1'))

        self.assertEqual(str(si_power1 / si_power2), 'm*s^-1')

    ##############################################

    # @unittest.skip('')
    def test_units(self):

        self.assertEqual(float(kilo(1)), 1000.)
        self.assertEqual(kilo(1), 1000.)

        self.assertTrue(kilo(1))
        self.assertFalse(kilo(0))

        self.assertEqual(kilo(1), kilo(1))
        self.assertNotEqual(kilo(1), kilo(2))

        self.assertEqual(+kilo(1), kilo(1))
        self.assertEqual(-kilo(1), kilo(-1))
        self.assertEqual(kilo(1) + kilo(2), kilo(3))
        self.assertEqual(kilo(2) - kilo(1), kilo(1))
        self.assertEqual(kilo(1) + unit_value(2), kilo(1.002))
        self.assertEqual(kilo(1) + milli(2000), kilo(1.002))

        self.assertEqual(kilo(2) * kilo(3), mega(6))
        self.assertEqual(kilo(2) * 3, kilo(6))
        self.assertEqual(kilo(6) / kilo(3), unit_value(2))
        self.assertEqual(kilo(6) / 3, kilo(2))
        self.assertEqual(3 * kilo(2), kilo(6))

        self.assertEqual(kilo(2)**3, giga(8))

        self.assertTrue(kilo(1) < kilo(2))
        self.assertTrue(kilo(1) <= kilo(1))
        self.assertTrue(kilo(2) > kilo(1))
        self.assertTrue(kilo(1) >= kilo(1))

        self.assertEqual(kilo(2).reciprocal(), 1/2000.)

    ##############################################

    # @unittest.skip('')
    def test_float_cast(self):

        self.assertEqual(kilo(1) + 2, 1002.)
        self.assertEqual(2 + kilo(1), 1002.)
        self.assertEqual(kilo(1) - 2, 998.)
        self.assertEqual(2 - kilo(1), -998.)

        self.assertEqual(math.sqrt(kilo(10)), 100)

        array1 = np.array([1., 2., 3.])
        np_test.assert_almost_equal(kilo(1) * array1, array1 * 1000.)
        np_test.assert_almost_equal(array1 * kilo(1), array1 * 1000.)
        np_test.assert_almost_equal(kilo(1) / array1, 1000. / array1)
        np_test.assert_almost_equal(kilo(1) // array1, 1000. // array1)
        np_test.assert_almost_equal(array1 / kilo(1), array1 / 1000.)
        np_test.assert_almost_equal(array1 // kilo(1), array1 // 1000.)

    ##############################################

    # @unittest.skip('')
    def test_unit_str(self):

        self.assertEqual(str(u_kHz(123.4)), '123.4 kHz')
        self.assertEqual(str(u_MHz(123.4)), '123.4 MHz')

        self.assertEqual(kilo(1).str_spice(), '1k')
        self.assertEqual(u_MHz(123.4).str_spice(), '123.4MegHz')

    ##############################################

    def _test_canonise(self, unit, string):

        self.assertEqual(unit.canonise().str_spice(), string)

    ##############################################

    # @unittest.skip('')
    def test_canonisation(self):

        self._test_canonise(unit_value(-.0009), '-900.0u')
        self._test_canonise(unit_value(-.001), '-1.0m')
        self._test_canonise(unit_value(.0009999), '999.9u')
        self._test_canonise(unit_value(.001), '1.0m')
        self._test_canonise(unit_value(.010), '10.0m')
        self._test_canonise(unit_value(.100), '100.0m')
        self._test_canonise(unit_value(.999), '999.0m')
        self._test_canonise(kilo(.0001), '100.0m')
        self._test_canonise(kilo(.001), '1.0')
        self._test_canonise(kilo(.100), '100.0')
        self._test_canonise(kilo(.999), '999.0')
        self._test_canonise(kilo(1), '1k') # Fixme: .0
        self._test_canonise(kilo(1000), '1.0Meg')

    ##############################################

    # @unittest.skip('')
    def test_unit_conversion(self):

        # for units in UnitMetaclass._hash_map.values():
        #     print(units, [x for x in units if x.is_default_unit()])

        self.assertEqual(u_V(10) / u_A(2), u_Ω(5))
        self.assertEqual(u_Ω(5) * u_A(2), u_V(10))

        self.assertEqual(u_ms(20).reciprocal(), u_Hz(50))
        self.assertEqual(u_Hz(50).reciprocal(), u_ms(20))
        self.assertEqual(u_Hz(50).reciprocal(), u_ms(20))

    ##############################################

    # @unittest.skip('')
    def test_validation(self):

        self.assertEqual(as_Hz(50), u_Hz(50))
        self.assertEqual(as_Hz(u_kHz(100)), u_kHz(100))
        self.assertEqual(as_Hz(u_kHz(100)).prefixed_unit.power.power, 3) # Fixme: API ...
        with self.assertRaises(UnitError):
            as_Hz(u_A(1))

    ##############################################

    # @unittest.skip('')
    def test_frequency_mixin(self):

        self.assertEqual(Frequency(50).period, u_s(1/50.))
        self.assertEqual(u_Hz(50).period, u_s(1/50.))
        self.assertEqual(Frequency(50).pulsation, 2*math.pi*50)
        self.assertEqual(Period(1/50.).frequency, u_Hz(50.))
        self.assertEqual(u_s(1/50.).frequency, u_Hz(50.))
        self.assertEqual(Period(1/50.).pulsation, 2*math.pi*50)

    ##############################################

    # @unittest.skip('')
    def test_list_ctor(self):

        self.assertEqual(u_mV((1, 2)), [u_mV(x) for x in range(1, 3)])
        self.assertEqual(u_mV([1, 2]), [u_mV(x) for x in range(1, 3)])
        self.assertEqual(u_mV(range(3)), [u_mV(x) for x in range(3)])

    ##############################################

    # @unittest.skip('')
    def test_matmul_syntax(self):

        self.assertEqual(1@u_kΩ, 1000.)
        self.assertEqual(1 @u_kΩ, 1000.)
        self.assertEqual(1 @ u_kΩ, 1000.)
        self.assertEqual((1, 2)@u_mV, u_mV((1, 2)))

    ##############################################

    @staticmethod
    def _test_unit_values(values, true_array):

        np_test.assert_almost_equal(values.as_ndarray(True), true_array)

    ##############################################

    # @unittest.skip('')
    def test_numpy_units(self):

        np_array1 = np.arange(10)
        array1 = u_mV(np_array1)
        np_true_array1 = np_array1 / 1000
        print(array1)
        self._test_unit_values(array1, np_true_array1)

        _slice = slice(1, 5)
        view1 = array1[_slice]
        print(view1)
        self._test_unit_values(view1, np_true_array1[_slice])

        scalar1 = array1[1]
        print(scalar1)
        self.assertEqual(scalar1, u_mV(1))

        # Fixme: clone !!!
        array2 = u_mV(np.array(np_array1))
        scalar2 = u_mV(10)
        array2[1] = scalar2
        print(array2)
        self.assertEqual(array2[1], scalar2)
        # array2[1] = scalar1

        # negative
        array = - array1
        print('>'*10, array1, array, np_true_array1)
        self._test_unit_values(array, - np_true_array1)

        # multiply scalar
        array = array1 * 2
        print(array)
        self._test_unit_values(array, np_true_array1 * 2)

        # array = np.sin(array1)
        # print(array)
        # self._test_unit_values(array, np.sin(np_true_array1))

        # add
        array = array1 + array1
        print(array)
        self._test_unit_values(array, np_true_array1 * 2)

        # subtract
        array -= array1
        print(array)
        self._test_unit_values(array, np_true_array1)

        # divide scalar
        array = array1 / u_kΩ(10)
        print(array)
        self.assertEqual(array.unit, u_A(0).unit)
        self._test_unit_values(array, np_true_array1 / 10**4)

        # square
        array = np.square(array1)
        print(array)
        self.assertEqual(array.unit, u_V(0).unit.square())
        self._test_unit_values(array, np.square(np_true_array1)) # Fixme: handle prefix

        # power
        power = 5
        array = np.power(array1, power)
        print(array)
        self.assertEqual(array.unit, u_V(0).unit.power(power))
        np_test.assert_allclose(array.as_ndarray(True), np.power(np_true_array1, power))

    ##############################################

    def assert_values(self, values, expected, unit):
        self.assertIsInstance(values, UnitValues)
        self.assertEqual(str(values.prefixed_unit), str(unit))
        np_test.assert_allclose(np.array(values), expected, rtol=1e-12)

    ##############################################

    def test_numpy_prefix(self):

        array = np.array([1., 2., 4.])
        volts = u_V(array)
        millivolts = u_mV(array)

        # value with another prefix
        self.assert_values(volts + 500@u_mV, array + .5, 'V')
        self.assert_values(volts - 500@u_mV, array - .5, 'V')
        self.assert_values(millivolts + 1@u_V, array + 1000, 'mV')
        self.assert_values(millivolts + 1@u_mV, array + 1, 'mV')
        self.assert_values(np.maximum(volts, 3000@u_mV), [3, 3, 4], 'V')
        self.assertEqual(list(volts > 1500@u_mV), [False, True, True])
        self.assertEqual(list(millivolts < 2@u_mV), [True, False, False])
        with self.assertRaises(UnitError):
            volts + 1@u_mA

    ##############################################

    def test_numpy_operand_order(self):

        array = np.array([1., 2., 4.])
        other = np.array([10., 20., 30.])
        volts = u_V(array)
        millivolts = u_mV(array)

        # number and array without unit
        for left in (2, 2.5, np.float64(2), other):
            self.assert_values(left * volts, left * array, 'V')
            self.assert_values(left * millivolts, left * array, 'mV')
            for values, scale in ((volts, 1), (millivolts, 1e-3)):
                result = left / values
                self.assertEqual(result.unit, u_V(0).unit.reciprocal())
                np_test.assert_allclose(np.array(result), left / (array * scale))
            for function in (np.add, np.subtract, np.maximum):
                with self.assertRaises(ValueError):
                    function(left, volts)
                with self.assertRaises(ValueError):
                    function(volts, left)

        # value with a unit
        self.assert_values(5@u_V - volts, 5 - array, 'V')
        self.assert_values(5000@u_mV - volts, 5 - array, 'V')
        self.assert_values(5@u_V + millivolts, 5000 + array, 'mV')
        self.assert_values((2@u_A) * volts, 2 * array, 'W')
        self.assert_values((2@u_mA) * volts, 2e-3 * array, 'W')
        self.assert_values((2@u_V) / u_A(array), 2 / array, 'Ω')
        self.assert_values((2@u_V) * u_A(np.array([3.])), [6], 'W')   # size 1, e.g. an operating point
        self.assert_values(sum([volts, volts], 0@u_V), 2 * array, 'V')
        with self.assertRaises(UnitError):
            2@u_A - volts

        # output argument
        result = np.array(other)
        result *= volts
        np_test.assert_allclose(result, other * array)

    ##############################################

    def test_power(self):

        volt = u_V(1).unit
        volt2 = (u_V(1) * u_V(1)).unit

        def check(value, expected, unit):
            self.assertAlmostEqual(float(value) / expected, 1, places=12)
            self.assertEqual(value.unit, unit)

        value = 2@u_mV
        check(value**2, 4e-6, volt2)
        check(value**2., 4e-6, volt2)
        check(value**-1, 500, volt.reciprocal())
        check((value**2)**.5, 2e-3, volt)
        check((20@u_mA)**2 * (1@u_kΩ), .4, u_W(1).unit)
        check((2@u_ms)**-1, 500, u_Hz(1).unit)

        alias = value
        value **= 2
        check(value, 4e-6, volt2)
        check(alias, 2e-3, volt)

    ##############################################

    def test_numpy_power(self):

        array = np.array([2., 3., 5.])
        volt = u_V(1).unit
        volt2 = (u_V(1) * u_V(1)).unit

        def check(values, expected, unit):
            np_test.assert_allclose(values.as_ndarray(True), expected, rtol=1e-12)
            self.assertEqual(values.unit, unit)

        for unit, scale in ((u_V, 1), (u_mV, 1e-3)):
            true_array = array * scale
            values = unit(array.copy())
            check(values**2, true_array**2, volt2)
            check(values**2., true_array**2, volt2)
            check(np.power(values, 2), true_array**2, volt2)
            check(values**3, true_array**3, volt.power(3))
            check(values**-1, 1 / true_array, volt.reciprocal())
            check(np.sqrt(values**2) + values, 2 * true_array, volt)
            check(np.var(values), np.var(true_array), volt2)
            check(np.std(values), np.std(true_array), volt)

            # in place
            for power in (2, 3):
                result = unit(array.copy())
                result **= power
                check(result, true_array**power, volt.power(power))

        result = u_mV(array * 1000)
        result -= u_V(np.ones(3))
        check(result, array - 1, volt)

####################################################################################################

if __name__ == '__main__':
    unittest.main()
