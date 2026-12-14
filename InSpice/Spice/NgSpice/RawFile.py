####################################################################################################
#
# InSpice - A Spice Package for Python
# Copyright (C) 2017 Fabrice Salvaire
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

import os

from InSpice.Probe.WaveForm import NoiseAnalysis
from ..RawFile import VariableAbc, RawFileAbc

####################################################################################################

"""This module provide tools to read the output of Ngspice.

Header

.. code::

    Circuit: 230V Rectifier

    Doing analysis at TEMP = 25.000000 and TNOM = 25.000000

    Using SPARSE 1.3 as Direct Linear Solver
    Title: 230V Rectifier
    Date: Thu Jun  4 23:40:58  2015
    Command: ngspice-47, Build Tue Aug 11 00:00:00 UTC 2026
    Plotname: Transient Analysis
    Flags: real
    No. Variables: 6
    No. Points: 0
    Variables:
    No. of Data Columns : 6
            0       time    time
            1       v(in)   voltage
            ...
            5       i(vinput)       current
    Binary:

The *Using ... as Direct Linear Solver* and *Command* lines are only written since ngspice 44.

Operating Point
Node voltages and source branch currents:

 * v(node_name)
 * i(vname)

Sensitivity Analysis

 * v({element})
 * v({element}_{parameter})
 * v(v{source})

DC

 * v(v-sweep)
 * v({node})
 * i(v{source})

AC
Frequency, node voltages and source branch currents:

 * frequency
 * v({node})
 * i(v{name})

Noise Analysis

Ngspice writes two plots, where the second one starts at the *Title* line.  The second one is
missing for a single frequency.  The input noise is a current if the source is a current source.

Noise Spectral Density Curves

 * frequency
 * onoise_spectrum
 * inoise_spectrum
 * onoise_{element}_{contribution}

Integrated Noise

 * v(onoise_total)
 * v(inoise_total) or i(inoise_total)
 * v(onoise_total_{element}_{contribution})

Transient Analysis
Time, node voltages and source branch currents:

 * time
 * v({node})
 * i(v{source})

"""

# * v({element}:bv_max)
# * i(e.xdz1.ev1)

####################################################################################################

import logging

####################################################################################################

_module_logger = logging.getLogger(__name__)

####################################################################################################

# Fixme: self._

class Variable(VariableAbc):

    ##############################################

    def is_voltage_node(self):
        return self.name.startswith('v(')

    ##############################################

    def is_branch_current(self):
        # source branch current
        return self.name.startswith('i(')

    ##############################################

    def is_voltage_noise(self):
        return self._type in ('voltage', 'voltage-density') and not self.is_internal_parameter

    ##############################################

    def is_current_noise(self):
        return self._type in ('current', 'current-density') and not self.is_internal_parameter

    ##############################################

    @property
    def simplified_name(self):

        if self.is_voltage_node() or self.is_branch_current():
            return self.name[2:-1]
        else:
            return self.name

####################################################################################################

class RawFile(RawFileAbc):

    """ This class parse the stdout of ngspice and the raw data output.

    Public Attributes:

      :attr:`circuit`
        same as title

      :attr:`data`

      :attr:`date`

      :attr:`flags`
        'real' or 'complex'

      :attr:`number_of_points`

      :attr:`number_of_variables`

      :attr:`plot_name`
        AC Analysis, Operating Point, Sensitivity Analysis, DC transfer characteristic

      :attr:`temperature`

      :attr:`title`

      :attr:`variables`

      :attr:`warnings`

    """

    _logger = _module_logger.getChild('RawFile')

    _variable_cls = Variable

    # There is no unit for V/sqrt(Hz) and A/sqrt(Hz)
    _name_to_unit = RawFileAbc._name_to_unit | {
        'voltage-density': None,
        'current-density': None,
    }

    ##############################################

    @classmethod
    def read_plots(cls, stdout, numbers_of_points):

        """ Read the successive plots in stdout, where *numbers_of_points* gives the number of points of
        each plot.

        Return a list of :obj:`RawFile` instances.
        """

        plots = []
        for number_of_points in numbers_of_points:
            plot = cls(stdout, number_of_points, previous_plot=plots[-1] if plots else None)
            stdout = plot.unread_data
            plots.append(plot)
        return plots

    ##############################################

    def __init__(self, stdout, number_of_points, previous_plot=None):

        self.number_of_points = number_of_points
        self._previous_plot = previous_plot

        raw_data = self._read_header(stdout)
        self._read_variable_data(raw_data)
        # self._to_analysis()

        # The next plot, if any, follows the data of this one
        self.unread_data = raw_data[8*self.number_of_columns*self.number_of_points:]

        self._simulation = None

    ##############################################

    def _read_header(self, stdout):

        """ Parse the header """

        binary_line = b'Binary:' + os.linesep.encode('ascii')
        binary_location = stdout.find(binary_line)
        if binary_location < 0:
            raise NameError('Cannot locate binary data')
        raw_data_start = binary_location + len(binary_line)
        # self._logger.debug(os.linesep + stdout[:raw_data_start].decode('utf-8'))
        header_lines = stdout[:binary_location].splitlines()
        raw_data = stdout[raw_data_start:]
        if self._previous_plot is None:
            # Skip informational "Note:" lines from newer ngspice versions
            for i, line in enumerate(header_lines):
                if line.startswith(b'Circuit:'):
                    header_lines = header_lines[i:]
                    break
        header_line_iterator = iter(header_lines)

        if self._previous_plot is None:
            self.circuit_name = self._read_header_field_line(header_line_iterator, 'Circuit')
            self.temperature, self.nominal_temperature = self._read_temperature_line(header_line_iterator)
        else:
            # These lines are only written for the first plot
            self.circuit_name = self._previous_plot.circuit_name
            self.temperature = self._previous_plot.temperature
            self.nominal_temperature = self._previous_plot.nominal_temperature
        self.warnings, self.title = self._read_messages_and_title(header_line_iterator)
        for warning in self.warnings:
            self._logger.warning(warning)
        self.date = self._read_header_field_line(header_line_iterator, 'Date')
        # Skip the simulator version, which is written since ngspice 44
        header_line_iterator = (line for line in header_line_iterator if not line.startswith(b'Command:'))
        self.plot_name = self._read_header_field_line(header_line_iterator, 'Plotname')
        self.flags = self._read_header_field_line(header_line_iterator, 'Flags')
        self.number_of_variables = int(self._read_header_field_line(header_line_iterator, 'No. Variables'))
        self._read_header_field_line(header_line_iterator, 'No. Points')
        self._read_header_field_line(header_line_iterator, 'Variables', has_value=False)
        self._read_header_field_line(header_line_iterator, 'No. of Data Columns ')
        self._read_header_variables(header_line_iterator)

        return raw_data

    ##############################################

    def _read_messages_and_title(self, header_line_iterator):

        """ Read the messages printed by the analysis up to the title of the raw file.

        Ngspice prints a varying set of messages here, e.g. the name of the linear solver since
        version 44. Only the warnings are relevant, thus the other ones are just logged.

        Return the list of warnings and the title.
        """

        warnings = []
        for line in header_line_iterator:
            line = line.decode('utf-8')
            label, _, value = line.partition(':')
            if label == 'Title':
                return warnings, value.strip()
            elif label == 'Warning':
                warnings.append(value.strip())
            elif line:
                self._logger.debug(line)
        raise NameError("Title was not found in the header")

    ##############################################

    def fix_case(self):

        """ Ngspice return lower case names. This method fixes the case of the variable names. """

        circuit = self.circuit
        element_translation = {element.lower():element for element in circuit.element_names}
        node_translation = {node.lower():node for node in circuit.node_names}
        for variable in self.variables.values():
            variable.fix_case(element_translation, node_translation)

    ##############################################

    def to_analysis(self):

        if self.plot_name.startswith(('Noise Spectral Density Curves', 'Integrated Noise')):
            return self._to_noise_analysis()
        else:
            return super().to_analysis()

    ##############################################

    def _to_noise_analysis(self):

        frequency = None
        spectrum = None
        if 'frequency' in self.variables:
            frequency = self.variables['frequency'].to_waveform(to_real=True)
        elif self._previous_plot is not None:
            self._previous_plot.simulation = self.simulation
            spectrum = self._previous_plot.to_analysis()

        variables = self.variables.values()
        return NoiseAnalysis(
            simulation=self.simulation,
            frequency=frequency,
            nodes=[variable.to_waveform(frequency) for variable in variables if variable.is_voltage_noise()],
            branches=[variable.to_waveform(frequency) for variable in variables if variable.is_current_noise()],
            internal_parameters=self.internal_parameters(),
            spectrum=spectrum,
        )

    ##############################################

    def _to_dc_analysis(self):

        if 'v(v-sweep)' in self.variables:
            sweep_variable = self.variables['v(v-sweep)']
        elif 'v(i-sweep)' in self.variables:
            sweep_variable = self.variables['v(i-sweep)']
        else:
            #
            raise NotImplementedError

        return super()._to_dc_analysis(sweep_variable)
