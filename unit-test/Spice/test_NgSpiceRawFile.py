"""Tests for the parser of the ngspice server mode output, used by the ngspice-subprocess simulator."""

import shutil

import numpy as np
import pytest

from InSpice.Spice.Netlist import Circuit
from InSpice.Spice.NgSpice.RawFile import RawFile
from InSpice.Spice.Simulator import Simulator
from InSpice.Unit import *

####################################################################################################

OLD_HEADER = """
Circuit: {title}

Doing analysis at TEMP = 30.000000 and TNOM = 25.000000

{messages}Title: {title}
Date: Thu Jun  4 23:40:58  2015
Plotname: Operating Point
"""

# Since ngspice 44: the name of the linear solver and a Command line
NEW_HEADER = """
Note: No compatibility mode selected!


Circuit: {title}

Doing analysis at TEMP = 30.000000 and TNOM = 25.000000

Using {solver} as Direct Linear Solver
{messages}Title: {title}
Date: Mon Dec 14 09:13:33  2026
Command: ngspice-47, Build Tue Aug 11 00:00:00 UTC 2026
Plotname: Operating Point
"""

VARIABLES = """Flags: real
No. Variables: 3
No. Points: 0       
Variables:
No. of Data Columns : 3  
\t0\tv(in)\tvoltage
\t1\tv(out)\tvoltage
\t2\ti(v1)\tcurrent
Binary:
"""

DATA = (10., 5., -5e-3)

def make_stdout(header, title='divider', messages='', solver='SPARSE 1.3'):
    text = header.format(title=title, messages=messages, solver=solver) + VARIABLES
    return text.encode('utf-8') + np.array(DATA, dtype='f8').tobytes()

####################################################################################################

@pytest.mark.parametrize('header, solver', [
    (OLD_HEADER, None),
    (NEW_HEADER, 'SPARSE 1.3'),
    (NEW_HEADER, 'KLU'),
])
def test_header(header, solver):
    raw_file = RawFile(make_stdout(header, solver=solver), number_of_points=1)
    assert raw_file.circuit_name == 'divider'
    assert raw_file.title == 'divider'
    assert raw_file.plot_name == 'Operating Point'
    assert raw_file.warnings == []
    assert float(raw_file.temperature) == 30
    assert float(raw_file.nominal_temperature) == 25
    assert [variable.data[0] for variable in raw_file.variables.values()] == list(DATA)

@pytest.mark.parametrize('header', [OLD_HEADER, NEW_HEADER])
def test_warnings(header):
    stdout = make_stdout(header, messages='Warning: first: one\nWarning: second\n')
    raw_file = RawFile(stdout, number_of_points=1)
    assert raw_file.warnings == ['first: one', 'second']
    assert raw_file.title == 'divider'

@pytest.mark.parametrize('header', [OLD_HEADER, NEW_HEADER])
def test_title_with_label(header):
    # The word Warning in a title is not a warning
    raw_file = RawFile(make_stdout(header, title='Warning: lamp'), number_of_points=1)
    assert raw_file.title == 'Warning: lamp'
    assert raw_file.warnings == []

def test_missing_title():
    stdout = make_stdout(NEW_HEADER).replace(b'Title:', b'Oops:')
    with pytest.raises(NameError, match='Title was not found'):
        RawFile(stdout, number_of_points=1)

####################################################################################################

@pytest.mark.skipif(shutil.which('ngspice') is None, reason='ngspice is not installed')
class TestSubprocess:

    def simulation(self):
        circuit = Circuit('RC divider')
        circuit.SinusoidalVoltageSource(
            'input', 'inp', circuit.gnd,
            dc_offset=2, offset=2, ac_magnitude=1, amplitude=1, frequency=1@u_kHz,
        )
        circuit.R(1, 'inp', 'out', 1@u_kOhm)
        circuit.R(2, 'out', circuit.gnd, 1@u_kOhm)
        circuit.C(1, 'out', circuit.gnd, 1@u_nF)
        simulator = Simulator.factory(simulator='ngspice-subprocess')
        return simulator.simulation(circuit, temperature=25, nominal_temperature=25)

    def test_operating_point(self):
        analysis = self.simulation().operating_point()
        assert float(analysis.out[0]) == pytest.approx(1)

    def test_dc(self):
        analysis = self.simulation().dc(Vinput=slice(0, 5, 1))
        np.testing.assert_allclose(np.array(analysis.out), np.arange(6) / 2, atol=1e-9)

    def test_ac(self):
        analysis = self.simulation().ac(
            start_frequency=1@u_Hz, stop_frequency=100@u_Hz, number_of_points=5, variation='dec')
        assert abs(np.array(analysis.out)[0]) == pytest.approx(.5, rel=1e-3)

    def test_transient(self):
        analysis = self.simulation().transient(step_time=10@u_us, end_time=1@u_ms)
        assert float(analysis.time[-1]) == pytest.approx(1e-3)
        assert np.array(analysis.out).max() == pytest.approx(1.5, rel=1e-2)

    def test_dc_sensitivity(self):
        analysis = self.simulation().dc_sensitivity('V(out)')
        # V(out) = Vinput/2
        assert float(analysis.elements['vinput'][0]) == pytest.approx(.5)
