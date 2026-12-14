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

def make_noise_stdout(frequencies, input_type='voltage', totals=True):
    """Return the stdout for noise, where the densities and the totals have distinct values."""
    header = NEW_HEADER.format(title='noise', messages='', solver='SPARSE 1.3')
    spectrum = np.array([(f, 10*f, 20*f) for f in frequencies], dtype='f8')
    stdout = (
        header.replace('Operating Point', 'Noise Spectral Density Curves') +
        'Flags: real\nNo. Variables: 3\nNo. Points: 0       \nVariables:\nNo. of Data Columns : 3  \n'
        '\t0\tfrequency\tfrequency\tgrid=3\n'
        '\t1\tonoise_spectrum\tvoltage-density\n'
        f'\t2\tinoise_spectrum\t{input_type}-density\n'
        'Binary:\n'
    ).encode('utf-8') + spectrum.tobytes()
    if totals:
        stdout += (
            # The second plot starts at the title
            header[header.index('Title:'):].replace('Operating Point', 'Integrated Noise') +
            'Flags: real\nNo. Variables: 2\nNo. Points: 0       \nVariables:\nNo. of Data Columns : 2  \n'
            '\t0\tv(onoise_total)\tvoltage\n'
            f'\t1\t{"v" if input_type == "voltage" else "i"}(inoise_total)\t{input_type}\n'
            'Binary:\n'
        ).encode('utf-8') + np.array((3., 4.), dtype='f8').tobytes()
    return stdout

@pytest.mark.parametrize('input_type', ['voltage', 'current'])
def test_noise(input_type):
    frequencies = (1., 10., 100.)
    plots = RawFile.read_plots(make_noise_stdout(frequencies, input_type), [3, 1])
    assert [plot.plot_name for plot in plots] == ['Noise Spectral Density Curves', 'Integrated Noise']
    assert [plot.circuit_name for plot in plots] == ['noise']*2
    assert [float(plot.temperature) for plot in plots] == [30]*2
    assert plots[-1].unread_data == b''

    plots[-1].simulation = 'simulation'
    analysis = plots[-1].to_analysis()
    spectrum = analysis.spectrum
    # The input noise is a current for a current source
    input_total = analysis.nodes if input_type == 'voltage' else analysis.branches
    input_spectrum = spectrum.nodes if input_type == 'voltage' else spectrum.branches
    assert analysis.simulation == spectrum.simulation == 'simulation'
    assert analysis.frequency is None
    assert float(analysis.nodes['onoise_total'][0]) == 3
    assert float(input_total['inoise_total'][0]) == 4
    assert list(np.array(spectrum.frequency)) == list(frequencies)
    assert list(np.array(spectrum.nodes['onoise_spectrum'])) == [10, 100, 1000]
    assert list(np.array(input_spectrum['inoise_spectrum'])) == [20, 200, 2000]

def test_noise_single_frequency():
    # There is no integrated noise
    plots = RawFile.read_plots(make_noise_stdout([10.], totals=False), [1])
    plots[-1].simulation = 'simulation'
    analysis = plots[-1].to_analysis()
    assert list(np.array(analysis.frequency)) == [10]
    assert analysis.spectrum is analysis
    assert list(np.array(analysis.onoise_spectrum)) == [100]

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

####################################################################################################

def has_ngspice_shared():
    try:
        Simulator.factory(simulator='ngspice-shared')
        return True
    except Exception:
        return False

@pytest.mark.skipif(
    shutil.which('ngspice') is None or not has_ngspice_shared(),
    reason='ngspice and its shared library are not installed',
)
class TestNoiseSimulation:

    """Compare the noise analysis of the subprocess and shared library simulators."""

    def noise(self, simulator, current=False, **kwargs):
        circuit = Circuit('RC noise')
        if current:
            circuit.SinusoidalCurrentSource('input', circuit.gnd, 'inp', ac_magnitude=1)
        else:
            circuit.SinusoidalVoltageSource('input', 'inp', circuit.gnd, ac_magnitude=1)
        circuit.R(1, 'inp', 'out', 1@u_kOhm)
        circuit.R(2, 'out', circuit.gnd, 1@u_kOhm)
        circuit.C(1, 'out', circuit.gnd, 1@u_uF)
        simulation = Simulator.factory(simulator=simulator).simulation(
            circuit, temperature=25, nominal_temperature=25)
        parameters = dict(
            output_node='out', ref_node=0, src='Iinput' if current else 'Vinput',
            variation='dec', points=5, start_frequency=1, stop_frequency=1000,
        )
        return simulation.noise(**(parameters | kwargs))

    @staticmethod
    def assert_same(analysis1, analysis2):
        for attribute in ('nodes', 'branches'):
            waveforms1, waveforms2 = [getattr(x, attribute) for x in (analysis1, analysis2)]
            assert waveforms1.keys() == waveforms2.keys()
            for name in waveforms1:
                np.testing.assert_allclose(np.array(waveforms1[name]), np.array(waveforms2[name]), rtol=1e-9)

    @pytest.mark.parametrize('kwargs', [
        dict(),
        dict(points_per_summary=1),
        dict(current=True),
        dict(current=True, points_per_summary=1),
        dict(stop_frequency=1),
    ])
    def test_same_as_shared(self, kwargs):
        subprocess = self.noise('ngspice-subprocess', **kwargs)
        shared = self.noise('ngspice-shared', **kwargs)
        self.assert_same(subprocess, shared)
        self.assert_same(subprocess.spectrum, shared.spectrum)
        np.testing.assert_allclose(np.array(subprocess.spectrum.frequency), np.array(shared.spectrum.frequency))

    @pytest.mark.parametrize('simulator', ['ngspice-subprocess', 'ngspice-shared'])
    def test_value(self, simulator):
        # Thermal noise of R1 // R2 = 500 Ohm at 25 C
        spectrum = self.noise(simulator).spectrum
        density = np.sqrt(4 * 1.380649e-23 * 298.15 * 500)
        assert float(spectrum.onoise_spectrum[0]) == pytest.approx(density, rel=1e-3)
        assert len(spectrum.frequency) == len(spectrum.onoise_spectrum) == 16
