import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

class Driver(unittest.TestCase):
    def test_driver_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([os.environ.get('CXX','c++'),'-shared','-fPIC','-O2','tests/driver.cpp',
                            '-o',str(Path(tmp)/'libneuralnetworks.so')],check=True)
            env=dict(os.environ,LD_LIBRARY_PATH=tmp+':'+os.getenv('LD_LIBRARY_PATH',''))
            code="""
import sys
sys.path.insert(0,'tests')
from test_core import fixture,Path,Engine,tempfile
with tempfile.TemporaryDirectory() as d:
    fixture(Path(d))
    hw=Engine(d,16,'hybrid',1,tiny=True)
    cpu=Engine(d,16,'cpu',1,tiny=True)
    assert [hw.step(i) for i in range(10)]==[cpu.step(i) for i in range(10)]
"""
            for bad in (False,True):
                if bad:
                    env['DEARQWEN_TEST_BAD']='1'
                result=subprocess.run([sys.executable,'-c',code],env=env,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn('Offloaded projections: '+('0' if bad else '8'),result.stderr)
                self.assertIn('SIMULATED',result.stderr)
                self.assertEqual('relative RMS error' in result.stderr,bad)
