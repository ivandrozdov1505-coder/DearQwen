import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from subprocess import CompletedProcess

from build_shader import build


class ShaderBuild(unittest.TestCase):
    def test_link_failure_and_fallback(self):
        def compiler(cmd):
            if cmd[0] == 'glslc':
                return CompletedProcess(cmd, 1)
            Path(cmd[-1]).write_bytes(struct.pack('<5I', 0x07230203, 0x10000, 0, 1, 0))
            return CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as d, patch('build_shader.shutil.which', side_effect=lambda n:n):
            target = Path(d)/'q8.inc'
            with patch('build_shader.subprocess.run',side_effect=compiler) as run:
                build(Path('q8.comp'),target)
                self.assertEqual([call.args[0][0] for call in run.call_args_list],['glslc','glslang'])
            previous = target.read_text()
            self.assertTrue(previous.startswith('{\n0x07230203,'))
            with patch('build_shader.subprocess.run',return_value=CompletedProcess([],1)):
                self.assertRaises(SystemExit,build,Path('q8.comp'),target)
            self.assertEqual(target.read_text(),previous)
