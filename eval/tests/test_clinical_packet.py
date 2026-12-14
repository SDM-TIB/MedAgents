import base64
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
from eval.clinician_form import FIELDS, render
from eval.clinician_form.print_packet import render_print


class PrintPacketTest(unittest.TestCase):
    def packet(self):
        image = b'invented image bytes'
        asset = hashlib.sha256(image).hexdigest()[:24]
        return {'packet':'a'*24,'mode':'clinical','fields':FIELDS,'images':{asset:'data:image/png;base64,'+base64.b64encode(image).decode()},'cases':[{'id':'b'*24,'question':'Is <blue> present?','audience':'expert','reference':'Blue','criteria':['Identify blue'],'pages':[{'label':'P1','asset':asset,'width':10,'height':10,'reference_boxes':[[0,0,2,2]]}],'status':'answered','claims':[{'text':'Blue','pages':['P1'],'unknown_pages':0}],'atoms':[{'id':'C1.1','text':'Blue','pages':['P1'],'unknown_pages':0}],'answer':'Blue'}]}

    def test_static_escaped_case(self):
        result=render_print(self.packet())
        self.assertIn('&lt;blue&gt;',result)
        self.assertIn('Original page P1',result)
        self.assertNotIn('<script',result)
        self.assertNotIn('restricted_key',result)

    def test_rejects_leaks_and_bad_data(self):
        example = Path("/home") / "user" / "private"
        for field,value in [('question',f'See {example}'),('answer','Qwen produced this')]:
            packet=self.packet(); packet['cases'][0][field]=value
            with self.assertRaises(ValueError): render_print(packet)
        packet=self.packet(); packet['cases'][0]['model']='hidden'
        with self.assertRaises(ValueError): render_print(packet)
        packet=self.packet(); packet['cases'][0]['pages'][0]['reference_boxes']=[[0,0,11,2]]
        with self.assertRaises(ValueError): render_print(packet)
        packet=self.packet(); packet['images'][next(iter(packet['images']))]='data:image/png;base64,YQ=='
        with self.assertRaises(ValueError): render_print(packet)

    def test_cli_writes_once_and_rejects_modified_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            instrument = Path(tmp) / 'review.html'
            instrument.write_text(render(self.packet()), encoding='utf-8')
            command = [sys.executable, '-m', 'eval.clinician_form.print_packet', str(instrument)]
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
            output = Path(tmp) / 'print.html'
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            output.unlink()
            instrument.write_text(instrument.read_text() + '<p>extra</p>')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertFalse(output.exists())

    def test_pair(self):
        packet={'packet':'a'*24,'mode':'patient','fields':FIELDS,'images':{},'cases':[{'id':'b'*24,'question':'Which color?','audience':'patient','A':'Blue','B':'Red'}]}
        self.assertIn('Response B',render_print(packet))

if __name__ == '__main__': unittest.main()
