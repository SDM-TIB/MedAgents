import unittest
from corpus.pipeline.editor_audit import condition, summarize, table_counts

class AuditTest(unittest.TestCase):
    def test_runtime_classification(self):
        self.assertEqual(condition({'profile':'terra','configuration':{'model':'gpt-6.1-terra','effort':'medium'},'cli_version':'1'}),'terra_cli_medium')
        self.assertIsNone(condition({'profile':'terra','configuration':{'model':'gpt-6.1-terra','effort':'low'},'cli_version':'1'}))
        self.assertIsNone(condition({'profile':'hosted','configuration':{'model':'gemini-4-neon','thought_level':'low'}}))
    def test_html_tables(self):
        self.assertEqual(table_counts('<table><tr><td>1</td></tr></table>'),(1,False))
        self.assertEqual(table_counts('<table>'),(0,True))
    def test_sample_is_deterministic_and_distinct(self):
        def row(i,figure,table):
            return dict(condition='neon_local_medium',image_sha256=str(i),flags=[],source_warnings=[],fallback_order=False,repaired=False,full_html_tables=int(table),malformed_table=False,figure_crops=int(figure),has_figure=figure,has_table=table)
        rows=[row(i,i<4,2<=i<6) for i in range(10)]
        a=summarize(rows); b=summarize(list(reversed(rows)))
        self.assertEqual(a,b)
        ids=[x['image_sha256'] for pool in a['neon_local_medium']['sample'].values() for x in pool['selected']]
        self.assertEqual(len(ids),6); self.assertEqual(len(set(ids)),6)
        self.assertEqual(a['terra_cli_medium']['sample']['table']['shortage'],2)
if __name__ == '__main__': unittest.main()
