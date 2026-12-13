"""Regression checks for the actual JSON protocol restart failure."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import scripts.controlled_campaign as campaign
from scripts.resume_controlled_campaign import canonical_specs

class CampaignResumeTests(unittest.TestCase):
    def test_saved_protocol_resumes_without_changing_settings_or_bytes(self):
        original=campaign.specs
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'study'
            with patch.object(campaign,'OUT',out),patch('core.controlled_training.build_labels'):
                campaign.prepare();before=(out/'protocol.json').read_bytes()
                with patch.object(campaign,'specs',lambda:canonical_specs(original())):campaign.prepare()
                self.assertEqual(before,(out/'protocol.json').read_bytes())

    def test_resume_still_rejects_a_changed_refinement_budget(self):
        original=campaign.specs
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(campaign,'OUT',Path(folder)/'study'),patch('core.controlled_training.build_labels'):
                campaign.prepare();changed=canonical_specs(original());changed[0]['settings'][0][1]=301
                with patch.object(campaign,'specs',lambda:changed):
                    with self.assertRaises(AssertionError):campaign.prepare()

if __name__=='__main__':unittest.main()
