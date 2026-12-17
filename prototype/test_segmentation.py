"""Regression checks for automatic proposal confirmation and fallback."""
import unittest

import numpy as np

from prototype.service import Sample, Screening


class SegmentationReview(unittest.TestCase):
    def setUp(self):
        self.screening = Screening.__new__(Screening)
        self.screening.samples = {}
        self.points = [[22,22],[75,22],[75,75],[22,75]]
        self.corrected = [[19,22],[75,22],[75,75],[22,75]]
        self.central = [[34,35],[62,35],[62,60],[34,60]]
        self.screening.segmenter = lambda *_: {"points": self.points, "manual_fallback": None}

    def sample(self, site="eyelid"):
        rgb = np.full((105, 105, 3),110,dtype=np.uint8)
        return self.screening.add(Sample(site,rgb,"Synthetic"))["token"]

    def test_automatic_eyelid_needs_correction_and_confirmation(self):
        token = self.sample()
        self.assertEqual(self.screening.suggest(token)["points"],self.points)
        with self.assertRaisesRegex(ValueError,"Confirm"):
            self.screening.screen({"eyelid":token},False)
        with self.assertRaisesRegex(ValueError,"Correct"):
            self.screening.review(token,self.points)
        self.assertTrue(self.screening.review(token,self.corrected)["confirmed"])

    def test_eyelid_rerun_after_manual_switch_and_confirmed_review(self):
        token = self.sample()
        self.screening.suggest(token)
        self.screening.discard_suggestion(token)
        self.assertEqual(self.screening.suggest(token)["points"],self.points)
        self.screening.review(token,self.corrected)
        item = self.screening.get(token)
        self.screening.segmenter = lambda *_: {"points": [], "manual_fallback": None}
        self.assertIsNone(self.screening.suggest(token)["points"])
        self.assertTrue(item.confirmed)
        self.assertEqual(item.points,self.corrected)
        self.screening.segmenter = lambda *_: {"points": self.points, "manual_fallback": None}
        self.assertEqual(self.screening.suggest(token)["points"],self.points)
        self.assertFalse(item.confirmed)
        self.assertEqual(item.points,[])
        with self.assertRaisesRegex(ValueError,"Correct"):
            self.screening.review(token,self.points)
        self.assertTrue(self.screening.review(token,self.corrected)["confirmed"])

    def test_nail_retains_second_review(self):
        token = self.sample("nail")
        self.screening.suggest(token)
        with self.assertRaisesRegex(ValueError,"central region"):
            self.screening.review(token,self.corrected,self.central)
        first = self.screening.review(token,self.corrected)
        self.assertIn("proposal",first)
        with self.assertRaisesRegex(ValueError,"Confirm"):
            self.screening.screen({"nail":token},False)
        self.assertTrue(self.screening.review(token,self.corrected,self.central)["confirmed"])

    def test_failed_proposal_and_manual_discard(self):
        token = self.sample()
        self.screening.suggest(token)
        self.screening.discard_suggestion(token)
        self.assertTrue(self.screening.review(token,self.points)["confirmed"])
        token = self.sample()
        self.screening.segmenter = lambda *_: {"points":None,"manual_fallback":"multiple_boundaries"}
        self.assertIsNone(self.screening.suggest(token)["points"])
        self.assertTrue(self.screening.review(token,self.points)["confirmed"])

    def test_nail_rerun_invalidates_confirmed_plate_and_central_region(self):
        token = self.sample("nail")
        self.screening.review(token,self.corrected,self.central)
        self.assertEqual(self.screening.suggest(token)["points"],self.points)
        item = self.screening.get(token)
        self.assertFalse(item.confirmed)
        self.assertEqual((item.points, item.central),([],[]))
        with self.assertRaisesRegex(ValueError,"Correct"):
            self.screening.review(token,self.points)
        self.screening.discard_suggestion(token)
        self.assertTrue(self.screening.review(token,self.corrected,self.central)["confirmed"])

    def test_nail_rerun_failure_preserves_previous_outline_and_review(self):
        token = self.sample("nail")
        self.screening.suggest(token)
        item = self.screening.get(token)
        for invalid in (None, [], [[-1, 0], [20, 15], [20, 35]]):
            with self.subTest(invalid=invalid):
                self.screening.segmenter = lambda *_: {"points": invalid}
                self.assertIsNone(self.screening.suggest(token)["points"])
                self.assertEqual(item.suggested,self.points)
        self.screening.review(token,self.corrected)
        self.screening.review(token,self.corrected,self.central)

        def unavailable(*_):
            raise RuntimeError("Test model failure")

        self.screening.segmenter = unavailable
        self.assertIsNone(self.screening.suggest(token)["points"])
        self.assertTrue(item.confirmed)
        self.assertEqual((item.points,item.central),(self.corrected,self.central))


if __name__ == "__main__":
    unittest.main()
