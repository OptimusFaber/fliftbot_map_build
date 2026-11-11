import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/fliftbot_mapping/evaluation'))
import ceiling_marker_localization_stored_ray_corrected as geometry


def track(sid, x, frames, reliable=True):
    return dict(segment_id=sid, point_xy_m=[x, 0.0], ceiling_z_m=3.0,
                observations=10, spread_m=.02, candidate_codes=[],
                frame_indices=frames, height_reliable=reliable,
                height_uncertainty_m=.1, block_height_instability_m=.1,
                independent_spatial_blocks=8, indices=np.array([0, 1]))


class CovisibilityTest(unittest.TestCase):
    def test_closest_repeat_wins_over_earlier_seed(self):
        # A and B are simultaneous distinct images. C is a repeat of B.
        # Seed A must not steal C merely because A appears first in input.
        tracks = [track(0, 0., [0, 1]), track(1, .25, [0, 1]),
                  track(2, .245, [5, 6])]
        for ordering in (tracks, tracks[::-1], [tracks[1], tracks[0], tracks[2]]):
            groups = geometry.merge_variable_height_markers(ordering, .6)
            self.assertEqual({frozenset(m['track_segments']) for m in groups},
                             {frozenset([0]), frozenset([1, 2])})

    def test_weak_height_may_increase_scatter_with_unique_anchor(self):
        # A weak height fit can overfit a short track. At the reliable
        # anchor height permit modest extra scatter, with the absolute
        # residual cap, spatial margin and co-visibility gate still active.
        strong = track(0, 0, [0, 1])
        weak = track(1, 0, [3, 4], reliable=False)
        weak['spread_m'] = .025
        origins = np.array([[-.04, 0., 1.], [.04, 0., 1.]])
        directions = np.array([[0., 0., 1.], [0., 0., 1.]])
        markers, associated, unresolved = geometry.merge_with_weak_height_association(
            [strong, weak], origins, directions, 1., .6, 'complete', .25)
        self.assertEqual(len(markers), 1)
        self.assertEqual(len(associated), 1)
        self.assertEqual(unresolved, 0)
        competing = track(2, .1, [0, 1])
        markers, associated, unresolved = geometry.merge_with_weak_height_association(
            [strong, competing, weak], origins, directions, 1., .6, 'complete', .25)
        self.assertEqual(associated, [])
        self.assertEqual(unresolved, 1)

    def test_simultaneous_neighbors_remain_separate_with_transitive_link(self):
        # A and C are simultaneously visible, while B is a later pass of A.
        tracks = [track(0, 0, [0, 1]), track(1, .1, [5, 6]), track(2, .2, [1, 2])]
        for linkage in ('complete', 'connected'):
            groups = geometry.merge_variable_height_markers(tracks, .6, linkage)
            memberships = [set(m['track_segments']) for m in groups]
            self.assertEqual(len(groups), 2)
            self.assertTrue(any({0, 1} <= group for group in memberships))
            self.assertFalse(any({0, 2} <= group for group in memberships))

    def test_distinct_frames_still_merge(self):
        groups = geometry.merge_variable_height_markers(
            [track(0, 0, [0, 2]), track(1, .1, [1, 3])], .6)
        self.assertEqual(groups[0]['track_segments'], [0, 1])

    def test_weak_track_cannot_attach_to_covisible_anchor(self):
        strong = track(0, 0, [0, 1])
        weak = track(1, 0, [1, 2], reliable=False)
        origins = np.array([[0., 0., 1.], [.1, 0., 1.]])
        directions = np.array([[0., 0., 1.], [-.05, 0., 1.]])
        markers, associated, unresolved = geometry.merge_with_weak_height_association(
            [strong, weak], origins, directions, 1., .6, 'complete', .25)
        self.assertEqual(associated, [])
        self.assertEqual(unresolved, 1)
        self.assertEqual(len(markers), 2)
        # With no co-visibility, the same weak geometry should attach.
        weak['frame_indices'] = [3, 4]
        markers, associated, unresolved = geometry.merge_with_weak_height_association(
            [strong, weak], origins, directions, 1., .6, 'complete', .25)
        self.assertEqual(len(associated), 1)
        self.assertEqual(unresolved, 0)
        self.assertEqual(len(markers), 1)


if __name__ == '__main__':
    unittest.main()
