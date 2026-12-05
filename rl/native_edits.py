"""Compact native edit records shared by rollout workers and the learner."""

from collections.abc import Sequence

from rl.edit_actions import EDIT_KINDS, MOVE_DROPS, Edit


class NativeEdits(Sequence):
    """Compact, pickleable candidate records; one Edit allocation per actual lookup."""

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        kind, a1, a2, a3, a4, a5, a6 = map(int, self.records[index])
        name = EDIT_KINDS[kind]
        if name == "move_train":
            return Edit(
                name,
                line=a1,
                train=a2,
                to_line=a3,
                hop=a4,
                at=MOVE_DROPS[a5],
            )
        return Edit(
            name,
            line=None if a1 < 0 else a1,
            station=None if a2 < 0 else a2,
            other=None if a3 < 0 else a3,
            position=None if a4 < 0 else a4,
            end=None if a5 < 0 else ("head" if a5 == 0 else "tail"),
            offer=None if a6 < 0 else a6,
        )
