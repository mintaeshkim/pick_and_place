# Current lab arm calibration

Copied from this lab PC's active LeRobot calibration cache on 2026-11-20.
These files correspond to the physical lab arms named in
`../collection_config.json`, including the replacement follower wrist motor and
the subsequent wrist alignment. They supersede the historical files in
`../calibration_backups/`.

| Arm | File | Wrist-roll homing offset |
| --- | --- | --- |
| Follower | `robots/so_follower/lab_follower_20261116.json` | -1072 |
| Leader | `teleoperators/so_leader/lab_leader_20261116.json` | -1226 |

For deployment on the same physical follower from another Windows computer,
copy the follower file into:

```text
C:\Users\<username>\.cache\huggingface\lerobot\calibration\robots\so_follower\lab_follower_20261116.json
```

The leader file belongs under the corresponding
`calibration/teleoperators/so_leader/` directory when using teleoperation.
Back up an existing destination file before replacing it. These calibrations
are specific to these physical arms; a different arm needs its own calibration.

Deployment still selects the cache file with
`--robot-id lab_follower_20261116`; it does not automatically load this repository
folder. COM ports and camera identifiers must match the destination computer.
The live software wrist offset remains 0 degrees.

Future recalibration updates the active cache, so refresh these copies afterward.
