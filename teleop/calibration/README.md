# Current lab arm calibration

The follower file was refreshed from this lab PC's active LeRobot calibration
cache on 2026-11-24 after gripper replacement and follower recalibration. The
leader file is unchanged from the 2026-11-20 copy. These files correspond to the
physical lab arms named in `../collection_config.json`. Earlier follower offsets
are superseded; verify wrist-roll alignment before homing or deployment.

| Arm | File | Wrist-roll homing offset |
| --- | --- | --- |
| Follower | `robots/so_follower/lab_follower_20261116.json` | -160 |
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
