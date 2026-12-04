"""Train state and RGB GC-RLPD; optionally guide the RGB actor with a frozen state teacher."""

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import gymnasium as gym
import torch

from config import (
    CONTROLLED_PLACEMENT,
    DEFAULT_NUM_ENVS,
    DEFAULT_SCENE,
    LEGACY_PLACEMENT,
    LEGACY_XML,
    ORDERED_PLACEMENT,
    STATE_PHASES,
    RLPDConfig,
    TrainingConfig,
)
from demos.collect import collect
from demos.dataset import (
    DemoError,
    DemoSource,
    audit_stages,
    checksum,
    contact_audit,
    load_views,
    physical_demos,
    render_demos,
    verified_stage_demos,
)
from rl.loop import train_loop
from rl.policy import (
    ExternalMaskActor,
    GoalJointPolicy,
    GoalMaskActor,
    VisionActor,
    VisionJointPolicy,
    export_teacher,
)
from rl.rlpd import RLPDAgent
from task.dr import DYNAMICS_DR_RANGES, VISUAL_DR_RANGES
from task.env import FrameEnv, VisualFrameEnv
from task.observations import DEPTH_CONFIG, MASK_CONFIG
from task.world import ORIGINAL_APPEARANCE

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data/fixed-frame-cube-demos"
DEFAULT_RUN = ROOT / "runs/final"
THREE_SIDE_DATA = ROOT / "data/three-side-controlled-demos"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("collect-demos", "check-demos", "demos", "state", "rgb", "rgbd", "pipeline"),
    )
    parser.add_argument("--report", type=Path, help="check-demos: write a new per-seed JSON report")
    parser.add_argument(
        "--horizontal-grasp",
        action="store_true",
        help="collect-demos: camera-up home, horizontal grasp, upward retreat after landing",
    )
    parser.add_argument(
        "--exclude-far",
        action="store_true",
        help="collect-demos/pipeline: no starts beyond the frame; collect 40/40 lateral and 20 near",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="physical placement; state baseline or masked RGB actor/critic with a TD-trained encoder",
    )
    parser.add_argument(
        "--controlled-placement",
        action="store_true",
        help="grade first release/landing by 10 s, then allow 0.5 s passive confirmation",
    )
    parser.add_argument(
        "--external-goal-mask",
        action="store_true",
        help="add the frame-opening mask to external RGB only; keep the teacher and state critic",
    )
    parser.add_argument(
        "--critic-rgb-features",
        action="store_true",
        help="rgb ablation: append detached actor CNN features to the simulator-state critic",
    )
    parser.add_argument(
        "--critic-finger-contacts",
        action="store_true",
        help="also give the detached-RGB critic two current cube contact bits (fixed, moving finger)",
    )
    parser.add_argument(
        "--observe-phase",
        action="store_true",
        help="state only: give the actor and critic the current ordered phase (one-hot)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="override the default demo directory for this placement rule",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=DEFAULT_RUN,
        help="experiment directory (default: runs/final)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="continue a stopped training stage")
    mode.add_argument(
        "--teacher", type=Path, help="visual training: state teacher.pt or best_checkpoint.pt"
    )
    args = parser.parse_args(argv)
    if args.horizontal_grasp and args.stage != "collect-demos":
        parser.error("--horizontal-grasp is only for collect-demos")
    if args.critic_finger_contacts and not args.critic_rgb_features:
        parser.error("--critic-finger-contacts requires --critic-rgb-features")
    if args.critic_rgb_features and (
        args.stage != "rgb"
        or not args.controlled_placement
        or args.direct
        or args.external_goal_mask
    ):
        parser.error("--critic-rgb-features requires plain rgb --controlled-placement")
    if args.exclude_far and not (
        args.stage == "collect-demos" or (args.stage == "pipeline" and args.controlled_placement)
    ):
        parser.error(
            "--exclude-far is for collect-demos or pipeline --controlled-placement; other stages inherit the layout from the demos"
        )
    if args.external_goal_mask and (
        args.direct or not args.controlled_placement or args.stage not in ("rgb", "pipeline")
    ):
        parser.error("--external-goal-mask is for asymmetric rgb/pipeline --controlled-placement")
    if args.controlled_placement and (
        args.stage not in ("demos", "state", "rgb", "pipeline") or args.observe_phase
    ):
        parser.error(
            "--controlled-placement supports demos/state/rgb/pipeline without phase inputs"
        )
    if args.direct:
        allowed = (
            ("demos", "state", "rgb", "pipeline")
            if args.controlled_placement
            else ("demos", "state", "rgb")
        )
        if args.stage not in allowed or args.observe_phase:
            parser.error("--direct supports masked RGB/state without --observe-phase")
        if args.teacher and not (args.controlled_placement and args.stage == "rgb"):
            parser.error("a masked RGB teacher requires rgb --direct --controlled-placement")
    if args.observe_phase and args.stage != "state":
        parser.error("--observe-phase is a state-only experiment")
    if args.teacher and args.stage not in ("rgb", "rgbd"):
        parser.error("--teacher is only for rgb or rgbd")
    if args.report and args.stage != "check-demos":
        parser.error("--report is only for check-demos")
    if args.stage == "pipeline" and args.resume:
        parser.error("pipeline starts a fresh run; resume a stopped stage individually")
    default_data = THREE_SIDE_DATA if args.exclude_far else DEFAULT_DATA
    if args.horizontal_grasp and args.exclude_far:
        default_data = ROOT / "data/horizontal-retreat-three-side-demos"
    data = (args.data_dir or default_data).resolve()
    if args.resume and args.data_dir is None:
        # Old runs still need their original demos. The saved path is demos.npz or the rgbd/ cache.
        manifest = args.run_root / args.stage / "run_config.json"
        if manifest.is_file():
            recorded = json.loads(manifest.read_text()).get("demos")
            if recorded and Path(recorded).exists():
                data = Path(recorded).resolve().parent
    try:
        if args.stage in ("collect-demos", "check-demos", "demos"):
            if args.resume or args.run_root.resolve() != DEFAULT_RUN:
                parser.error("demos uses --data-dir, not --resume or --run-root")
            if args.stage == "collect-demos":
                if args.horizontal_grasp and args.exclude_far:
                    collect(data / "demos.npz", exclude_far=True, horizontal_grasp=True)
                elif args.exclude_far:
                    collect(data / "demos.npz", exclude_far=True)
                else:
                    collect(data / "demos.npz")
            elif args.stage == "check-demos":
                source = DemoSource.load(data / "demos.npz", for_training=True)
                rule = source.dataset.task_config.placement_rule
                if rule != CONTROLLED_PLACEMENT:
                    rule = (
                        ORDERED_PLACEMENT  # Historical demos are also audited for ordered stages.
                    )
                _, report = audit_stages(source, placement_rule=rule)
                print(
                    f"Staged replay ({report.get('physics', 'nominal')}, {report['episodes']} demos): {report['counts']}",
                    flush=True,
                )
                if args.report:
                    args.report.parent.mkdir(parents=True, exist_ok=True)
                    with args.report.open("x") as file:
                        json.dump(report, file, indent=2)
                        file.write("\n")
                if report["counts"]["placed"] != report["episodes"]:
                    raise DemoError(
                        "Training preflight: not all demonstrations pass the ordered gates."
                    )
            elif args.direct or args.controlled_placement:
                if args.controlled_placement:
                    prepare_demos(data, direct=True, direct_rule=CONTROLLED_PLACEMENT)
                else:
                    prepare_demos(data, direct=True)
            else:
                prepare_demos(data)
        elif args.stage == "pipeline":
            run_pipeline(
                data,
                args.run_root.resolve(),
                controlled=args.controlled_placement,
                direct=args.direct,
                external_goal_mask=args.external_goal_mask,
                exclude_far=args.exclude_far,
            )
        else:
            train(args, data)
    except DemoError as error:
        raise SystemExit(str(error)) from error


def prepare_demos(folder, *, direct=False, direct_rule=LEGACY_PLACEMENT):
    path = folder / "demos.npz"
    if direct:
        source = DemoSource.load(path, for_training=True)
        if not source.mask_views.exists():
            render_demos(source, goal_mask=True, direct_rule=direct_rule)
        report = source.view_manifest(direct_rule, goal_mask=True)
        with VisualFrameEnv(
            task=replace(source.training_task, placement_rule=direct_rule),
            control=source.dataset.control_config,
            visual_dr=True,
            goal_mask=True,
        ) as env:
            load_views(source.mask_views, env, report)
        print(
            f"Ready: {report['episodes']} validated RGB demos with external masks in {source.mask_views}."
        )
        return
    if not path.exists() and not (folder / "rgbd").exists():
        collect(path)
    source = DemoSource.load(path, for_training=True)
    if source.views.exists():
        report = source.view_manifest()
        with VisualFrameEnv(
            task=source.training_task,
            control=source.dataset.control_config,
            visual_dr=True,
            external_depth=True,
        ) as env:
            load_views(source.views, env, report)
    else:
        render_demos(source)
    print(f"Ready: 100 demos in {folder} (RGB and external depth).")


def run_pipeline(
    data, root, *, controlled=False, direct=False, external_goal_mask=False, exclude_far=False
):
    """Prepare the images during state training; hand off only the completed run's best teacher."""
    if any(
        (root / name).exists() for name in ("state", "rgb", "state.log", "rgb.log", "demos.log")
    ):
        raise SystemExit(f"Pipeline outputs already exist in {root}. Use a fresh --run-root.")
    demo_path = data / "demos.npz"
    if exclude_far:
        if not demo_path.exists():
            print("Collecting 100 ordered demos: +y 40, -y 40, base 20, far 0.", flush=True)
            collect(demo_path, exclude_far=True)
        if not DemoSource.load(demo_path, for_training=True).dataset.task_config.exclude_far_starts:
            raise DemoError("--exclude-far cannot use a four-side demo set")
    elif not demo_path.is_file():
        raise DemoError(f"Missing demos in {data}; prepare them before training.")
    root.mkdir(parents=True, exist_ok=True)
    cli = [sys.executable, "-u", str(Path(__file__).resolve())]
    shared = ["--data-dir", str(data)]
    if direct:
        shared.append("--direct")
    if controlled:
        shared.append("--controlled-placement")

    def learn(stage, *extra):
        with (root / f"{stage}.log").open("x") as log:
            subprocess.run(
                [*cli, stage, *shared, "--run-root", str(root), *extra],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    print(f"Starting state (1M) and preparing demo views. Logs: {root}", flush=True)
    with (
        (root / "demos.log").open("x") as log,
        subprocess.Popen([*cli, "demos", *shared], stdout=log, stderr=subprocess.STDOUT) as cache,
    ):
        try:
            learn("state")
            if cache.wait() != 0:
                raise SystemExit(
                    f"Demo preparation failed; RGB did not start. See {root / 'demos.log'}."
                )
        finally:
            if cache.poll() is None:
                cache.terminate()

    state = root / "state"
    with (state / "evaluation.csv").open() as f:
        last_eval = list(csv.DictReader(f))[-1]
    best = json.loads((state / "best_evaluation.json").read_text())
    teacher = state / ("policy.pt" if direct else "teacher.pt")
    frozen = GoalJointPolicy.load(teacher)
    if (
        int(last_eval["step"]) != TrainingConfig.for_stage("state").total_steps
        or frozen.metadata["training_step"] != best["step"]
        or (
            controlled
            and frozen.metadata["source_sha256"] != checksum(state / "best_checkpoint.pt")
        )
    ):
        raise SystemExit("Incomplete state run or mismatched best teacher; RGB did not start.")
    budget = TrainingConfig.for_stage("rgb", linked_wrist=frozen.control.link_wrist_to_pan)
    print(
        f"State complete. Starting RGB ({budget.total_steps:,}) with frozen best teacher at {best['step']:,}.",
        flush=True,
    )
    learn(
        "rgb", "--teacher", str(teacher), *(["--external-goal-mask"] if external_goal_mask else [])
    )
    print(f"Pipeline complete: {root / 'rgb/policy.pt'}", flush=True)


def train(args, folder):
    state = args.stage == "state"
    root = args.run_root.resolve()
    run = root / args.stage
    direct = getattr(args, "direct", False)
    external_mask = getattr(args, "external_goal_mask", False)
    critic_rgb_features = getattr(args, "critic_rgb_features", False)
    critic_finger_contacts = getattr(args, "critic_finger_contacts", False)
    export = run / ("teacher.pt" if state and not direct else "policy.pt")
    checkpoint = run / "checkpoint.pt"
    teacher = args.teacher
    if not args.resume and run.exists():
        raise SystemExit(f"{run} already exists. Use a new --run-root, or --resume a stopped run.")
    source = DemoSource.load(folder / "demos.npz", for_training=not args.resume)
    controlled = getattr(args, "controlled_placement", False)
    rule = (
        CONTROLLED_PLACEMENT
        if controlled
        else LEGACY_PLACEMENT
        if direct
        else source.training_task.placement_rule
    )
    observe_phase = args.observe_phase
    if args.resume:
        if not checkpoint.is_file() or not (run / "run_config.json").is_file() or export.exists():
            raise SystemExit(f"No unfinished run to resume in {run}.")
        saved = json.loads((run / "run_config.json").read_text())
        if direct != (saved.get("training_recipe") == "direct"):
            raise SystemExit("Use the original --direct setting to resume.")
        if not direct and external_mask != bool(saved.get("goal_mask")):
            raise SystemExit("Use the original --external-goal-mask setting to resume.")
        if critic_rgb_features != saved.get("critic_rgb_features", False):
            raise SystemExit("Use the original --critic-rgb-features setting to resume.")
        if critic_finger_contacts != saved.get("critic_finger_contacts", False):
            raise SystemExit("Use the original --critic-finger-contacts setting to resume.")
        rule = saved.get("task_config", {}).get("placement_rule", LEGACY_PLACEMENT)
        if controlled and rule != CONTROLLED_PLACEMENT:
            raise SystemExit("Cannot resume with a different placement rule.")
        phase_order = tuple(saved.get("state_phase_order", ()))
        if (observe_phase and not phase_order) or (phase_order and phase_order != STATE_PHASES):
            raise SystemExit("Cannot resume with a different state phase observation.")
        observe_phase = bool(phase_order)
        if (
            saved["agent_config"]["utd_ratio"] != 1
            or saved["num_envs"] != 8
            or bool(saved.get("external_depth")) != (args.stage == "rgbd")
            or saved["demo_sha256" if state else "demo_source_sha256"] != source.sha256
        ):
            raise SystemExit(
                "Cannot resume: the saved training recipe or demo source is different."
            )
        if not state and (not direct or saved.get("teacher_checkpoint")):
            teacher = Path(saved["teacher_checkpoint"])
    # Validate the matching demo representation before claiming a run directory.
    view_report = state_demos = None
    if not state:
        # The audited controlled cache contains RGB, proprio and an optional mask.
        view_report = source.view_manifest(rule, goal_mask=direct or rule == CONTROLLED_PLACEMENT)
    elif rule != ORDERED_PLACEMENT:
        state_demos = physical_demos(source, rule)
    elif rule == ORDERED_PLACEMENT:
        state_demos = verified_stage_demos(source, observe_phase=observe_phase)
    if not state and (not direct or teacher is not None):
        teacher = (teacher or root / "state/teacher.pt").resolve()
        if not teacher.is_file():
            raise SystemExit(f"Missing {teacher}. Train the state teacher first or pass --teacher.")
    if not args.resume:
        run.mkdir(parents=True)  # Claim a new stage directory; never overwrite another run.

    if teacher is not None and teacher.name == "best_checkpoint.pt":
        export_teacher(teacher, run / "teacher.pt")
        teacher = run / "teacher.pt"
    train_stage(
        args.stage,
        source,
        run,
        teacher,
        checkpoint if args.resume else None,
        view_report=view_report,
        state_demos=state_demos,
        observe_phase=observe_phase,
        **({"direct": True} if direct else {}),
        **({"external_goal_mask": True} if external_mask else {}),
        **({"critic_rgb_features": True} if critic_rgb_features else {}),
        **({"critic_finger_contacts": True} if critic_finger_contacts else {}),
        **({"direct_rule": rule} if rule == CONTROLLED_PLACEMENT else {}),
    )
    best = run / "best_checkpoint.pt"
    if state:
        export_teacher(best, export)
    else:
        VisionJointPolicy.from_checkpoint(best).save(export)
    print(f"Best policy: {export}")


def train_stage(
    stage: str,
    source: DemoSource,
    run: Path,
    teacher_path=None,
    resume=None,
    *,
    view_report=None,
    state_demos=None,
    observe_phase=False,
    direct=False,
    direct_rule=LEGACY_PLACEMENT,
    external_goal_mask=False,
    critic_rgb_features=False,
    critic_finger_contacts=False,
):
    """Build the stage's observations and actor, then hand them to the shared training loop."""
    started = time.time()
    training = TrainingConfig.for_stage(
        stage, linked_wrist=source.dataset.control_config.link_wrist_to_pan
    )
    agent_config = RLPDConfig()
    visual, depth = stage != "state", stage == "rgbd"
    if visual and observe_phase:
        raise ValueError("phase input is only enabled for state training")
    if direct and (observe_phase or depth):
        raise ValueError("the direct recipe has no phase input or depth")
    if teacher_path is not None and not visual:
        raise ValueError("a state teacher is only used in visual learning")
    if (visual and not direct and teacher_path is None) or visual != (view_report is not None):
        raise ValueError(
            "visual training needs a matching demo cache; asymmetric training also needs a teacher"
        )
    dataset = source.dataset
    previous = json.loads((run / "run_config.json").read_text()) if resume else {}
    if resume:
        # New stage budgets do not change the horizon of an existing checkpoint.
        training = replace(training, total_steps=previous["training_config"]["total_steps"])
    rule = (
        previous["task_config"].get("placement_rule", LEGACY_PLACEMENT)
        if resume
        else direct_rule
        if direct or direct_rule == CONTROLLED_PLACEMENT
        else source.training_task.placement_rule
    )
    options = {
        "task": replace(dataset.task_config, placement_rule=rule),
        "control": dataset.control_config,
        "dynamics_dr": True,
        "actuator_dr": previous.get("actuator_dr", True),
    }
    if external_goal_mask and (stage != "rgb" or direct or rule != CONTROLLED_PLACEMENT):
        raise ValueError(
            "the external mask ablation requires asymmetric RGB and controlled placement"
        )
    if critic_rgb_features and (
        stage != "rgb" or direct or external_goal_mask or rule != CONTROLLED_PLACEMENT
    ):
        raise ValueError(
            "detached critic features require unmasked asymmetric RGB and controlled placement"
        )
    if critic_finger_contacts:
        if not critic_rgb_features:
            raise ValueError("critic finger contacts require detached RGB features")
        options["critic_finger_contacts"] = True
    if rule == CONTROLLED_PLACEMENT:
        # An existing buffer must keep the Bellman masks with which it was collected.
        options["timeout_terminal"] = (
            previous["placement_protocol"]["timeout_terminal"] if resume else False
        )
        if options["timeout_terminal"]:
            print(
                "Resuming the original terminal-timeout run; new runs bootstrap at the action limit.",
                flush=True,
            )
    if visual and resume:
        options["appearance"] = previous["render_config"].get("appearance", ORIGINAL_APPEARANCE)
    make_env = (
        partial(
            VisualFrameEnv,
            **options,
            visual_dr=True,
            external_depth=depth,
            goal_mask=direct or external_goal_mask,
        )
        if visual
        else partial(FrameEnv, **options, observe_phase=observe_phase)
    )
    torch.set_num_threads(1)
    torch.manual_seed(training.seed)

    with make_env() as env, make_env() as eval_env:
        spec = env.goal_spec
        world = env.world
        settings = {
            "algorithm": ("direct visual GC-RLPD" if direct else "asymmetric visual GC-RLPD")
            if visual
            else "GC-RLPD",
            "scene": DEFAULT_SCENE,
            "control_config": asdict(env.control_config),
            "task_config": asdict(env.task),
            "goal_spec": asdict(spec),
            "action_mode": env.control_config.joint_action_mode,
            "dynamics_dr": {
                **DYNAMICS_DR_RANGES,
                "nominal_cube_mass_kg": env.dynamics.nominal_mass,
            },
            "actuator_dr": {
                **env.actuation.ranges,
                "nominal_kp": env.actuation.nominal_kp.tolist(),
                "nominal_kd": env.actuation.nominal_kd.tolist(),
            },
            "num_envs": DEFAULT_NUM_ENVS,
            "agent_config": asdict(agent_config),
            "seed": training.seed,
            "demonstrations": len(dataset.episodes),
        }
        if direct:
            settings.update(
                training_recipe="direct",
                phase_input=False,
                eval_seed_start=training.seed + 1_000_000,
            )
        if rule == CONTROLLED_PLACEMENT:
            settings["placement_protocol"] = {
                "action_steps": spec.horizon,
                "action_hz": env.task.fps,
                "physics_hz": round(1 / world.model.opt.timestep),
                "release_height_max_mm": 10,
                "release_to_first_landing_xy_max_mm": 3,
                "continuous_stable_s": 0.5,
                "max_settled_speed_mm_s": 10,
                "passive_tail": "last absolute command, no additional replay rows",
                "invalid_drop_return": "remaining discounted -1 task costs; terminal without bootstrap",
                "timeout_terminal": env.timeout_terminal,
                "audited_demo_sha256": source.sha256,
            }
        if env.task.robot_xml == LEGACY_XML and not env.task.fixed_frame:
            settings["task_config"].pop("robot_xml")  # Preserve the legacy resume manifest.
        else:
            settings["robot_xml_sha256"] = dataset.episodes[0].metadata["robot_xml_sha256"]
        if not env.control_config.link_wrist_to_pan and (
            not resume or "link_wrist_to_pan" not in previous["control_config"]
        ):
            settings["control_config"].pop("link_wrist_to_pan")
        if resume:
            for key in ("fixed_frame", "table_heights_mm"):
                if key not in previous["task_config"]:
                    settings["task_config"].pop(key)
        if resume and "placement_rule" not in previous["task_config"]:
            settings["task_config"].pop("placement_rule")
        if not env.task.home_wrist_roll_deg and (
            not resume or "home_wrist_roll_deg" not in previous["task_config"]
        ):
            settings["task_config"].pop("home_wrist_roll_deg")
        if (
            resume
            and "exclude_far_starts" not in previous["task_config"]
            and not env.task.exclude_far_starts
        ):
            settings["task_config"].pop("exclude_far_starts")
        actor = teacher = None
        if visual:
            views = source.mask_views if direct or rule == CONTROLLED_PLACEMENT else source.views
            demos = load_views(views, env, view_report)
            if direct:
                actor = GoalMaskActor(spec.action_dim, agent_config)
                settings.update(
                    goal_mask=MASK_CONFIG,
                    encoder_loss="critic_td_only",
                    critic_input="shared wrist/external RGB + external goal mask + proprio + action",
                    teacher_regularization=None,
                )
            else:
                actor = (
                    ExternalMaskActor(spec.action_dim, agent_config)
                    if external_goal_mask
                    else VisionActor(spec.action_dim, agent_config, external_depth=depth)
                )
                if rule == CONTROLLED_PLACEMENT:
                    settings.update(
                        training_recipe="asymmetric_state_teacher",
                        actor_inputs=["wrist_rgb", "external_rgb", "proprio"],
                        encoder_loss="actor_sac+teacher_mse",
                        critic_input="normalized simulator observation + desired goal XYZ + action",
                        eval_seed_start=training.seed + 1_000_000,
                        phase_input=False,
                    )
                    if external_goal_mask:
                        settings["goal_mask"] = MASK_CONFIG
                        settings["actor_inputs"].append("external_goal_mask")
                    if critic_rgb_features:
                        settings.update(
                            critic_rgb_features=True,
                            critic_input="normalized simulator observation + desired goal XYZ + detached actor CNN (64 wrist + 64 external) + action",
                        )
                    if critic_finger_contacts:
                        settings["critic_input"] += " (two finger-cube bits before action)"
                        settings["critic_finger_contacts"] = True
                        settings["demo_finger_contacts"] = contact_audit(demos)
                        print(
                            "Verified demo finger contacts:",
                            settings["demo_finger_contacts"],
                            flush=True,
                        )
            if teacher_path is not None:
                policy = GoalJointPolicy.load(teacher_path)
                if any(
                    json_values(asdict(actual)) != json_values(asdict(expected))
                    for actual, expected in (
                        (policy.spec, spec),
                        (policy.task, env.task),
                        (policy.control, env.control_config),
                    )
                ):
                    raise ValueError(
                        "teacher must match the task, observations and control contract"
                    )
                if (direct or rule == CONTROLLED_PLACEMENT) and policy.metadata.get(
                    "placement_protocol"
                ) != settings.get("placement_protocol"):
                    raise ValueError(
                        "RGB teacher must match the audited demos and timeout protocol"
                    )
                policy.actor.to("cuda").requires_grad_(False)
                teacher = policy.action_batch
                settings["teacher_regularization"] = {
                    "teacher_step": policy.metadata["training_step"],
                    "sha256": checksum(teacher_path),
                    "initial_weight": 1.0,
                    "decay_start": 0,
                    "decay_end": None,
                }
            settings.update(
                camera_geometry=env.camera_geometry,
                render_config=env.render_config,
                visual_dr=VISUAL_DR_RANGES,
                external_depth=DEPTH_CONFIG if depth else None,
                latency_dr=None,
                command_change_weight=env.command_change_weight,
                demo_files=view_report["files"],
                camera_order=view_report["camera_order"],
                rgb_shape=view_report["rgb_shape"],
                proprio_dim=view_report["proprio_dim"],
                demo_source_sha256=source.sha256,
                replay_storage="cuda",
            )
        else:
            if observe_phase:
                settings["state_phase_order"] = STATE_PHASES
            if state_demos is None:
                state_demos = (
                    verified_stage_demos(source, observe_phase=observe_phase)
                    if rule == ORDERED_PLACEMENT
                    else dataset.episodes
                )
            demos = [episode.for_replay(env) for episode in state_demos]
            settings.update(
                demo_sha256=source.sha256,
                actuator_parameters={
                    "kp": world.model.actuator_gainprm[world.actuators, 0].tolist(),
                    "kv": (-world.model.actuator_biasprm[world.actuators, 2]).tolist(),
                    "force_range_nm": world.model.actuator_forcerange[world.actuators].tolist(),
                },
                reward_config={
                    "command_change_weight": env.command_change_weight,
                    "command_change_scale": env.command_change_scale.tolist(),
                    "definition": "goal_reward - weight * sum((issued_target_change / scale)**2)",
                },
            )
        config_path = run / "run_config.json"
        settings = json_values(settings)
        if resume:
            # Old manifests include two inactive fields (future_k=0, updates_per_step=1).
            recipe = previous["training_config"]
            if (
                any(previous.get(k) != v for k, v in settings.items())
                or any(recipe.get(k) != v for k, v in asdict(training).items())
                or recipe.get("future_k", 0) != 0
                or recipe.get("updates_per_step", 1) != 1
            ):
                raise ValueError(
                    "cannot resume with different data, teacher, DR or training settings"
                )
            started = previous["started_at_unix_s"]
        elif config_path.exists():
            raise FileExistsError(config_path)
        else:
            manifest = {
                **settings,
                "device": "cuda",
                "started_at_unix_s": started,
                "training_config": asdict(training),
                "demos": str(views if visual else source.path),
                "teacher_checkpoint": str(teacher_path) if teacher_path else None,
            }
            config_path.write_text(json.dumps(manifest, indent=2) + "\n")

        agent = RLPDAgent(
            spec.state_dim,
            spec.action_dim,
            agent_config,
            "cuda",
            actor=actor,
            critic_rgb_features=critic_rgb_features,
            critic_finger_contacts=critic_finger_contacts,
        )
        # Keep lane order, reset seeds and visual shared-memory behavior from the reference run.
        lanes = gym.vector.AsyncVectorEnv(
            [make_env] * DEFAULT_NUM_ENVS,
            context="spawn",
            autoreset_mode="Disabled",
            copy=not visual,
        )
        try:
            print(
                f"{stage}: {len(demos)} demos, {DEFAULT_NUM_ENVS} environments, UTD 1, "
                f"{training.total_steps:,} transitions.",
                flush=True,
            )
            return train_loop(
                lanes,
                eval_env,
                agent,
                spec,
                run,
                training,
                resume,
                demos,
                teacher=teacher,
                started_at_unix_s=started,
            )
        finally:
            lanes.close()


def json_values(value):
    """Match the lists/tuples in serialized dataset and checkpoint contracts."""
    return json.loads(json.dumps(value))


if __name__ == "__main__":
    main()
