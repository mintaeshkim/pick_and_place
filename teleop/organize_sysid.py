"""Build an offline HTML report and CSV indexes without changing raw SysID recordings."""

import argparse
import csv
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path


NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
MODES = {
    "inspect": "Settings inspection", "baseline": "Stationary baseline",
    "step": "Standard step response", "gripper": "Gripper timing",
    "sweep": "Velocity / acceleration sweep", "friction": "Slow-motion friction check",
    "retest": "Strict verification retest",
}


def esc(value):
    return html.escape(str(value), quote=True)


def number(value, digits=2):
    return "Not reached / unavailable" if value is None else f"{value:.{digits}f}"


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join(
        f"<th>{esc(v)}</th>" for v in headers
    ) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{v}</td>' for v in row) + '</tr>' for row in rows
    ) + '</tbody></table></div>'


def source_link(run):
    name = run["directory"]
    prefix = run["configuration_file"].removesuffix('_configuration.json')
    links = f'<a href="../{esc(name)}/{esc(run["configuration_file"])}">{esc(name)}</a>'
    links += '<br>' + ' · '.join(
        f'<a href="../{esc(name)}/{esc(prefix + suffix)}">{label}</a>'
        for suffix, label in [('_raw_measurements.csv', 'Raw CSV'),
                              ('_results_summary.json', 'Analysis JSON')]
    )
    return links


def step_plot(root, run):
    """Show the first two step trials only; aggregate tables use every valid trial."""
    files = sorted((root / run["directory"]).glob('*raw_measurements.csv'))
    if not files:
        return ''
    with files[0].open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    joint = run["joint"]
    trials = sorted({r['trial'] for r in rows if r['phase'] == 'step'})[:2]
    traces = []
    for trial in trials:
        data = [r for r in rows if r['trial'] == trial and r['phase'] == 'step' and r['joint'] == joint]
        if not data:
            continue
        origin = min(int(r['start_ns']) for r in data)
        for register in ['Present_Position', 'Goal_Position']:
            points = [((int(r['end_ns']) - origin) / 1e9, float(r['value']))
                      for r in data if r['register'] == register]
            if points:
                if register == 'Goal_Position':
                    points = [(0, points[0][1]), (max((int(r['end_ns']) - origin) / 1e9 for r in data), points[-1][1])]
                traces.append((trial, register, points))
    if not traces:
        return ''
    xmax = max(x for _, _, pts in traces for x, _ in pts) or 1
    ys = [y for _, _, pts in traces for _, y in pts]
    low, high = min(ys) - .3, max(ys) + .3
    svg = ['<svg viewBox="0 0 620 220" role="img" aria-label="Measured and commanded step positions">']
    for i in range(5):
        y = 20 + 160 * i / 4
        value = high - (high - low) * i / 4
        svg.append(f'<line x1="55" x2="600" y1="{y}" y2="{y}" stroke="#e2e8f0"/><text x="48" y="{y+4}" text-anchor="end">{value:.1f}</text>')
    for trial, register, points in traces:
        stride = max(1, len(points) // 200)
        sampled = points[::stride]
        if sampled[-1] != points[-1]:
            sampled.append(points[-1])
        coords = ' '.join(f'{55 + x / xmax * 545:.1f},{20 + (high-y)/(high-low)*160:.1f}' for x, y in sampled)
        color = '#2563eb' if trial == trials[0] else '#b45309'
        dash = 'stroke-dasharray="6 4"' if register == 'Goal_Position' else ''
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2" {dash}/>')
    svg.extend([f'<text x="55" y="204">0 s</text><text x="600" y="204" text-anchor="end">{xmax:.1f} s</text>', '</svg>'])
    units = 'opening points (0–100)' if joint == 'gripper' else 'degrees'
    return '<article><h3>' + esc(joint.replace('_', ' ').title()) + '</h3><p class="muted">' + units + ' · blue: first trial · amber: second trial · solid: feedback · dashed: target</p>' + ''.join(svg) + '</article>'


def build(root):
    output = root / 'report'
    output.mkdir(parents=True, exist_ok=True)
    runs, steps, motion = [], [], []
    for path in sorted(root.glob('*/*configuration.json')):
        config = json.loads(path.read_text(encoding='utf-8'))
        args = config.get('arguments', {})
        summary_path = next(path.parent.glob('*results_summary.json'), None)
        summary = json.loads(summary_path.read_text()) if summary_path else {}
        joints = args.get('joints', [])
        run = {
            'directory': path.parent.name, 'configuration_file': path.name,
            'mode': args.get('mode'), 'joint': joints[0] if len(joints) == 1 else ','.join(joints),
            'direction': args.get('direction', 'both'), 'completed': config.get('completed', False),
            'requested_trials': args.get('trials'), 'recorded_steps': len(summary.get('steps', {})),
            'amplitude': args.get('amplitude'), 'duration_s': args.get('duration'),
            'error': config.get('error'), 'robot_id': args.get('robot_id'),
            'calibration_sha256': hashlib.sha256(json.dumps(config.get('calibration', {}), sort_keys=True).encode()).hexdigest(),
            'summary': summary,
        }
        runs.append(run)
        for trial, metrics in summary.get('steps', {}).items():
            steps.append({'directory': run['directory'], 'mode': run['mode'], 'joint': run['joint'],
                          'run_completed': run['completed'], 'trial': trial, **metrics})
        for joint, metrics in summary.get('joints', {}).items():
            for estimate in metrics.get('motion_estimates', []):
                motion.append({'directory': run['directory'], 'mode': run['mode'],
                               'joint': joint, 'run_completed': run['completed'], **estimate})
    groups = defaultdict(list)
    for run in runs:
        if run['mode'] != 'retest':
            joint = 'all' if run['mode'] in ('inspect', 'baseline') else run['joint']
            groups[(run['mode'], joint)].append(run)
    selected = {key: max(values, key=lambda r: (r['completed'], r['requested_trials'] or 0, r['directory']))
                for key, values in groups.items()}
    gaps = [
        'Shoulder-lift sweep: no completed run; the tracking-error limit stopped the first sweep.',
        'Gripper timing: best completed run has two trials; previous session had four.',
        'Strict retests: all attempts remain incomplete; preserve their failures.',
        'Some rise/settling thresholds were not reached. Null values are not zero.',
        'Intermittent gripper temperature stops (53/55 raw) remain unexplained.',
        'No MuJoCo gain fitting, maximum-speed identification or calibrated torque identification was performed.',
    ]
    inventory = [{k: v for k, v in run.items() if k != 'summary'} for run in runs]
    manifest = {'status': 'partial_sysid', 'source_folder': root.name,
                'limitations_and_gaps': gaps, 'runs': inventory,
                'selected_runs': [{'mode': k[0], 'joint': k[1], 'directory': v['directory']}
                                  for k, v in selected.items()]}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    write_csv(output / 'runs.csv', inventory, list(inventory[0]))
    write_csv(output / 'step_metrics.csv', steps, ['directory', 'mode', 'joint', 'run_completed', 'trial',
        'direction', 'valid', 'initial', 'target', 'measured_step_amplitude', 'latency_ms', 'write_ms',
        'rise_time_s', 'overshoot_percent', 'settling_time_s', 'tail_error', 'tail_std'])
    write_csv(output / 'motion_estimates.csv', motion, ['directory', 'mode', 'joint', 'run_completed',
        'trial', 'velocity_abs_p95_units_per_s', 'acceleration_abs_p95_units_per_s2', 'filter', 'meaning'])
    cards, latency_rows, coverage = [], [], []
    for (mode, joint), run in selected.items():
        coverage.append([esc(MODES.get(mode, mode)), esc(joint),
                         '<span class="good">Completed</span>' if run['completed'] else '<span class="bad">Incomplete</span>',
                         esc(run['recorded_steps'] if mode in ('step', 'gripper') else run['requested_trials']),
                         source_link(run)])
        if mode in ('step', 'gripper'):
            metrics = run['summary'].get('joints', {}).get(joint, {})
            directions = metrics.get('latency_ms_by_direction', {})
            row = [esc(joint)]
            for direction in ['positive', 'negative']:
                stats = directions.get(direction) or {}
                row.extend([number(stats.get('mean')), str(stats.get('n', 0))])
            latency_rows.append(row)
            cards.append(step_plot(root, run))
    attempts = table(['Test', 'Joint', 'Outcome', 'Recorded steps', 'Files / error'], [
        [esc(MODES.get(r['mode'], r['mode'])), esc(r['joint']),
         '<span class="good">Completed</span>' if r['completed'] else '<span class="bad">Incomplete</span>',
         str(r['recorded_steps']), source_link(r) + ('<p class="error">' + esc(r['error']) + '</p>' if r['error'] else '')]
        for r in runs])
    completed = sum(r['completed'] for r in runs)
    body = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SO-101 SysID · November 24, 2026</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f1f5f9;color:#172033;font:15px/1.6 system-ui,sans-serif}}
main{{max-width:1240px;margin:auto;padding:44px 24px}}header{{background:#15233b;color:white;padding:32px;border-radius:18px}}
h1{{font-size:32px;line-height:1.2;margin:8px 0}}h2{{margin:0 0 16px;font-size:23px}}h3{{margin:0;font-size:17px}}
.eyebrow{{text-transform:uppercase;letter-spacing:2px;font-size:12px;color:#9dd8ff}}section{{background:white;border:1px solid #dbe3ec;padding:26px;margin-top:22px;border-radius:14px}}
.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:20px}}.stat{{background:white;padding:20px;border-radius:12px;border:1px solid #dbe3ec}}.stat strong{{font-size:27px;display:block}}
.warning{{background:#fff7e7;border-left:5px solid #c46b10}}.muted{{color:#64748b;font-size:13px}}a{{color:#1d4ed8;overflow-wrap:anywhere}}header a{{color:#b8ddff}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th{{text-align:left;background:#edf2f8;color:#334155}}th,td{{padding:12px;border-bottom:1px solid #e2e8f0;vertical-align:top}}.scroll{{overflow-x:auto}}
.good{{color:#146846;font-weight:650}}.bad{{color:#a04410;font-weight:650}}.error{{font-size:12px;color:#92400e;max-width:560px}}
.charts{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}article{{border:1px solid #dbe3ec;border-radius:12px;padding:16px}}svg{{width:100%;height:auto}}svg text{{font:12px system-ui;fill:#64748b}}
li{{margin:7px 0}}details summary{{cursor:pointer;font-weight:650}}code{{background:#edf2f8;padding:2px 5px;border-radius:4px;font-size:12px}}
@media(max-width:760px){{.charts,.stats{{grid-template-columns:1fr}}main{{padding:20px 12px}}section,header{{padding:20px}}}}
@media print{{body{{background:white}}main{{padding:0}}section,article{{break-inside:avoid}}details{{display:block}}}}
</style></head><body><main>
<header><div class="eyebrow">Hardware measurements · SO-101 follower</div><h1>System identification report</h1>
<p>November 24, 2026 · <b>lab_follower_20261116</b> · COM10 · after gripper replacement and follower recalibration</p>
<p>Recorded responses and diagnostic failures. This is a partial identification dataset, not a fitted or validated simulator model.</p></header>
<div class="stats"><div class="stat"><strong>{len(runs)}</strong>recorded attempts</div><div class="stat"><strong>{completed}</strong>completed procedures</div><div class="stat"><strong>{len(runs)-completed}</strong>incomplete / stopped attempts</div></div>
<section class="warning"><h2>What remains unresolved</h2><ul>{''.join('<li>'+esc(g)+'</li>' for g in gaps)}</ul>
<p>Completion means the procedure finished. It does not mean the motor reached every target or passed the stricter verification protocol.</p></section>
<section><h2>Collection coverage</h2><p class="muted">Selected runs prioritize completed procedures, then trial count, then recency. All other attempts remain in the inventory below. “Count” is recorded steps for step/timing tests; elsewhere it is the configured trial count, not proof that each trial ran.</p>
{table(['Measurement','Joint','Status','Count','Selected source'],coverage)}</section>
<section><h2>Observed command-to-motion latency</h2><p class="muted">Milliseconds, from selected standard step/timing runs. Includes communication, servo response and polling. Most joints have one observation per direction; these are not reliable population estimates or isolated USB latency measurements.</p>
{table(['Joint','Positive mean (ms)','n','Negative mean (ms)','n'],latency_rows)}</section>
<section><h2>Step responses</h2><p class="muted">First two trials from each selected run; full-trial statistics are in the tables and CSV. Each panel overlays independent trials from their command time. Arm units are degrees; gripper units are calibrated opening points. Persistent offsets explain missing rise/settling metrics.</p><div class="charts">{''.join(cards)}</div></section>
<section><h2>Data files</h2><ul>
<li><a href="runs.csv">runs.csv</a> — all attempts, status, errors and calibration fingerprints</li>
<li><a href="step_metrics.csv">step_metrics.csv</a> — per-trial latency, rise, overshoot, settling and final-window error</li>
<li><a href="motion_estimates.csv">motion_estimates.csv</a> — filtered achieved velocity/acceleration estimates, not hardware maxima</li>
<li><a href="manifest.json">manifest.json</a> — machine-readable selections, source folders and limitations</li></ul>
<p>Raw files remain untouched in their timestamped folders, one level above this report. Source links open each run’s settings/calibration JSON; the adjacent files contain raw CSV and analysis JSON. Empty CSV cells denote unavailable or not-reached metrics, never zero.</p></section>
<section><h2>Every attempt</h2><details><summary>Show all {len(runs)} recordings, including failures</summary>{attempts}</details></section>
<section><h2>Interpretation and reproducibility</h2><p>The tests use 100 Hz requested polling and unchanged servo settings. Raw temperature/current/load units are kept as reported; these logs do not establish calibrated torque. Pose, loading and calibration affect comparisons with November 9. A stationary encoder trace does not prove absence of all mechanical vibration.</p>
<p>Hardware gain fitting, collision checking and automatic policy deployment are outside this report. Keep strict retest failures separate from standard tests. Do not increase limits merely to turn failed procedures into passes.</p>
<p class="muted">Regenerate from the repository root: <code>python teleop/organize_sysid.py --input runs/sysid_20261124</code>. No hardware is opened or commanded.</p></section>
</main></body></html>'''
    (output / 'index.html').write_text(body, encoding='utf-8')
    (root / 'START_HERE.txt').write_text(
        'SO-101 SysID, November 24, 2026\n\nOpen report/index.html for the formatted report.\n'
        'CSV tables and a JSON manifest are in report/. Raw timestamped recording folders are unchanged.\n'
        'Status: partial SysID. See the report for missing tests and tracking limitations.\n', encoding='utf-8')
    print(json.dumps({'report': str(output / 'index.html'), 'runs': len(runs),
                      'completed': completed, 'incomplete': len(runs)-completed,
                      'step_trials': len(steps), 'motion_estimates': len(motion)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    build(parser.parse_args().input.resolve())
